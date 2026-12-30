#!/usr/bin/env python3
"""Mistral 5 / NemoChonk native MTP layer adapter for vllm-project/speculators.

Matches Extensa's exact `mtp_layers.0` + `mtp_linear` + `mtp_norm{,_e,_h}` math
(src/models/mistral5/mtp.cpp and engine_decode.cpp:mtp_step):
  - 79.05M trainable BF16 dense projections + 26.1K norms/router_biases
  - 512 MXFP4 routed experts strictly FROZEN (stored as packed uint8 buffers
    [~1.59 GiB] or pre-dequantized read-only BF16 [~6.00 GiB] for fast GPU
    training; gradients flow cleanly through the frozen experts into
    routed_expert_down_proj, gate, DSA attention, and mtp_linear).
  - Registers directly into `vllm-project/speculators` `MTPDraftModel` so
    FastMTP K=3 TTT rollout, `_TTTCache`, beta=0.6 step weighting, chunked
    262K CE, and `speculators.train.trainer.Trainer` run unmodified.
"""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

try:
    from transformers import PretrainedConfig
except ImportError:  # pragma: no cover - lightweight fallback
    class PretrainedConfig:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)


def clamped_relu2(x: torch.Tensor, clamp: float) -> torch.Tensor:
    return (clamp * torch.tanh(x.float() / clamp)).relu().square()


def quant_e4m3_block(x: torch.Tensor, block: int, floor: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3FN payload and FP32 upward power-of-two scale per block (matches weights.cpp & oracle)."""
    blocks = x.float().reshape(*x.shape[:-1], -1, block)
    raw = blocks.abs().amax(dim=-1).clamp_min(floor) / 448.0
    bits = (raw.contiguous().view(torch.int32) + 0x7FFFFF) & 0x7F800000
    scale = bits.view(torch.float32)
    divisor = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    payload = (blocks / divisor.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return payload, scale


_E2M1_MAGS_CACHE: dict[torch.device, torch.Tensor] = {}


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """OCP MXFP4: E2M1 (low nibble first) and UE8M0 scale (255 -> NaN)."""
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    mags = _E2M1_MAGS_CACHE.get(packed.device)
    if mags is None:
        mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device, dtype=torch.float32)
        _E2M1_MAGS_CACHE[packed.device] = mags
    vals = mags[(nibbles & 7).long()]
    vals = torch.where(nibbles >= 8, -vals, vals)
    exp = scale.int()
    factor = torch.ldexp(torch.ones_like(scale, dtype=torch.float32), exp - 127)
    factor = torch.where(exp == 255, torch.nan, factor)
    return (vals.reshape(*scale.shape, 32) * factor.unsqueeze(-1)).flatten(-2)


class Mistral5MtpConfig(PretrainedConfig):
    """Transformers-compatible config describing Mistral 5's native MTP layer."""

    model_type = "mistral5_mtp"

    def __init__(
        self,
        hidden_size: int = 3072,
        vocab_size: int = 262144,
        rms_norm_eps: float = 1e-5,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        squared_relu_tanh_clamp_scale: float = 16.0,
        dsa_topk: int = 2048,
        dsa_indexer_heads: int = 4,
        dsa_indexer_dim: int = 128,
        dsa_indexer_eps: float = 1e-6,
        num_experts: int = 512,
        num_experts_per_tok: int = 10,
        expert_latent_dim: int = 768,
        expert_hidden_dim: int = 4096,
        routed_scale: float = 3.16,
        router_bias_space: str = "score",
        shortcut_moe: bool = True,
        num_hidden_layers: int = 72,
        predequant_experts: bool = False,
        _attn_implementation: str = "sdpa",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.squared_relu_tanh_clamp_scale = squared_relu_tanh_clamp_scale
        self.dsa_topk = dsa_topk
        self.dsa_indexer_heads = dsa_indexer_heads
        self.dsa_indexer_dim = dsa_indexer_dim
        self.dsa_indexer_eps = dsa_indexer_eps
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.expert_latent_dim = expert_latent_dim
        self.expert_hidden_dim = expert_hidden_dim
        self.routed_scale = routed_scale
        self.router_bias_space = router_bias_space
        self.shortcut_moe = shortcut_moe
        self.num_hidden_layers = num_hidden_layers
        self.predequant_experts = predequant_experts
        self._attn_implementation = _attn_implementation

    @classmethod
    def from_params_json(cls, params: dict[str, Any], **overrides: Any) -> "Mistral5MtpConfig":
        dsa = params["dsa"]
        moe = params["moe"]
        mtp = params.get("mtp", {})
        mdsa = mtp.get("dsa", dsa)
        cfg = dict(
            hidden_size=params["dim"],
            vocab_size=params["vocab_size"],
            rms_norm_eps=params["norm_eps"],
            num_attention_heads=params["n_heads"],
            num_key_value_heads=params["n_kv_heads"],
            head_dim=params["head_dim"],
            squared_relu_tanh_clamp_scale=params["squared_relu_tanh_clamp_scale"],
            dsa_topk=mdsa["topk"],
            dsa_indexer_heads=mdsa["n_heads"],
            dsa_indexer_dim=mdsa["head_dim"],
            dsa_indexer_eps=dsa["norm_eps"],
            num_experts=moe["num_experts"],
            num_experts_per_tok=moe["num_experts_per_tok"],
            expert_latent_dim=moe["expert_latent_dim"],
            expert_hidden_dim=moe["expert_hidden_dim"],
            routed_scale=moe["routed_scale"],
            router_bias_space=moe.get("router_bias_space", "score"),
            shortcut_moe=mtp.get("shortcut_moe", moe.get("shortcut_moe_pos1", True)),
            num_hidden_layers=params["n_layers"],
        )
        cfg.update(overrides)
        return cls(**cfg)


class NoOpRotaryEmbedding(nn.Module):
    """Mistral 5 DSA uses NoPE (`nope: "nope"`), so rotary embeddings are a no-op."""

    def __init__(self, config: Any = None) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | None = None) -> tuple[None, None]:
        return (None, None)


class Mistral5MtpLayer(nn.Module):
    """Exact PyTorch implementation of Mistral 5 `mtp_layers.0` + `mtp_linear`.

    Compatible with `vllm-project/speculators`'s `MTPDraftModel` interface
    (taking `hidden_states`, `token_embeddings`, `attention_mask`, `past_key_values`).
    """

    def __init__(self, config: Mistral5MtpConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        d = config.hidden_size
        q_dim = config.num_attention_heads * config.head_dim
        kv_dim = config.num_key_value_heads * config.head_dim
        idx_dim = config.dsa_indexer_dim
        idx_heads = config.dsa_indexer_heads
        lat = config.expert_latent_dim
        hid = config.expert_hidden_dim
        n_exp = config.num_experts

        # Concat norms + projection + final MTP norm
        self.mtp_norm_e = nn.Parameter(torch.ones(d))
        self.mtp_norm_h = nn.Parameter(torch.ones(d))
        self.mtp_linear = nn.Linear(2 * d, d, bias=False)
        self.mtp_norm = nn.Parameter(torch.ones(d))

        # DSA (MQA NoPE + FP8 indexer)
        self.attention_norm = nn.Parameter(torch.ones(d))
        self.wq = nn.Linear(d, q_dim, bias=False)
        self.wk = nn.Linear(d, kv_dim, bias=False)
        self.wv = nn.Linear(d, kv_dim, bias=False)
        self.wo = nn.Linear(q_dim, d, bias=False)
        self.indexer_wq_b = nn.Linear(d, idx_heads * idx_dim, bias=False)
        self.indexer_wk = nn.Linear(d, idx_dim, bias=False)
        self.indexer_weights_proj = nn.Linear(d, idx_heads, bias=False)
        self.indexer_q_input_norm = nn.LayerNorm(d, eps=config.dsa_indexer_eps)
        self.indexer_k_norm = nn.LayerNorm(idx_dim, eps=config.dsa_indexer_eps)

        # Latent MoE dense wrappers + router + shared FFN
        self.ffn_norm = nn.Parameter(torch.ones(d))
        if config.shortcut_moe:
            self.shortcut_moe_pre_norm = nn.Parameter(torch.ones(d))
        else:
            self.register_parameter("shortcut_moe_pre_norm", None)
        self.gate = nn.Linear(d, n_exp, bias=False)
        self.router_biases = nn.Parameter(torch.zeros(n_exp, dtype=torch.float32))
        self.routed_expert_down_proj = nn.Linear(d, lat, bias=False)
        self.routed_expert_up_proj = nn.Linear(lat, d, bias=False)
        self.routed_expert_norm = nn.Parameter(torch.ones(lat))
        self.shared_w1 = nn.Linear(d, hid, bias=False)
        self.shared_w2 = nn.Linear(hid, d, bias=False)

        # 512 MXFP4 routed experts — strictly FROZEN buffers (zero trainable params)
        self.register_buffer("experts_w1_weight", torch.zeros(n_exp, hid, lat // 2, dtype=torch.uint8))
        self.register_buffer("experts_w1_scale", torch.full((n_exp, hid, lat // 32), 127, dtype=torch.uint8))
        self.register_buffer("experts_w2_weight", torch.zeros(n_exp, lat, hid // 2, dtype=torch.uint8))
        self.register_buffer("experts_w2_scale", torch.full((n_exp, lat, hid // 32), 127, dtype=torch.uint8))
        self.register_buffer("_predequant_w1", None, persistent=False)
        self.register_buffer("_predequant_w2", None, persistent=False)

    def predequantize_experts(self, dtype: torch.dtype = torch.bfloat16) -> None:
        """Optionally unpack all frozen MXFP4 experts once into read-only BF16 (~6.0 GiB).

        Registered as non-persistent buffers so `.to(device)` automatically moves them
        with the module across CPU/CUDA.
        """
        with torch.no_grad():
            n_exp = self.config.num_experts
            dev = self.experts_w1_weight.device
            w1 = torch.empty(n_exp, self.config.expert_hidden_dim, self.config.expert_latent_dim,
                             dtype=dtype, device=dev)
            w2 = torch.empty(n_exp, self.config.expert_latent_dim, self.config.expert_hidden_dim,
                             dtype=dtype, device=dev)
            for e in range(n_exp):
                w1[e] = dequant_mxfp4(self.experts_w1_weight[e], self.experts_w1_scale[e]).to(dtype)
                w2[e] = dequant_mxfp4(self.experts_w2_weight[e], self.experts_w2_scale[e]).to(dtype)
            self.register_buffer("_predequant_w1", w1, persistent=False)
            self.register_buffer("_predequant_w2", w2, persistent=False)

    def router_parameters(self) -> list[nn.Parameter]:
        return [self.gate.weight, self.router_biases]

    def non_router_parameters(self) -> list[nn.Parameter]:
        router_ids = {id(p) for p in self.router_parameters()}
        return [p for p in self.parameters() if id(p) not in router_ids]

    def set_router_trainable(self, enabled: bool) -> None:
        for p in self.router_parameters():
            p.requires_grad_(enabled)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def dense_matrix_param_count(self) -> int:
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))

    def frozen_expert_param_count(self) -> int:
        return int(self.experts_w1_weight.numel() * 2 + self.experts_w2_weight.numel() * 2)

    def _apply_dsa(
        self,
        x_attn: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Any,
    ) -> torch.Tensor:
        bsz, q_len, _ = x_attn.shape
        n_heads = self.config.num_attention_heads
        n_kv = self.config.num_key_value_heads
        hd = self.config.head_dim

        q = self.wq(x_attn).view(bsz, q_len, n_heads, hd).transpose(1, 2)
        k = self.wk(x_attn).view(bsz, q_len, n_kv, hd).transpose(1, 2).to(torch.bfloat16)
        v = self.wv(x_attn).view(bsz, q_len, n_kv, hd).transpose(1, 2).to(torch.bfloat16)

        if past_key_values is not None:
            k_all, v_all = past_key_values.update(k, v, self.layer_idx)
        else:
            k_all, v_all = k, v
        kv_len = k_all.shape[-2]

        # Build float additive mask [bsz, 1, q_len, kv_len]
        if attention_mask is None:
            if kv_len == q_len:
                allow = torch.tril(torch.ones(q_len, kv_len, dtype=torch.bool, device=x_attn.device))
            else:
                past_len = kv_len - q_len
                allow = torch.ones(q_len, kv_len, dtype=torch.bool, device=x_attn.device)
                allow[:, past_len:] = torch.tril(torch.ones(q_len, q_len, dtype=torch.bool, device=x_attn.device))
            allow_4d = allow.view(1, 1, q_len, kv_len).expand(bsz, 1, q_len, kv_len)
        elif attention_mask.dtype == torch.bool:
            allow_4d = attention_mask
            while allow_4d.ndim < 4:
                allow_4d = allow_4d.unsqueeze(0)
        else:
            m = attention_mask
            while m.ndim < 4:
                m = m.unsqueeze(0)
            allow_4d = m > -1e4

        # FP8 DSA indexer sparse top-k selection when any row exceeds dsa_topk valid keys.
        # Disable autocast here because torch.cat on float8_e4m3fn fails under BF16 autocast.
        with torch.no_grad(), torch.amp.autocast(device_type=x_attn.device.type, enabled=False):
            x_idx_f32 = x_attn.float()
            idx_k_ln = F.layer_norm(
                F.linear(x_idx_f32, self.indexer_wk.weight.float()),
                (self.config.dsa_indexer_dim,),
                self.indexer_k_norm.weight.float(),
                self.indexer_k_norm.bias.float(),
                self.config.dsa_indexer_eps,
            )
            ik_fp8, ik_sc = quant_e4m3_block(idx_k_ln, self.config.dsa_indexer_dim, floor=1e-10)
            ik_fp8 = ik_fp8.squeeze(-2)  # [B, q_len, idx_dim]
            ik_sc = ik_sc.squeeze(-1)    # [B, q_len]
            if past_key_values is not None:
                if hasattr(past_key_values, "prefix_ik"):
                    prev_ik = past_key_values.prefix_ik
                    prev_is = past_key_values.prefix_ik_scale
                    past_key_values.new_ik = ik_fp8
                    past_key_values.new_ik_scale = ik_sc
                    ik_all = torch.cat([*prev_ik, ik_fp8], dim=1) if prev_ik else ik_fp8
                    is_all = torch.cat([*prev_is, ik_sc], dim=1) if prev_is else ik_sc
                else:
                    # Stock speculators._TTTCache only tracks k/v; mirror prefix_k depth statelessly.
                    prefix_steps = len(getattr(past_key_values, "prefix_k", ()))
                    prev_ik = getattr(self, "_ttt_ik_buf", [])[:prefix_steps]
                    prev_is = getattr(self, "_ttt_is_buf", [])[:prefix_steps]
                    self._ttt_ik_buf = [*prev_ik, ik_fp8.detach()]
                    self._ttt_is_buf = [*prev_is, ik_sc.detach()]
                    ik_all = torch.cat(self._ttt_ik_buf, dim=1)
                    is_all = torch.cat(self._ttt_is_buf, dim=1)
            else:
                ik_all, is_all = ik_fp8, ik_sc

            topk = self.config.dsa_topk
            if kv_len > topk and ik_all.shape[1] == kv_len:
                idx_h = self.config.dsa_indexer_heads
                idx_d = self.config.dsa_indexer_dim
                norm_q = F.layer_norm(
                    x_idx_f32,
                    (self.config.hidden_size,),
                    self.indexer_q_input_norm.weight.float(),
                    self.indexer_q_input_norm.bias.float(),
                    self.config.dsa_indexer_eps,
                )
                iq_raw = F.linear(norm_q, self.indexer_wq_b.weight.float()).view(bsz, q_len, idx_h, idx_d)
                iq_fp8, iq_sc = quant_e4m3_block(iq_raw, idx_d, floor=1e-10)
                iq_fp8 = iq_fp8.squeeze(-2).float()  # [B, q_len, idx_h, idx_d]
                w_proj = F.linear(x_idx_f32, self.indexer_weights_proj.weight.float())  # [B, q_len, idx_h]
                scaled = w_proj * iq_sc.squeeze(-1) * ((idx_d * idx_h) ** -0.5)
                dot = torch.einsum("bqhd,bkd->bqhk", iq_fp8, ik_all.float()).relu()
                scores = (scaled.unsqueeze(-1) * dot).sum(dim=2) * is_all.unsqueeze(1)
                scores = scores.masked_fill(~allow_4d.squeeze(1), float("-inf"))
                valid_counts = allow_4d.squeeze(1).sum(dim=-1)  # [B, q_len]
                # Stable argsort implements exact Extensa (score desc, pos asc) tie-break
                order = scores.argsort(dim=-1, descending=True, stable=True)[:, :, :topk]
                selected_mask = torch.zeros_like(allow_4d.squeeze(1))
                selected_mask.scatter_(-1, order, True)
                # Keep full allow mask on rows with <= topk valid keys
                needs_sparse = (valid_counts > topk).unsqueeze(-1)
                allow_4d = torch.where(needs_sparse, selected_mask & allow_4d.squeeze(1), allow_4d.squeeze(1)).unsqueeze(1)

        # MQA attention in FP32 logits (exact match with Extensa & oracle)
        k_exp = k_all.to(q.dtype).expand(bsz, n_heads, kv_len, hd)
        v_exp = v_all.to(q.dtype).expand(bsz, n_heads, kv_len, hd)
        scale = hd ** -0.5
        if self.config._attn_implementation == "sdpa" and q.device.type == "cuda":
            # Zero-sync NaN guard: padded rows (doc == -1) have all-False masks; unmask col 0
            # (never contributes to loss because step_mask excludes doc == -1).
            has_any = allow_4d.any(dim=-1, keepdim=True)
            allow_sdpa = allow_4d.clone()
            allow_sdpa[..., 0:1] = allow_sdpa[..., 0:1] | (~has_any)
            context = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=allow_sdpa, scale=scale)
        else:
            attn_logits = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) * scale
            attn_logits = attn_logits.masked_fill(~allow_4d, float("-inf"))
            attn_probs = F.softmax(attn_logits, dim=-1).nan_to_num(0.0)
            context = torch.matmul(attn_probs, v_exp.float()).to(x_attn.dtype)

        return self.wo(context.transpose(1, 2).reshape(bsz, q_len, n_heads * hd))

    def _apply_routed_moe(self, moe_in: torch.Tensor) -> torch.Tensor:
        orig_shape = moe_in.shape
        x_flat = moe_in.reshape(-1, orig_shape[-1])
        logits = self.gate(x_flat).float()
        scores = torch.sigmoid(logits)
        keys = (scores if self.config.router_bias_space == "score" else logits) + self.router_biases.float()
        ids = keys.argsort(dim=-1, descending=True, stable=True)[:, : self.config.num_experts_per_tok]
        selected = scores.gather(-1, ids)
        weights = self.config.routed_scale * (selected / (selected.sum(dim=-1, keepdim=True) + 1e-20))

        latent = self.routed_expert_down_proj(x_flat)
        mixed = torch.zeros_like(latent, dtype=torch.float32)
        clamp = self.config.squared_relu_tanh_clamp_scale
        use_predequant = self._predequant_w1 is not None and self._predequant_w2 is not None
        for expert_id in ids.unique().tolist():
            tok_idx, slot_idx = torch.where(ids == expert_id)
            if use_predequant:
                w1 = self._predequant_w1[expert_id]  # type: ignore[index]
                w2 = self._predequant_w2[expert_id]  # type: ignore[index]
                h = clamped_relu2(F.linear(latent[tok_idx].to(w1.dtype), w1), clamp).to(w2.dtype)
                out_e = F.linear(h, w2).float()
            else:
                with torch.no_grad():
                    w1 = dequant_mxfp4(self.experts_w1_weight[expert_id], self.experts_w1_scale[expert_id])
                    w2 = dequant_mxfp4(self.experts_w2_weight[expert_id], self.experts_w2_scale[expert_id])
                h = clamped_relu2(F.linear(latent[tok_idx].float(), w1), clamp).to(latent.dtype)
                out_e = F.linear(h.float(), w2)
            mixed.index_add_(0, tok_idx, out_e * weights[tok_idx, slot_idx].unsqueeze(-1))

        normed = rms_norm(mixed, self.routed_expert_norm, self.config.rms_norm_eps).to(moe_in.dtype)
        return self.routed_expert_up_proj(normed).view(orig_shape)

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        position_embeddings: tuple[Any, Any] | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        eps = self.config.rms_norm_eps
        e_norm = rms_norm(token_embeddings, self.mtp_norm_e, eps)
        h_norm = rms_norm(hidden_states, self.mtp_norm_h, eps)
        residual = self.mtp_linear(torch.cat([e_norm, h_norm], dim=-1))

        x_attn = rms_norm(residual, self.attention_norm, eps)
        attn_out = self._apply_dsa(x_attn, attention_mask, past_key_values)
        residual_mid = (residual.float() + attn_out.float()).to(residual.dtype)

        shared_in = rms_norm(residual_mid, self.ffn_norm, eps)
        if self.config.shortcut_moe and self.shortcut_moe_pre_norm is not None:
            moe_in = rms_norm(residual, self.shortcut_moe_pre_norm, eps)
        else:
            moe_in = shared_in

        routed_out = self._apply_routed_moe(moe_in)
        sh_h = clamped_relu2(self.shared_w1(shared_in), self.config.squared_relu_tanh_clamp_scale).to(shared_in.dtype)
        shared_out = self.shared_w2(sh_h)

        total = residual_mid.float() + routed_out.float() + shared_out.float()
        return rms_norm(total, self.mtp_norm, eps).to(residual.dtype)

    def load_from_mistral5_checkpoint(
        self,
        model_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        defer_predequant: bool = False,
    ) -> None:
        """Load exact MTP dense + frozen MXFP4 expert weights from Mistral 5 safetensors."""
        from safetensors import safe_open

        model_dir = Path(model_dir)
        shards = sorted(model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No safetensors shards found in {model_dir}")
        with ExitStack() as stack:
            handles: dict[str, Any] = {}
            for shard in shards:
                h = stack.enter_context(safe_open(str(shard), framework="pt", device="cpu"))
                for key in h.keys():
                    handles[key] = h

            def get(name: str) -> torch.Tensor:
                if name not in handles:
                    raise KeyError(f"Missing MTP tensor in {model_dir}: {name}")
                return handles[name].get_tensor(name)

            p = "mtp_layers.0."
            mapping = {
                "mtp_norm_e": "mtp_norm_e.weight",
                "mtp_norm_h": "mtp_norm_h.weight",
                "mtp_linear.weight": "mtp_linear.weight",
                "mtp_norm": "mtp_norm.weight",
                "attention_norm": p + "attention_norm.weight",
                "ffn_norm": p + "ffn_norm.weight",
                "wq.weight": p + "attention.wq.weight",
                "wk.weight": p + "attention.wk.weight",
                "wv.weight": p + "attention.wv.weight",
                "wo.weight": p + "attention.wo.weight",
                "indexer_wq_b.weight": p + "attention.indexer.wq_b.weight",
                "indexer_wk.weight": p + "attention.indexer.wk.weight",
                "indexer_weights_proj.weight": p + "attention.indexer.weights_proj.weight",
                "indexer_q_input_norm.weight": p + "attention.indexer.q_input_norm.weight",
                "indexer_q_input_norm.bias": p + "attention.indexer.q_input_norm.bias",
                "indexer_k_norm.weight": p + "attention.indexer.k_norm.weight",
                "indexer_k_norm.bias": p + "attention.indexer.k_norm.bias",
                "gate.weight": p + "gate.weight",
                "router_biases": p + "router_biases",
                "routed_expert_down_proj.weight": p + "routed_expert_down_proj.weight",
                "routed_expert_up_proj.weight": p + "routed_expert_up_proj.weight",
                "routed_expert_norm": p + "routed_expert_norm.weight",
                "shared_w1.weight": p + "shared_experts.w1.weight",
                "shared_w2.weight": p + "shared_experts.w2.weight",
            }
            if self.config.shortcut_moe:
                mapping["shortcut_moe_pre_norm"] = p + "shortcut_moe_pre_norm.weight"

            params_by_name = dict(self.named_parameters())
            with torch.no_grad():
                for dst_key, src_key in mapping.items():
                    t = get(src_key)
                    target_dtype = torch.float32 if dst_key == "router_biases" else dtype
                    params_by_name[dst_key].copy_(t.to(target_dtype))
                for e in range(self.config.num_experts):
                    stem = f"{p}experts.{e}."
                    self.experts_w1_weight[e].copy_(get(stem + "w1.weight"))
                    self.experts_w1_scale[e].copy_(get(stem + "w1.weight_scale"))
                    self.experts_w2_weight[e].copy_(get(stem + "w2.weight"))
                    self.experts_w2_scale[e].copy_(get(stem + "w2.weight_scale"))

        if self.config.predequant_experts and not defer_predequant:
            self.predequantize_experts(dtype=dtype)

    def export_checkpoint_state_dict(self) -> dict[str, torch.Tensor]:
        """Return exact Mistral 5 checkpoint key dictionary for all trainable dense MTP tensors."""
        p = "mtp_layers.0."
        out: dict[str, torch.Tensor] = {
            "mtp_norm_e.weight": self.mtp_norm_e.detach().to(torch.bfloat16).cpu(),
            "mtp_norm_h.weight": self.mtp_norm_h.detach().to(torch.bfloat16).cpu(),
            "mtp_linear.weight": self.mtp_linear.weight.detach().to(torch.bfloat16).cpu(),
            "mtp_norm.weight": self.mtp_norm.detach().to(torch.bfloat16).cpu(),
            p + "attention_norm.weight": self.attention_norm.detach().to(torch.bfloat16).cpu(),
            p + "ffn_norm.weight": self.ffn_norm.detach().to(torch.bfloat16).cpu(),
            p + "attention.wq.weight": self.wq.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.wk.weight": self.wk.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.wv.weight": self.wv.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.wo.weight": self.wo.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.wq_b.weight": self.indexer_wq_b.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.wk.weight": self.indexer_wk.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.weights_proj.weight": self.indexer_weights_proj.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.q_input_norm.weight": self.indexer_q_input_norm.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.q_input_norm.bias": self.indexer_q_input_norm.bias.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.k_norm.weight": self.indexer_k_norm.weight.detach().to(torch.bfloat16).cpu(),
            p + "attention.indexer.k_norm.bias": self.indexer_k_norm.bias.detach().to(torch.bfloat16).cpu(),
            p + "gate.weight": self.gate.weight.detach().to(torch.bfloat16).cpu(),
            p + "router_biases": self.router_biases.detach().to(torch.float32).cpu(),
            p + "routed_expert_down_proj.weight": self.routed_expert_down_proj.weight.detach().to(torch.bfloat16).cpu(),
            p + "routed_expert_up_proj.weight": self.routed_expert_up_proj.weight.detach().to(torch.bfloat16).cpu(),
            p + "routed_expert_norm.weight": self.routed_expert_norm.detach().to(torch.bfloat16).cpu(),
            p + "shared_experts.w1.weight": self.shared_w1.weight.detach().to(torch.bfloat16).cpu(),
            p + "shared_experts.w2.weight": self.shared_w2.weight.detach().to(torch.bfloat16).cpu(),
        }
        if self.config.shortcut_moe and self.shortcut_moe_pre_norm is not None:
            out[p + "shortcut_moe_pre_norm.weight"] = self.shortcut_moe_pre_norm.detach().to(torch.bfloat16).cpu()
        return out


class _IdentityVerifierNorm(nn.Module):
    """Extensa `--dump-last-hidden` dumps post-`final_norm` h_last; avoid double-norming."""

    def __init__(self, hidden_size: int = 0, eps: float = 1e-5) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def register_mistral5_mtp_in_speculators() -> None:
    """Register `mistral5_mtp` into `vllm-project/speculators` model registries."""
    from speculators.models import base_components
    from speculators.models.mtp import model_definitions

    components = base_components.ModelComponents(
        first_layer_class=Mistral5MtpLayer,
        decoder_layer_class=Mistral5MtpLayer,
        norm_class=_IdentityVerifierNorm,
        rotary_emb_class=NoOpRotaryEmbedding,
    )
    base_components.model_classes["mistral5_mtp"] = components
    model_definitions.mtp_model_classes["mistral5_mtp"] = components


class Mistral5MTPDraftModel(nn.Module):
    """Thin FastMTP wrapper over `vllm-project/speculators`'s `MTPDraftModel`.

    When `speculators` is installed, delegates 100% of multi-step K=3 TTT rollout,
    `_TTTCache`, FastMTP beta=0.6 step weights, and chunked CE to `MTPDraftModel`,
    optionally mixing in top-32 teacher KL (`kl_weight`, `kl_temp`) when the batch
    carries `topk_ids` and `topk_logits` from Extensa's EXTMTP01 hidden dump.
    """

    def __init__(
        self,
        mtp_config: Mistral5MtpConfig,
        num_speculative_steps: int = 3,
        kl_weight: float = 0.5,
        kl_temp: float = 0.7,
    ) -> None:
        super().__init__()
        self.mtp_config = mtp_config
        self.num_speculative_steps = num_speculative_steps
        self.kl_weight = kl_weight
        self.kl_temp = kl_temp
        self._speculators_model: Any = None

        try:
            register_mistral5_mtp_in_speculators()
            from speculators.config import SpeculatorsConfig, VerifierConfig
            from speculators.models.mtp.config import MTPSpeculatorConfig
            from speculators.models.mtp.core import MTPDraftModel
            from speculators.proposals.greedy import GreedyTokenProposalConfig

            spec_cfg = MTPSpeculatorConfig(
                transformer_layer_config=mtp_config,
                speculators_config=SpeculatorsConfig(
                    algorithm="mtp",
                    proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=num_speculative_steps)],
                    default_proposal_method="greedy",
                    verifier=VerifierConfig(
                        # Extensa dumps post-final_norm hidden states, so we replace
                        # `verifier_norm` with `_IdentityVerifierNorm` below; passing
                        # `None` avoids an unnecessary HF config.json lookup warning.
                        name_or_path=None,
                        architectures=["Mistral5ForCausalLM"],
                    ),
                ),
            )
            self._speculators_model = MTPDraftModel(spec_cfg)
            if hasattr(self._speculators_model, "verifier_lm_head"):
                del self._speculators_model.verifier_lm_head
            self._speculators_model.verifier_norm = _IdentityVerifierNorm()
            self._speculators_model.verifier_norm.requires_grad_(False)
            self.mtp_layer: Mistral5MtpLayer = self._speculators_model.mtp_layers[0]
            self.embed_tokens: nn.Embedding = self._speculators_model.embed_tokens
            self.lm_head: nn.Linear = self._speculators_model.lm_head
        except ImportError:
            # Lightweight standalone fallback (e.g. unit tests without speculators installed)
            self.mtp_layer = Mistral5MtpLayer(mtp_config, layer_idx=0)
            self.embed_tokens = nn.Embedding(mtp_config.vocab_size, mtp_config.hidden_size)
            self.lm_head = nn.Linear(mtp_config.hidden_size, mtp_config.vocab_size, bias=False)
            self.embed_tokens.requires_grad_(False)
            self.lm_head.requires_grad_(False)

    @property
    def speculators_model(self) -> Any:
        return self._speculators_model

    def save_pretrained(
        self,
        save_directory: str | Path,
        state_dict: dict[str, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> None:
        """Save only the ~151 MiB trainable BF16 MTP weights + config.json (never frozen MXFP4 experts)."""
        from safetensors.torch import save_file

        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_sd = self.mtp_layer.export_checkpoint_state_dict()
        save_file(ckpt_sd, str(out_dir / "mtp_trained.safetensors"))
        cfg_dict = self.mtp_config.to_dict() if hasattr(self.mtp_config, "to_dict") else vars(self.mtp_config)
        cfg_dict["dtype"] = "bfloat16"
        (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2, default=str) + "\n", encoding="utf-8")

    @classmethod
    def from_mistral5_checkpoint(
        cls,
        mtp_config: Mistral5MtpConfig,
        model_dir: str | Path,
        *,
        num_speculative_steps: int = 3,
        kl_weight: float = 0.5,
        kl_temp: float = 0.7,
        dtype: torch.dtype = torch.bfloat16,
        defer_predequant: bool = False,
    ) -> "Mistral5MTPDraftModel":
        """Fast meta-init + direct BF16 load avoiding 9.6 GiB FP32 RNG init of vocab tables."""
        with torch.device("meta"):
            model = cls(
                mtp_config,
                num_speculative_steps=num_speculative_steps,
                kl_weight=kl_weight,
                kl_temp=kl_temp,
            )
        model.to_empty(device="cpu")
        model.embed_tokens.to(dtype=dtype)
        model.lm_head.to(dtype=dtype)
        model.mtp_layer.to(dtype=dtype)
        model.mtp_layer.router_biases.data = model.mtp_layer.router_biases.data.float()
        model.load_from_mistral5_checkpoint(model_dir, dtype=dtype, defer_predequant=defer_predequant)
        return model

    def load_from_mistral5_checkpoint(
        self,
        model_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        defer_predequant: bool = False,
    ) -> None:
        """Load MTP layer weights plus frozen `tok_embeddings.weight` and `output.weight`."""
        from safetensors import safe_open

        self.mtp_layer.load_from_mistral5_checkpoint(model_dir, dtype=dtype, defer_predequant=defer_predequant)
        model_dir = Path(model_dir)
        with ExitStack() as stack:
            handles: dict[str, Any] = {}
            for shard in sorted(model_dir.glob("*.safetensors")):
                h = stack.enter_context(safe_open(str(shard), framework="pt", device="cpu"))
                for key in h.keys():
                    handles[key] = h
            with torch.no_grad():
                self.embed_tokens.weight.copy_(handles["tok_embeddings.weight"].get_tensor("tok_embeddings.weight").to(dtype))
                self.lm_head.weight.copy_(handles["output.weight"].get_tensor("output.weight").to(dtype))
        self.embed_tokens.requires_grad_(False)
        self.lm_head.requires_grad_(False)

    def _head_loss_chunked(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        topk_logits: torch.Tensor | None = None,
        chunk_size: int = 1024,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        losses, preds = [], []
        use_kl = self.kl_weight > 0.0 and topk_ids is not None and topk_logits is not None
        temp = self.kl_temp

        def _chunk_fn(h: torch.Tensor, t: torch.Tensor, ki: torch.Tensor | None, kl: torch.Tensor | None):
            logits = self.lm_head(h.to(self.lm_head.weight.dtype)).float()
            ce = F.cross_entropy(logits, t, reduction="none")
            if ki is not None and kl is not None:
                valid = ki >= 0
                safe_ki = ki.clamp(min=0).long()
                student_logp = F.log_softmax(logits / temp, dim=-1).gather(-1, safe_ki)
                teacher_logits = kl.float().masked_fill(~valid, float("-inf"))
                teacher_p = F.softmax(teacher_logits / temp, dim=-1)
                teacher_logp = F.log_softmax(teacher_logits / temp, dim=-1).masked_fill(~valid, 0.0)
                kl_div = (teacher_p * (teacher_logp - student_logp)).sum(dim=-1) * (temp * temp)
                loss = (1.0 - self.kl_weight) * ce + self.kl_weight * kl_div
            else:
                loss = ce
            return loss, logits.argmax(dim=-1)

        for start in range(0, hidden.shape[0], chunk_size):
            end = start + chunk_size
            h = hidden[start:end]
            t = targets[start:end]
            ki = topk_ids[start:end] if use_kl else None  # type: ignore[index]
            kl = topk_logits[start:end] if use_kl else None  # type: ignore[index]
            if torch.is_grad_enabled() and h.requires_grad:
                loss, pred = torch.utils.checkpoint.checkpoint(_chunk_fn, h, t, ki, kl, use_reentrant=False)
            else:
                loss, pred = _chunk_fn(h, t, ki, kl)
            losses.append(loss)
            preds.append(pred)
        if not losses:
            return hidden.float().sum(dim=-1), targets.new_zeros(0)
        return torch.cat(losses), torch.cat(preds)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        document_ids: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        step_weights: list[float] | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_logits: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[list[torch.Tensor], torch.Tensor, dict[str, Any]]:
        # Pure CE with speculators installed -> delegate directly to MTPDraftModel.forward()!
        if self._speculators_model is not None and (self.kl_weight <= 0.0 or topk_ids is None or topk_logits is None):
            return self._speculators_model(
                input_ids=input_ids,
                hidden_states=hidden_states,
                document_ids=document_ids,
                loss_mask=loss_mask,
                position_ids=position_ids,
                step_weights=step_weights,
                **kwargs,
            )

        # Dual-temp CE + top-32 KL path (identical FastMTP TTT mask & _TTTCache rollout)
        input_ids = input_ids.long()
        device = input_ids.device
        bsz, seq_len = input_ids.shape
        if bsz != 1:
            raise ValueError("MTP forward expects packed batches of size 1")
        num_steps = self.num_speculative_steps
        effective_steps = min(num_steps, max(0, seq_len - 2))
        if step_weights is None:
            raw = [0.6**k for k in range(num_steps)]
            s = sum(raw)
            step_weights = [w / s for w in raw]

        doc = document_ids.reshape(-1).to(device=device, dtype=torch.long)
        supervised = (
            torch.ones(seq_len, dtype=torch.bool, device=device)
            if loss_mask is None
            else loss_mask.reshape(-1).bool()
        )
        # Step-0 packed causal mask: q attends to k <= q in same valid document
        q_idx = torch.arange(seq_len, device=device)[:, None]
        k_idx = torch.arange(seq_len, device=device)[None, :]
        base_mask = (k_idx <= q_idx) & (doc[:, None] == doc[None, :]) & (doc[:, None] != -1)
        attn_mask = base_mask.view(1, 1, seq_len, seq_len)

        def _shift(x: torch.Tensor, k: int, fill: Any) -> torch.Tensor:
            pad_shape = (*x.shape[:-1], k)
            return torch.cat([x[..., k:], x.new_full(pad_shape, fill)], dim=-1)

        class _StepCache:
            def __init__(self, ks, vs, iks, iss):
                self.prefix_k, self.prefix_v = ks, vs
                self.prefix_ik, self.prefix_ik_scale = iks, iss
                self.new_k: torch.Tensor
                self.new_v: torch.Tensor
                self.new_ik: torch.Tensor
                self.new_ik_scale: torch.Tensor

            def update(self, key_states, value_states, layer_idx, **kw):
                self.new_k, self.new_v = key_states, value_states
                if not self.prefix_k:
                    return key_states, value_states
                return (
                    torch.cat([*self.prefix_k, key_states], dim=-2),
                    torch.cat([*self.prefix_v, value_states], dim=-2),
                )

        kv_k: list[torch.Tensor] = []
        kv_v: list[torch.Tensor] = []
        ik_list: list[torch.Tensor] = []
        is_list: list[torch.Tensor] = []
        current_hidden = hidden_states
        total_loss = torch.tensor(0.0, device=device)
        loss_total = torch.zeros((), device=device, dtype=torch.int64)
        draft_tokens: list[torch.Tensor] = []
        metrics: dict[str, Any] = {}
        anchors: torch.Tensor | None = None
        run_correct: torch.Tensor | None = None

        for step in range(effective_steps):
            cache = _StepCache(kv_k, kv_v, ik_list, is_list)
            step_toks = _shift(input_ids, step + 1, 0)
            mtp_out = self.mtp_layer(
                hidden_states=current_hidden,
                token_embeddings=self.embed_tokens(step_toks),
                attention_mask=attn_mask,
                past_key_values=cache,
            )
            kv_k = [*kv_k, cache.new_k]
            kv_v = [*kv_v, cache.new_v]
            ik_list = [*ik_list, cache.new_ik]
            is_list = [*is_list, cache.new_ik_scale]

            step_targets = _shift(input_ids, step + 2, 0)[0]
            step_mask = _shift(supervised, step + 2, False) & (_shift(doc, step + 2, -1) == doc) & (doc != -1)
            sel_targets = step_targets[step_mask]
            sel_ki = None
            sel_kl = None
            if topk_ids is not None and topk_logits is not None:
                # Teacher distribution predicting input_ids[t + step + 2] sits at position t + step + 1
                shifted_ki = torch.cat([topk_ids[0, step + 1 :], topk_ids.new_full((step + 1, topk_ids.shape[-1]), -1)], dim=0)
                shifted_kl = torch.cat([topk_logits[0, step + 1 :], topk_logits.new_zeros((step + 1, topk_logits.shape[-1]))], dim=0)
                sel_ki = shifted_ki[step_mask]
                sel_kl = shifted_kl[step_mask]

            unreduced, sel_pred = self._head_loss_chunked(mtp_out[0][step_mask], sel_targets, sel_ki, sel_kl)
            draft_tokens.append(sel_pred)
            step_sum = step_weights[step] * unreduced.sum()
            step_count = step_mask.sum()
            total_loss = total_loss + step_sum
            loss_total = loss_total + step_count
            metrics[f"loss_step_{step}"] = step_sum.detach() / step_count.clamp(min=1)

            with torch.no_grad():
                correct = torch.zeros_like(step_mask)
                correct[step_mask] = sel_pred == sel_targets
                if anchors is None:
                    anchors = step_mask
                run_correct = correct if run_correct is None else (run_correct & correct)
                metrics[f"accept_pos_{step + 1}_sum"] = (run_correct & anchors).sum()
                metrics[f"accept_pos_{step + 1}_total"] = anchors.sum()
                metrics[f"step_{step + 1}_acc_sum"] = correct.sum()
                metrics[f"step_{step + 1}_acc_total"] = step_count

            current_hidden = mtp_out
            diag = torch.eye(seq_len, dtype=torch.bool, device=device).view(1, 1, seq_len, seq_len)
            attn_mask = torch.cat([attn_mask, diag], dim=-1)

        metrics["loss_sum"] = total_loss.detach()
        metrics["loss_total"] = loss_total
        return draft_tokens, total_loss, metrics
