#!/usr/bin/env python3
"""256-step PyTorch vs Extensa `mtp_step` parity gate for Mistral 5 MTP.

HARD PASS GATE BEFORE ANY TRAINING STARTS:
  - Hidden cosine similarity >= 0.9999 across all steps
  - Draft logit max abs diff < 0.05 (configurable)
  - Top-1 draft token agreement == 100.0% across 256 steps (K=1..3)

Usage:
  # Self-test on synthetic Mistral 5 checkpoint (CPU, no real weights needed):
  python3 tools/mtp_train/parity_check.py --self-test

  # Real checkpoint parity gate against EXTMTP01 hidden dump (+ optional Extensa reference):
  python3 tools/mtp_train/parity_check.py \
      --model-dir /srv/models/mistral5-nano \
      --extmtp /path/to/dump_256.extmtp \
      --steps 256 --max-depth 3
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.mtp_train.mistral5_mtp_layer import (
    Mistral5MtpConfig,
    Mistral5MtpLayer,
    clamped_relu2,
    dequant_mxfp4,
    quant_e4m3_block,
    rms_norm,
)

EXTMTP_MAGIC = b"EXTMTP01"
EXTMTP_HEADER_FMT = "<8sIIIIIIQQQQ"
EXTMTP_HEADER_SIZE = struct.calcsize(EXTMTP_HEADER_FMT)
assert EXTMTP_HEADER_SIZE == 64


def open_extmtp_memmap(path: str | Path, max_tokens: int | None = None) -> tuple[dict[str, Any], np.memmap]:
    """Open an Extensa EXTMTP01 binary shard via zero-copy read-only numpy memmap.

    Avoids loading 64+ GB hidden-state shards into host RAM (critical on 60 GiB hosts).
    """
    path = Path(path)
    with path.open("rb") as f:
        hdr_bytes = f.read(EXTMTP_HEADER_SIZE)
        if len(hdr_bytes) != EXTMTP_HEADER_SIZE:
            raise ValueError(f"{path}: truncated EXTMTP01 header")
    magic, version, dim, top_k, vocab, flags, _, num_tokens, *_ = struct.unpack(EXTMTP_HEADER_FMT, hdr_bytes)
    if magic != EXTMTP_MAGIC or version != 1:
        raise ValueError(f"{path}: bad EXTMTP01 magic/version ({magic!r}, v{version})")
    rec_bytes = 8 + 2 * dim + 8 * top_k
    file_size = path.stat().st_size
    avail = (file_size - EXTMTP_HEADER_SIZE) // rec_bytes
    n = min(num_tokens if num_tokens > 0 else avail, avail)
    if max_tokens is not None:
        n = min(n, max_tokens)

    dtype = np.dtype(
        [
            ("token_id", "<i4"),
            ("seq_pos", "<u4"),
            ("h_bf16", "<u2", (dim,)),
            ("topk_ids", "<i4", (top_k,)),
            ("topk_logits", "<f4", (top_k,)),
        ]
    )
    mm = np.memmap(path, dtype=dtype, mode="r", offset=EXTMTP_HEADER_SIZE, shape=(n,))
    meta = {
        "hidden_dim": dim,
        "top_k": top_k,
        "vocab_size": vocab,
        "flags": flags,
        "num_tokens": n,
    }
    return meta, mm


def read_extmtp_shard(path: str | Path, max_tokens: int | None = None) -> dict[str, Any]:
    """Read an Extensa EXTMTP01 binary hidden-state shard into tensors."""
    meta, arr = open_extmtp_memmap(path, max_tokens=max_tokens)
    h_u16 = torch.from_numpy(np.array(arr["h_bf16"], copy=True))
    h_bf16 = h_u16.view(torch.bfloat16)
    return {
        **meta,
        "token_ids": torch.from_numpy(np.array(arr["token_id"], copy=True)),
        "seq_pos": torch.from_numpy(np.array(arr["seq_pos"], dtype=np.int64, copy=True)),
        "h_last": h_bf16,
        "topk_ids": torch.from_numpy(np.array(arr["topk_ids"], copy=True)),
        "topk_logits": torch.from_numpy(np.array(arr["topk_logits"], copy=True)),
    }


class ExplicitFp32MtpReference:
    """Independent scalar-faithful FP32 reference of Extensa `mtp_step` (`engine_decode.cpp:1022`)."""

    def __init__(self, layer: Mistral5MtpLayer) -> None:
        self.layer = layer
        self.cfg = layer.config
        self.k_cache: list[torch.Tensor] = []
        self.v_cache: list[torch.Tensor] = []
        self.ik_cache: list[torch.Tensor] = []
        self.is_cache: list[torch.Tensor] = []

    def reset(self) -> None:
        self.k_cache.clear()
        self.v_cache.clear()
        self.ik_cache.clear()
        self.is_cache.clear()

    @torch.no_grad()
    def step(self, embed: torch.Tensor, prev_hidden: torch.Tensor, full_draft: bool = True) -> torch.Tensor | None:
        """Run one single-token step (`embed`, `prev_hidden` of shape [D])."""
        L = self.layer
        cfg = self.cfg
        eps = cfg.rms_norm_eps

        e_n = rms_norm(embed.float(), L.mtp_norm_e.float(), eps)
        h_n = rms_norm(prev_hidden.float(), L.mtp_norm_h.float(), eps)
        concat = torch.cat([e_n, h_n], dim=-1)
        residual = F.linear(concat, L.mtp_linear.weight.float())
        x_attn = rms_norm(residual, L.attention_norm.float(), eps)

        k = F.linear(x_attn, L.wk.weight.float()).to(torch.bfloat16)
        v = F.linear(x_attn, L.wv.weight.float()).to(torch.bfloat16)
        self.k_cache.append(k)
        self.v_cache.append(v)

        ik_raw = F.linear(x_attn, L.indexer_wk.weight.float())
        ik_ln = F.layer_norm(ik_raw, (cfg.dsa_indexer_dim,), L.indexer_k_norm.weight.float(),
                             L.indexer_k_norm.bias.float(), cfg.dsa_indexer_eps)
        ik_fp8, ik_sc = quant_e4m3_block(ik_ln, cfg.dsa_indexer_dim, floor=1e-10)
        self.ik_cache.append(ik_fp8.squeeze(0))
        self.is_cache.append(ik_sc.squeeze(0))
        if not full_draft:
            return None

        q = F.linear(x_attn, L.wq.weight.float()).view(cfg.num_attention_heads, cfg.head_dim)
        k_all = torch.stack(self.k_cache, dim=0).float()  # [T, head_dim]
        v_all = torch.stack(self.v_cache, dim=0).float()  # [T, head_dim]
        seq_len = k_all.shape[0]
        if seq_len > cfg.dsa_topk:
            norm_q = F.layer_norm(x_attn, (cfg.hidden_size,), L.indexer_q_input_norm.weight.float(),
                                  L.indexer_q_input_norm.bias.float(), cfg.dsa_indexer_eps)
            iq_raw = F.linear(norm_q, L.indexer_wq_b.weight.float()).view(cfg.dsa_indexer_heads, cfg.dsa_indexer_dim)
            iq_fp8, iq_sc = quant_e4m3_block(iq_raw, cfg.dsa_indexer_dim, floor=1e-10)
            w_proj = F.linear(x_attn, L.indexer_weights_proj.weight.float())
            scaled = w_proj * iq_sc.squeeze(-1) * ((cfg.dsa_indexer_dim * cfg.dsa_indexer_heads) ** -0.5)
            ik_mat = torch.stack(self.ik_cache, dim=0).float()
            is_vec = torch.stack(self.is_cache, dim=0).float()
            dot = (iq_fp8.squeeze(-2).float() @ ik_mat.T).relu()
            scores = (scaled[:, None] * dot).sum(dim=0) * is_vec
            sel = scores.argsort(descending=True, stable=True)[: cfg.dsa_topk].sort().values
        else:
            sel = torch.arange(seq_len, device=embed.device)

        logits = (q @ k_all[sel].T) * (cfg.head_dim ** -0.5)
        ctx = (logits.softmax(dim=-1) @ v_all[sel]).reshape(-1)
        delta = F.linear(ctx, L.wo.weight.float())
        res_mid = residual + delta

        shared_in = rms_norm(res_mid, L.ffn_norm.float(), eps)
        moe_in = rms_norm(residual, L.shortcut_moe_pre_norm.float(), eps) if cfg.shortcut_moe else shared_in

        r_logits = F.linear(moe_in, L.gate.weight.float())
        r_scores = torch.sigmoid(r_logits)
        r_keys = (r_scores if cfg.router_bias_space == "score" else r_logits) + L.router_biases.float()
        ids = r_keys.argsort(descending=True, stable=True)[: cfg.num_experts_per_tok]
        selected = r_scores[ids]
        weights = cfg.routed_scale * (selected / (selected.sum() + 1e-20))
        latent = F.linear(moe_in, L.routed_expert_down_proj.weight.float())
        mixed = torch.zeros_like(latent)
        for slot, e in enumerate(ids.tolist()):
            w1 = dequant_mxfp4(L.experts_w1_weight[e], L.experts_w1_scale[e])
            w2 = dequant_mxfp4(L.experts_w2_weight[e], L.experts_w2_scale[e])
            h = clamped_relu2(F.linear(latent, w1), cfg.squared_relu_tanh_clamp_scale)
            mixed = mixed + weights[slot] * F.linear(h, w2)
        routed_out = F.linear(rms_norm(mixed, L.routed_expert_norm.float(), eps), L.routed_expert_up_proj.weight.float())
        sh_h = clamped_relu2(F.linear(shared_in, L.shared_w1.weight.float()), cfg.squared_relu_tanh_clamp_scale)
        shared_out = F.linear(sh_h, L.shared_w2.weight.float())
        return rms_norm(res_mid + routed_out + shared_out, L.mtp_norm.float(), eps)


class _StepCache:
    def __init__(self) -> None:
        self.prefix_k: list[torch.Tensor] = []
        self.prefix_v: list[torch.Tensor] = []
        self.prefix_ik: list[torch.Tensor] = []
        self.prefix_ik_scale: list[torch.Tensor] = []
        self.new_k: torch.Tensor
        self.new_v: torch.Tensor
        self.new_ik: torch.Tensor
        self.new_ik_scale: torch.Tensor

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, **kwargs: Any):
        self.new_k, self.new_v = k, v
        if not self.prefix_k:
            return k, v
        return torch.cat([*self.prefix_k, k], dim=-2), torch.cat([*self.prefix_v, v], dim=-2)

    def commit(self) -> None:
        self.prefix_k.append(self.new_k)
        self.prefix_v.append(self.new_v)
        self.prefix_ik.append(self.new_ik)
        self.prefix_ik_scale.append(self.new_ik_scale)

    def clone_state(self) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        return (list(self.prefix_k), list(self.prefix_v), list(self.prefix_ik), list(self.prefix_ik_scale))

    def restore_state(self, state: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]) -> None:
        self.prefix_k, self.prefix_v, self.prefix_ik, self.prefix_ik_scale = [list(x) for x in state]


@torch.no_grad()
def run_parity_gate(
    layer: Mistral5MtpLayer,
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_ids: torch.Tensor,
    h_last: torch.Tensor,
    steps: int = 256,
    max_depth: int = 3,
    min_cos: float = 0.9999,
    max_logit_diff: float = 0.05,
    ref_draft_hiddens: torch.Tensor | None = None,
    ref_draft_tokens: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run multi-step MTP parity gate across `steps` positions (K=1..max_depth).

    Compares `Mistral5MtpLayer` against either an external Extensa reference
    (`ref_draft_hiddens` / `ref_draft_tokens`) or `ExplicitFp32MtpReference`.
    """
    device = next(layer.parameters()).device
    dtype = next(layer.parameters()).dtype
    n_avail = min(steps, len(token_ids) - max_depth - 1)
    if n_avail <= 0:
        raise ValueError(f"Need at least {max_depth + 2} tokens, got {len(token_ids)}")

    ref = ExplicitFp32MtpReference(layer)
    cache = _StepCache()
    # Keep lm_head compact (BF16 = 1.5 GiB on device) and compute exact FP32 matvec in 32K-row tiles (~384 MiB temp).
    lm_store_dtype = torch.bfloat16 if lm_head_weight.dtype == torch.bfloat16 else torch.float32
    lm_head_dev = lm_head_weight.to(device=device, dtype=lm_store_dtype)
    vocab_size = lm_head_dev.shape[0]
    lm_tile_rows = 32768

    def _compare_logits_fp32(v_out: torch.Tensor, v_ref: torch.Tensor) -> tuple[float, int, int]:
        pair = torch.stack((v_out, v_ref), dim=0)  # [2, D] fp32
        max_diff = 0.0
        best_out_val = float("-inf")
        best_out_id = -1
        best_ref_val = float("-inf")
        best_ref_id = -1
        for start in range(0, vocab_size, lm_tile_rows):
            end = min(start + lm_tile_rows, vocab_size)
            tile_f32 = lm_head_dev[start:end].float()
            logits = F.linear(pair, tile_f32)
            diff = float((logits[0] - logits[1]).abs().max().item())
            if diff > max_diff:
                max_diff = diff
            ov, oi = logits[0].max(dim=-1)
            if float(ov.item()) > best_out_val:
                best_out_val = float(ov.item())
                best_out_id = start + int(oi.item())
            rv, ri = logits[1].max(dim=-1)
            if float(rv.item()) > best_ref_val:
                best_ref_val = float(rv.item())
                best_ref_id = start + int(ri.item())
        return max_diff, best_out_id, best_ref_id

    cos_vals: list[float] = []
    logit_diffs: list[float] = []
    top1_matches = 0
    top1_total = 0

    for t in range(n_avail):
        tok_t = int(token_ids[t + 1].item())
        emb_t = embed_weight[tok_t].to(device=device, dtype=dtype)
        h_t = h_last[t].to(device=device, dtype=dtype)

        # Save KV state at anchor t before multi-step rollout K=1..max_depth
        base_cache = cache.clone_state()
        ref_k_len = len(ref.k_cache)

        cur_h = h_t.view(1, 1, -1)
        cur_ref_h = h_t.float()
        cur_tok = tok_t

        for depth in range(max_depth):
            emb_step = embed_weight[cur_tok].to(device=device, dtype=dtype).view(1, 1, -1)
            out_h = layer(cur_h, emb_step, attention_mask=None, past_key_values=cache)
            cache.commit()

            if ref_draft_hiddens is not None and depth == 0:
                ref_h = ref_draft_hiddens[t].to(device=device, dtype=torch.float32)
            else:
                ref_h = ref.step(embed_weight[cur_tok].to(device=device), cur_ref_h, full_draft=True)
                assert ref_h is not None

            out_vec = out_h.view(-1).float()
            cos = float(F.cosine_similarity(out_vec.unsqueeze(0), ref_h.unsqueeze(0), dim=-1).item())
            cos_vals.append(cos)

            max_diff_step, pred_id, ref_id_computed = _compare_logits_fp32(out_vec, ref_h)
            logit_diffs.append(max_diff_step)
            if ref_draft_tokens is not None and depth == 0:
                ref_id = int(ref_draft_tokens[t].item())
            else:
                ref_id = ref_id_computed
            top1_matches += int(pred_id == ref_id)
            top1_total += 1

            cur_h = out_h
            cur_ref_h = ref_h
            cur_tok = int(token_ids[t + depth + 2].item())

        # Advance persistent KV cache by only step 0 (matching Extensa catchup semantics)
        cache.restore_state(base_cache)
        layer(h_t.view(1, 1, -1), emb_t.view(1, 1, -1), attention_mask=None, past_key_values=cache)
        cache.commit()
        ref.k_cache = ref.k_cache[:ref_k_len]
        ref.v_cache = ref.v_cache[:ref_k_len]
        ref.ik_cache = ref.ik_cache[:ref_k_len]
        ref.is_cache = ref.is_cache[:ref_k_len]
        ref.step(embed_weight[tok_t].to(device=device), h_t.float(), full_draft=False)

    min_cos_obs = min(cos_vals)
    mean_cos_obs = sum(cos_vals) / len(cos_vals)
    max_diff_obs = max(logit_diffs)
    top1_pct = 100.0 * top1_matches / max(top1_total, 1)
    passed = (min_cos_obs >= min_cos) and (max_diff_obs < max_logit_diff) and (top1_matches == top1_total)
    return {
        "passed": passed,
        "steps": n_avail,
        "max_depth": max_depth,
        "total_checks": top1_total,
        "min_cos": min_cos_obs,
        "mean_cos": mean_cos_obs,
        "max_logit_diff": max_diff_obs,
        "top1_matches": top1_matches,
        "top1_total": top1_total,
        "top1_pct": top1_pct,
        "gate_min_cos": min_cos,
        "gate_max_logit_diff": max_logit_diff,
    }


def self_test() -> None:
    torch.manual_seed(42)
    cfg = Mistral5MtpConfig(
        hidden_size=32,
        vocab_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        dsa_topk=16,
        dsa_indexer_heads=2,
        dsa_indexer_dim=8,
        num_experts=8,
        num_experts_per_tok=2,
        expert_latent_dim=32,
        expert_hidden_dim=32,
        shortcut_moe=True,
        _attn_implementation="eager",
    )
    layer = Mistral5MtpLayer(cfg)
    with torch.no_grad():
        layer.experts_w1_weight.random_(0, 256)
        layer.experts_w1_scale.fill_(124)
        layer.experts_w2_weight.random_(0, 256)
        layer.experts_w2_scale.fill_(124)
    embed_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.2
    lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.2
    token_ids = torch.randint(0, cfg.vocab_size, (262,))
    h_last = torch.randn(262, cfg.hidden_size) * 0.5

    res = run_parity_gate(layer, embed_w, lm_w, token_ids, h_last, steps=256, max_depth=3)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)
    print("PASS: 256-step synthetic MTP parity gate (K=1..3, sparse indexer active past t=16)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--extmtp", type=Path, help="EXTMTP01 hidden-state shard dumped by Extensa")
    parser.add_argument("--extensa-ref-npz", type=Path, default=None, help="Optional .npz with Extensa draft_hiddens & draft_tokens")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--min-cos", type=float, default=0.9999)
    parser.add_argument("--max-logit-diff", type=float, default=0.05)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--predequant-experts", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if not args.model_dir or not args.extmtp:
        parser.error("--model-dir and --extmtp are required (or pass --self-test)")

    params = json.loads((args.model_dir / "params.json").read_text(encoding="utf-8"))
    cfg = Mistral5MtpConfig.from_params_json(params, predequant_experts=args.predequant_experts, _attn_implementation="eager")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    layer = Mistral5MtpLayer(cfg)
    layer.load_from_mistral5_checkpoint(args.model_dir, dtype=dtype)
    layer = layer.to(device=args.device, dtype=dtype).eval()

    from safetensors import safe_open

    embed_w = lm_w = None
    for shard in sorted(args.model_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as h:
            keys = set(h.keys())
            if "tok_embeddings.weight" in keys:
                embed_w = h.get_tensor("tok_embeddings.weight")
            if "output.weight" in keys:
                lm_w = h.get_tensor("output.weight")
    if embed_w is None or lm_w is None:
        raise RuntimeError("Missing tok_embeddings.weight or output.weight in model_dir")

    shard_data = read_extmtp_shard(args.extmtp, max_tokens=args.steps + args.max_depth + 2)
    ref_h = ref_tok = None
    if args.extensa_ref_npz is not None:
        npz = np.load(args.extensa_ref_npz)
        if "draft_hiddens" in npz:
            ref_h = torch.from_numpy(npz["draft_hiddens"])
        if "draft_tokens" in npz:
            ref_tok = torch.from_numpy(npz["draft_tokens"])

    res = run_parity_gate(
        layer,
        embed_w,
        lm_w,
        shard_data["token_ids"],
        shard_data["h_last"],
        steps=args.steps,
        max_depth=args.max_depth,
        min_cos=args.min_cos,
        max_logit_diff=args.max_logit_diff,
        ref_draft_hiddens=ref_h,
        ref_draft_tokens=ref_tok,
    )
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        print("FAIL: MTP parity gate did NOT pass — DO NOT launch training!", file=sys.stderr)
        sys.exit(1)
    print("PASS: MTP 256-step parity gate PASSED — safe to launch FastMTP training.")


if __name__ == "__main__":
    main()
