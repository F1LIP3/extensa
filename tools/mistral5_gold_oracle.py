#!/usr/bin/env python3
"""Text-only reference for Mistral 5 Nano Preview consolidated checkpoints.

    python3 tools/mistral5_gold_oracle.py --self-test
    python3 tools/mistral5_gold_oracle.py --mode layer-probe --model-dir MODEL \
        --output probe.npz --layer 5 --token-ids 1,42,99
    python3 tools/mistral5_gold_oracle.py --mode full-logits --model-dir MODEL \
        --output gold.f32 --token-ids @ids.json --device cuda --kv-cache bf16
    python3 tools/eval_kld.py gold.f32 candidate.f32 --vocab 262144

Token IDs are preferred for exact alignment. --prompt encodes plain Tekken
text with BOS and uses mistral-common. The PyTorch path needs NumPy, PyTorch
with E4M3FN support and Safetensors. vLLM additionally requires a Mistral 5
build with raw_logits and full-vocabulary logprobs support.

A probe starts with zero convolution/recurrent state and uses three copies
of the token embeddings, or --residual-in with a NumPy [T,3,D] array from
another engine. It runs only the named sublayer (including a folded E).
Full logits are teacher-forced: row i predicts the token after IDs[:i+1].
Outputs use FP32 accumulators with explicit precision boundaries. Different
kernel reduction order and quantized activation paths can affect last bits.
For an unquantized dense/BF16 KV baseline, use --dense-mode bf16 --kv-cache bf16.
The vLLM backend repeats the forward for each prefix to bound host logit
memory. The torch backend streams each sublayer once per sequence. Both are
intended for correctness fixtures and evaluation, where latency is secondary.
"""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F


class Checkpoint:
    """Map all shard headers once. Read individual tensors or row slices on demand."""

    def __init__(self, directory, stack):
        from safetensors import safe_open

        shards = sorted(directory.glob("consolidated-*.safetensors"))
        if len(shards) != 4:
            raise ValueError(f"{directory}: expected four consolidated shards, found {len(shards)}")
        self.tensors = {}
        for shard in shards:
            handle = stack.enter_context(safe_open(shard, framework="pt", device="cpu"))
            for key in handle.keys():
                if key in self.tensors:
                    raise ValueError(f"duplicate checkpoint tensor: {key}")
                self.tensors[key] = handle

    def __contains__(self, name):
        return name in self.tensors

    def tensor(self, name):
        return self.tensors[name].get_tensor(name)

    def rows(self, name, first, last):
        return self.tensors[name].get_slice(name)[first:last]

    def shape(self, name):
        return self.tensors[name].get_slice(name).get_shape()


def rms(x, weight, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight.float()


def l2(x):
    x = x.float()
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def e4m3(x):
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def quant_e4m3(x, block, floor=0.0):
    """E4M3 payload and FP32 upward power-of-two scale per block."""
    blocks = x.float().reshape(*x.shape[:-1], -1, block)
    raw = blocks.abs().amax(dim=-1).clamp_min(floor) / 448.0
    bits = (raw.contiguous().view(torch.int32) + 0x7FFFFF) & 0x7F800000
    scale = bits.view(torch.float32)
    divisor = torch.where(scale == 0, 1.0, scale)
    return e4m3(blocks / divisor.unsqueeze(-1)), scale


def dequant_e4m3(payload, scale):
    return (payload.float() * scale.unsqueeze(-1)).flatten(-2)


def dequant_mxfp4(packed, scale):
    """OCP E2M1 (low nibble first) and UE8M0 (255 is NaN)."""
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8:
        raise ValueError("MXFP4 checkpoint weights and scales must be U8")
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    magnitudes = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=packed.device)
    value = magnitudes[(nibbles & 7).long()]
    value = torch.where(nibbles >= 8, -value, value)
    exponent = scale.int()
    factor = torch.ldexp(torch.ones_like(scale, dtype=torch.float32), exponent - 127)
    factor = torch.where(exponent == 255, torch.nan, factor)
    return (value.reshape(*scale.shape, 32) * factor.unsqueeze(-1)).flatten(-2)


def clamped_relu2(x, clamp):
    return (clamp * torch.tanh(x.float() / clamp)).relu().square()


def causal_conv(raw, weight, dtype):
    """Depthwise cross-correlation with zero history, oldest tap first."""
    channels = raw.shape[-1]
    weight = weight.reshape(channels, -1)
    history = weight.shape[-1] - 1
    padded = F.pad(raw.T, (history, 0))
    windows = padded.unfold(-1, history + 1, 1)
    products = (windows.float() * weight.float()[:, None]).to(dtype)
    output = F.silu(products.float().sum(dim=-1).T).to(dtype)
    return output, padded[:, -history:] if history else padded[:, :0]


class Oracle:
    def __init__(self, weights, params, device, dtype, dense_mode="mxfp8", kv_cache="fp8", trace=False):
        self.weights = weights
        self.params = params
        self.device = torch.device(device)
        self.dtype = dtype
        self.dense_mode = dense_mode
        self.kv_cache = kv_cache
        self.trace = {} if trace else None
        self.eps = params["norm_eps"]
        self.wide = params["residual"]["wide_residual"]
        self.clamp = params["squared_relu_tanh_clamp_scale"]

    def get(self, name):
        return self.weights.tensor(name).to(self.device)

    def record(self, **values):
        if self.trace is not None:
            for name, value in values.items():
                self.trace[name] = value.detach().cpu()

    def linear(self, x, name, *, fp32=False):
        weight = self.get(name + ".weight")
        scale_name = name + ".qscale_weight"
        if self.dense_mode == "mxfp8" and scale_name in self.weights:
            scale = self.get(scale_name)
            blocks = weight.float().reshape(*scale.shape, 32)
            quant_weight = e4m3(blocks / scale.unsqueeze(-1))
            payload, xscale = quant_e4m3(x, 32)
            output = F.linear(dequant_e4m3(payload, xscale), dequant_e4m3(quant_weight, scale))
        else:
            output = F.linear(x.float(), weight.float())
        return output if fp32 else output.to(self.dtype)

    def read(self, h, reader, norm, tag):
        gate = self.get(reader + ".read_logit").float().sigmoid()
        raw = (h.float() * gate[:, None]).sum(dim=-2)
        x = rms(raw, self.get(norm + ".weight"), self.eps).to(self.dtype)
        self.record(**{tag + "_gate": gate, tag + "_raw": raw, tag: x})
        return x

    def write(self, h, delta, connection, tag):
        writer = connection + ".writer"
        gain = 2 * self.get(writer + ".write_logit").float().sigmoid()
        retention = self.get(writer + ".discount.retention_logit").float()
        rho = 1 - self.wide["retention"]["max_forget"] * (-retention).sigmoid()
        out = (rho[:, None] * h.float() + gain[:, None] * delta.float().unsqueeze(-2)).to(self.dtype)
        self.record(**{tag + "_gain": gain, tag + "_retention": rho, tag: out})
        return out

    def gdp(self, x, prefix):
        cfg = self.params["gdp"]
        heads, dk, dv = cfg["n_qk_heads"], cfg["qk_head_dim"], cfg["v_head_dim"]
        updates = cfg["num_householder"]
        q_raw = self.linear(x, prefix + ".wq")
        k_raw = self.linear(x, prefix + ".wk")
        v_raw = self.linear(x, prefix + ".wv")
        # Each convolution is channel-independent. Apply it in checkpoint order,
        # then transpose K, V and beta to [token, update, head, channel].
        q_conv, q_tail = causal_conv(q_raw, self.get(prefix + ".q_conv1d.weight"), self.dtype)
        k_conv, k_tail = causal_conv(k_raw, self.get(prefix + ".k_conv1d.weight"), self.dtype)
        v_conv, v_tail = causal_conv(v_raw, self.get(prefix + ".v_conv1d.weight"), self.dtype)
        q = l2(q_conv.reshape(-1, heads, dk)) * dk**-0.5
        k = l2(k_conv.reshape(-1, heads, updates, dk).transpose(1, 2))
        v = v_conv.reshape(-1, heads, updates, dv).transpose(1, 2).float()
        z = self.linear(x, prefix + ".wo_gate").reshape(-1, heads, dv)
        a = self.linear(x, prefix + ".w_decay", fp32=True)
        b = self.linear(x, prefix + ".w_beta", fp32=True).reshape(-1, heads, updates).transpose(1, 2)
        log_decay = -self.get(prefix + ".decay.A_log").float().exp() * F.softplus(
            a + self.get(prefix + ".decay.dt_bias").float()
        )
        lower_bound = cfg["decay"]["lower_bound"]
        if lower_bound is not None:
            log_decay = log_decay.clamp_min(lower_bound)
        alpha, beta = log_decay.exp(), b.sigmoid()
        state = x.new_zeros((heads, dv, dk), dtype=torch.float32)
        readouts = []
        for t in range(len(x)):
            state = alpha[t, :, None, None] * state
            for j in range(updates):
                key = k[t, j]
                prediction = (state @ key.unsqueeze(-1)).squeeze(-1)
                error = beta[t, j, :, None] * (v[t, j] - prediction)
                state = state + error.unsqueeze(-1) * key.unsqueeze(-2)
            readouts.append((state @ q[t].unsqueeze(-1)).squeeze(-1))
        readout = torch.stack(readouts)
        gated = readout * F.silu(z.float())
        weight = self.get(prefix + ".o_norm.weight").reshape(heads, dv)
        normalized = rms(gated, weight, 1e-5).to(self.dtype)
        out = self.linear(normalized.flatten(1), prefix + ".wo")
        self.record(gdp_q_raw=q_raw, gdp_k_raw=k_raw, gdp_v_raw=v_raw,
                    gdp_q=q, gdp_k=k, gdp_v=v, gdp_log_decay=log_decay, gdp_alpha=alpha,
                    gdp_beta=beta, gdp_z=z, gdp_state=state, gdp_readout=readout,
                    gdp_gated=gated, gdp_group_norm=normalized, gdp_output=out,
                    gdp_q_conv_tail=q_tail, gdp_k_conv_tail=k_tail, gdp_v_conv_tail=v_tail)
        return out

    def layer_norm(self, x, name, eps):
        return F.layer_norm(x.float(), (x.shape[-1],), self.get(name + ".weight").float(),
                            self.get(name + ".bias").float(), eps).to(self.dtype)

    def dsa(self, x, prefix):
        cfg = self.params["dsa"]
        heads, width, topk = cfg["n_heads"], cfg["head_dim"], cfg["topk"]
        d = self.params["head_dim"]
        q = self.linear(x, prefix + ".wq").reshape(-1, self.params["n_heads"], d)
        k = self.linear(x, prefix + ".wk")
        v = self.linear(x, prefix + ".wv")
        simulated = self.kv_cache == "fp8" or self.trace is not None
        reference = self.kv_cache == "bf16" or self.trace is not None
        if reference:
            k_bf16, v_bf16 = k.bfloat16(), v.bfloat16()
        if simulated:
            kp, ks = quant_e4m3(k, width)
            vp, vs = quant_e4m3(v, width)
            k_sim, v_sim = dequant_e4m3(kp, ks), dequant_e4m3(vp, vs)
        idx = prefix + ".indexer"
        idx_k = self.layer_norm(self.linear(x, idx + ".wk"), idx + ".k_norm", cfg["norm_eps"])
        ik, iks = quant_e4m3(idx_k, width, 1e-10)
        need_scores = len(x) > topk or self.trace is not None
        if need_scores:
            norm_q = self.layer_norm(x, idx + ".q_input_norm", cfg["norm_eps"])
            idx_q = self.linear(norm_q, idx + ".wq_b").reshape(-1, heads, width)
            iq, iqs = quant_e4m3(idx_q, width, 1e-10)
            weights = self.linear(x, idx + ".weights_proj", fp32=True)
            scaled = weights * iqs.squeeze(-1) * (width * heads)**-0.5
            iq32, ik32 = iq.squeeze(-2).float(), ik.squeeze(-2).float()
        primary, alternate, indices, score_rows = [], [], [], []
        for t in range(len(x)):
            length = t + 1
            if length > topk or self.trace is not None:
                dot = (iq32[t] @ ik32[:length].T).relu()
                scores = (scaled[t, :, None] * dot).sum(dim=0) * iks[:length, 0]
            if length > topk:
                # The input order is absolute position ascending. Stable sort
                # therefore implements the (score, ~idx) ordering.
                selected = scores.argsort(descending=True, stable=True)[:topk].sort().values
            else:
                selected = torch.arange(length, device=x.device)
            if self.kv_cache == "fp8":
                primary.append(self.attend(q[t], k_sim, v_sim, selected))
            else:
                primary.append(self.attend(q[t], k_bf16, v_bf16, selected))
            if self.trace is not None:
                other_k, other_v = (k_bf16, v_bf16) if self.kv_cache == "fp8" else (k_sim, v_sim)
                alternate.append(self.attend(q[t], other_k, other_v, selected))
                indices.append(F.pad(selected.int().cpu(), (0, min(topk, len(x)) - len(selected)), value=-1))
                score_rows.append(F.pad(scores.cpu(), (0, len(x) - length), value=-float("inf")))
        context = torch.stack(primary).flatten(1).to(self.dtype)
        out = self.linear(context, prefix + ".wo")
        if self.trace is not None:
            other = torch.stack(alternate).flatten(1).to(self.dtype)
            other_out = self.linear(other, prefix + ".wo")
            fp8_main = self.kv_cache == "fp8"
            # Physical cache bytes, plus the separate logical tensors for easier inspection.
            scales = torch.cat((ks, vs), dim=-1).contiguous()
            cache = torch.cat((kp.view(torch.uint8).flatten(1), vp.view(torch.uint8).flatten(1),
                               scales.view(torch.uint8)), dim=-1)
            self.record(dsa_q=q, dsa_k_bf16=k_bf16, dsa_v_bf16=v_bf16,
                        dsa_kv_fp8_bytes=cache, dsa_kv_fp8_scales=scales,
                        dsa_index_q=iq.squeeze(-2).view(torch.uint8),
                        dsa_index_k=ik.squeeze(-2).view(torch.uint8),
                        dsa_index_q_scales=iqs.squeeze(-1), dsa_index_k_scales=iks.squeeze(-1),
                        dsa_index_weights=weights, dsa_index_weights_scaled=scaled,
                        dsa_index_scores=torch.stack(score_rows), dsa_indices=torch.stack(indices),
                        dsa_context_fp8=context if fp8_main else other,
                        dsa_context_bf16=other if fp8_main else context,
                        dsa_output_fp8=out if fp8_main else other_out,
                        dsa_output_bf16=other_out if fp8_main else out)
        return out

    @staticmethod
    def attend(q, k, v, selected):
        logits = (q.float() @ k[selected].float().T) * q.shape[-1]**-0.5
        return logits.softmax(dim=-1) @ v[selected].float()

    def mlp(self, x, prefix):
        hidden = clamped_relu2(self.linear(x, prefix + ".w1"), self.clamp).to(self.dtype)
        return self.linear(hidden, prefix + ".w2")

    def expert_linear(self, x, name):
        dense = dequant_mxfp4(self.get(name + ".weight"), self.get(name + ".weight_scale"))
        return F.linear(x.float(), dense)

    def routed_moe(self, x, prefix):
        cfg = self.params["moe"]
        logits = self.linear(x, prefix + ".gate", fp32=True)
        scores = logits.sigmoid()
        keys = scores + self.get(prefix + ".router_biases").float()
        ids = keys.argsort(dim=-1, descending=True, stable=True)[:, :cfg["num_experts_per_tok"]]
        selected = scores.gather(-1, ids)
        weights = cfg["routed_scale"] * (selected / (selected.sum(dim=-1, keepdim=True) + 1e-20))
        latent = self.linear(x, prefix + ".routed_expert_down_proj")
        # Batch each selected expert's tokens and release its unpacked weights
        # before the next expert. Accumulate in per-token router order.
        partials = latent.new_empty((*ids.shape, latent.shape[-1]), dtype=torch.float32)
        for expert in ids.unique().tolist():
            token, slot = torch.where(ids == expert)
            stem = f"{prefix}.experts.{expert}"
            hidden = clamped_relu2(self.expert_linear(latent[token], stem + ".w1"), self.clamp)
            partials[token, slot] = self.expert_linear(hidden.to(self.dtype), stem + ".w2")
        mixed = (partials * weights.unsqueeze(-1)).sum(dim=1)
        norm = rms(mixed, self.get(prefix + ".routed_expert_norm.weight"), self.eps).to(self.dtype)
        out = self.linear(norm, prefix + ".routed_expert_up_proj")
        self.record(router_logits=logits, router_scores=scores, router_selection_scores=keys,
                    router_ids=ids.int(), router_weights=weights, moe_latent_input=latent,
                    moe_expert_outputs=partials, moe_latent_sum=mixed, moe_latent_norm=norm,
                    moe_routed_output=out)
        return out

    def layer(self, h, index):
        pattern = self.params["hybrid_layer_pattern"]
        kind = pattern[index]
        prefix = f"layers.{index}"
        ffn = prefix + ".ffn_connection"
        self.record(residual_input=h)
        if kind == "-":
            x = self.read(h, ffn + ".reader", prefix + ".ffn_norm", "ffn_input")
            delta = self.mlp(x, prefix + ".ffn.ffn")
            return self.write(h, delta, ffn, "residual_output")
        if kind not in "M*":
            raise ValueError(f"sublayer {index} is folded into its preceding mixer")
        connection = prefix + ".attention_connection"
        x = self.read(h, connection + ".reader", prefix + ".attention_norm", "mixer_input")
        mixer = self.gdp if kind == "M" else self.dsa
        delta = mixer(x, prefix + ".attention")
        mid = self.write(h, delta, connection, "residual_post_mixer")
        if pattern[index + 1:index + 2] == "E":
            shortcut = self.read(h, prefix + ".shortcut_moe_reader",
                                 prefix + ".shortcut_moe_pre_norm", "shortcut_input")
            routed = self.routed_moe(shortcut, prefix)
            shared_input = self.read(mid, ffn + ".reader", prefix + ".ffn_norm", "shared_input")
            shared = self.mlp(shared_input, prefix + ".shared_experts")
            self.record(moe_shared_output=shared)
            mid = self.write(mid, routed.float() + shared.float(), ffn, "residual_post_moe")
        self.record(residual_output=mid)
        return mid

    def embed(self, ids):
        # Sparse row reads avoid paging the rest of the 1.5 GiB embedding table.
        name = "tok_embeddings.weight"
        lookup = {i: self.weights.rows(name, i, i + 1) for i in dict.fromkeys(ids)}
        x = torch.cat([lookup[i] for i in ids]).to(self.device, self.dtype)
        return x[:, None, :].repeat(1, self.wide["num_residuals"], 1)

    def logits(self, ids):
        h = self.embed(ids)
        for index, kind in enumerate(self.params["hybrid_layer_pattern"]):
            if kind != "E":
                h = self.layer(h, index)
        x = self.read(h, "wide_residual_readout", "norm", "final_norm").float()
        name = "output.weight"
        vocab = self.params["vocab_size"]
        if tuple(self.weights.shape(name)) != (vocab, x.shape[-1]):
            raise ValueError("output.weight shape disagrees with params.json")
        # Bound each logits slab and each weight read independently of T.
        for batch in x.split(128):
            rows = np.empty((len(batch), vocab), dtype=np.float32)
            for start in range(0, vocab, 4096):
                end = min(start + 4096, vocab)
                tile = self.weights.rows(name, start, end).to(self.device, torch.float32)
                rows[:, start:end] = F.linear(batch, tile).cpu().numpy()
            yield rows


def vllm_logits(directory, ids, vocab, options):
    """Ask the sampler for one complete raw-logit row per prefix."""
    from vllm import LLM, SamplingParams

    engine_args = dict(tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
                       max_model_len=len(ids) + 1, enforce_eager=True)
    engine_args.update(options)
    engine_args.update(model=str(directory), logprobs_mode="raw_logits", max_logprobs=-1)
    engine = LLM(**engine_args)
    sampling = SamplingParams(temperature=0.0, max_tokens=1, logprobs=-1, detokenize=False)
    for length in range(1, len(ids) + 1):
        output = engine.generate([{"prompt_token_ids": ids[:length]}], sampling, use_tqdm=False)[0]
        values = output.outputs[0].logprobs
        if not values or set(values[0]) != set(range(vocab)):
            raise ValueError(f"vLLM prefix {length}: expected raw logits for all {vocab} token IDs")
        yield np.fromiter((values[0][i].logprob for i in range(vocab)),
                          dtype=np.float32, count=vocab)[None, :]


def write_logits(path, batches, vocab, count):
    """Write headerless native-endian float32 rows, replacing only on success."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            seen = 0
            for batch in batches:
                rows = np.asarray(batch, dtype="=f4", order="C")
                if rows.ndim != 2 or rows.shape[1] != vocab or not np.isfinite(rows).all():
                    raise ValueError(f"invalid logits at row {seen}; expected {vocab} finite floats")
                rows.tofile(stream)
                seen += len(rows)
            if seen != count:
                raise ValueError(f"expected {count} logits rows, got {seen}")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def metadata(path, **values):
    Path(str(path) + ".json").write_text(json.dumps(values, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")


def write_probe(path, trace, **info):
    arrays = {}
    for key, tensor in trace.items():
        # NumPy has no portable BF16 dtype. Widen losslessly and describe the
        # storage precision in the sidecar so each C++ test can round-trip it.
        array = tensor.float() if tensor.dtype == torch.bfloat16 else tensor
        arrays[key] = array.numpy()
    with path.open("wb") as stream:
        np.savez(stream, **arrays)
    metadata(path, **info, tensors={
        key: dict(shape=list(value.shape), dtype=str(arrays[key].dtype),
                  torch_dtype=str(value.dtype).removeprefix("torch."))
        for key, value in trace.items()
    })


def read_token_ids(args, vocab):
    if args.token_ids is not None:
        text = args.token_ids
        if text.startswith("@"):
            text = Path(text[1:]).read_text(encoding="utf-8")
        text = text.strip()
        ids = json.loads(text) if text.startswith("[") else [int(i) for i in text.replace(",", " ").split()]
    elif args.prompt is not None:
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        tokenizer = Tekkenizer.from_file(str(args.model_dir / "tekken.json"))
        ids = tokenizer.encode(args.prompt, bos=True, eos=False)
    else:
        return None
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < vocab for i in ids):
        raise ValueError(f"expected a nonempty list of token IDs in [0, {vocab})")
    return ids


def validate_config(params):
    pattern = params["hybrid_layer_pattern"]
    if len(pattern) != params["n_layers"] or set(pattern) - set("M*-E"):
        raise ValueError("invalid Megatron sublayer pattern")
    if any(i == 0 or pattern[i - 1] not in "M*" for i, kind in enumerate(pattern) if kind == "E"):
        raise ValueError("E must immediately follow its mixer")
    dsa = params["dsa"]
    gdp = params["gdp"]
    moe = params["moe"]
    wide = params["residual"]["wide_residual"]
    expected_sharing = ["full" if kind == "*" else "off" for kind in pattern]
    if (params["nope"] != "nope" or params["n_kv_heads"] != 1
            or dsa["sharing"].split(",") != expected_sharing or not dsa["fp8_indexer"]
            or gdp["n_qk_heads"] != gdp["n_v_heads"] or gdp["output_gate"] != "mamba2"
            or gdp["decay"]["activation"] != "softplus"
            or moe["router_bias_space"] != "score" or not moe["shortcut_moe_pos1"]
            or moe["num_shared_experts"] != 1 or not moe["expert_latent_rms_norm"]
            or params["ffn_type"] != "squared_relu" or wide["wide_embedding"]
            or params["tied_embeddings"] or not params["unemb_logits_in_fp32"]):
        raise ValueError("unsupported checkpoint variant; expected Mistral 5 Nano Preview text layout")


def synthetic_fixture(directory):
    """Four tiny shards with overlapping layer prefixes and Nano key layout."""
    from safetensors.torch import save_file

    width, hidden, latent = 32, 32, 32
    rng = torch.Generator().manual_seed(123)
    tensors = {}

    def add(name, *shape):
        tensors[name] = (torch.randn(shape, generator=rng) * .17).bfloat16()

    def connection(name, norm):
        tensors.update({
            name + ".reader.read_logit": torch.tensor([0., .5, -1.]),
            name + ".writer.write_logit": torch.tensor([0., .75, -1.]),
            name + ".writer.discount.retention_logit": torch.full((3,), math.log(99.)),
            norm + ".weight": torch.ones(width),
        })

    def dense(name, out, inp, quant=False):
        add(name + ".weight", out, inp)
        if quant:
            tensors[name + ".qscale_weight"] = torch.full((out, inp // 32), 2**-10)

    def gdp(index):
        stem = f"layers.{index}"
        connection(stem + ".attention_connection", stem + ".attention_norm")
        p = stem + ".attention."
        for name, channels in (("q", 4), ("k", 12), ("v", 12)):
            dense(p + "w" + name, channels, width)
            add(p + name + "_conv1d.weight", channels, 4)
        dense(p + "wo_gate", 4, width)
        dense(p + "w_decay", 2, width)
        dense(p + "w_beta", 6, width)
        dense(p + "wo", width, 4)
        add(p + "decay.A_log", 2)
        add(p + "decay.dt_bias", 2)
        tensors[p + "o_norm.weight"] = torch.ones(4)

    for index in (0, 2, 4):
        gdp(index)
    for index in (1, 3):
        prefix = f"layers.{index}"
        connection(prefix + ".ffn_connection", prefix + ".ffn_norm")
        dense(prefix + ".ffn.ffn.w1", hidden, width, True)
        dense(prefix + ".ffn.ffn.w2", width, hidden, True)
    p = "layers.5"
    connection(p + ".attention_connection", p + ".attention_norm")
    connection(p + ".ffn_connection", p + ".ffn_norm")
    tensors[p + ".shortcut_moe_reader.read_logit"] = torch.zeros(3)
    tensors[p + ".shortcut_moe_pre_norm.weight"] = torch.ones(width)
    for name, channels in (("wk", 16), ("wv", 16), ("wq", 32)):
        dense(p + ".attention." + name, channels, width, True)
    dense(p + ".attention.wo", width, 32, True)
    idx = p + ".attention.indexer."
    dense(idx + "wk", 8, width)
    dense(idx + "wq_b", 16, width, True)
    # Exact tied indexer scores force deterministic sorting past the threshold.
    tensors[idx + "weights_proj.weight"] = torch.zeros(2, width)
    for name, size in (("k_norm", 8), ("q_input_norm", width)):
        tensors[idx + name + ".weight"] = torch.ones(size)
        add(idx + name + ".bias", size)
    dense(p + ".shared_experts.w1", hidden, width, True)
    dense(p + ".shared_experts.w2", width, hidden, True)
    # Expert 1 wins on selection bias although 0 and 2 have equal larger scores.
    tensors[p + ".gate.weight"] = torch.zeros(3, width)
    tensors[p + ".gate.weight"][1, 0] = -.25
    tensors[p + ".router_biases"] = torch.tensor([0., 1., 0.])
    dense(p + ".routed_expert_down_proj", latent, width)
    dense(p + ".routed_expert_up_proj", width, latent)
    tensors[p + ".routed_expert_norm.weight"] = torch.linspace(.5, 1.5, latent)
    for expert in range(2):
        for matrix in ("w1", "w2"):
            name = p + f".experts.{expert}.{matrix}"
            tensors[name + ".weight"] = torch.randint(0, 256, (hidden, latent // 2),
                                                       dtype=torch.uint8, generator=rng)
            tensors[name + ".weight_scale"] = torch.full((hidden, latent // 32), 123, dtype=torch.uint8)
    add("tok_embeddings.weight", 7, width)
    tensors["tok_embeddings.weight"][:, 0] = 1
    dense("output", 7, width)
    tensors["norm.weight"] = torch.ones(width)
    tensors["wide_residual_readout.read_logit"] = torch.zeros(3)
    for shard in range(4):
        save_file(dict(list(tensors.items())[shard::4]),
                  str(directory / f"consolidated-{shard + 1:05d}-of-00004.safetensors"))

    params = dict(
        dim=width, norm_eps=1e-5, n_layers=7, hybrid_layer_pattern="M-M-M*E",
        vocab_size=7, n_heads=2, n_kv_heads=1, head_dim=16, nope="nope",
        tied_embeddings=False, unemb_logits_in_fp32=True, ffn_type="squared_relu",
        squared_relu_tanh_clamp_scale=16.0,
        residual=dict(wide_residual=dict(num_residuals=3, wide_embedding=False,
                                         retention=dict(max_forget=.1))),
        gdp=dict(n_qk_heads=2, n_v_heads=2, qk_head_dim=2, v_head_dim=2, num_householder=3,
                 conv_kernel_size=4, output_gate="mamba2",
                 decay=dict(lower_bound=None, activation="softplus")),
        dsa=dict(n_heads=2, head_dim=8, topk=2, norm_eps=1e-6,
                 sharing="off,off,off,off,off,full,off", fp8_indexer=True),
        moe=dict(num_experts_per_tok=2, routed_scale=3.16, router_bias_space="score",
                 shortcut_moe_pos1=True, num_shared_experts=1, expert_latent_rms_norm=True),
    )
    return params


def self_test():
    from eval_kld import evaluate

    torch.set_num_threads(1)
    close = torch.testing.assert_close
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
        directory = Path(temporary)
        params = synthetic_fixture(directory)
        validate_config(params)
        weights = Checkpoint(directory, stack)
        ref = Oracle(weights, params, "cpu", torch.float32, trace=True)
        ids = [1, 2, 3, 4]
        h = ref.embed(ids)
        h[:, :, 0] = 1
        ref.layer(h, 0)
        trace = ref.trace
        close(trace["residual_post_mixer_retention"], torch.full((3,), .999), rtol=0, atol=1e-7)
        close(trace["mixer_input_raw"], (h * torch.tensor([0., .5, -1.]).sigmoid()[None, :, None]).sum(1))
        close(trace["residual_output"],
              .999 * h + trace["gdp_output"][:, None] * trace["residual_post_mixer_gain"][:, None])
        x = trace["mixer_input"]
        p = "layers.0.attention."
        q_weight = weights.tensor(p + "q_conv1d.weight").float()
        q_raw = trace["gdp_q_raw"]
        q_conv = torch.zeros_like(q_raw)
        for t in range(len(x)):
            q_conv[t] = sum(q_raw[t - 3 + j] * q_weight[:, j]
                            for j in range(4) if t - 3 + j >= 0)
        q_conv = F.silu(q_conv).reshape(len(x), 2, 2)
        expected_q = q_conv / (q_conv.square().sum(-1, keepdim=True) + 1e-6).sqrt() / math.sqrt(2)
        close(trace["gdp_q"], expected_q)
        close(trace["gdp_q_conv_tail"], q_raw[-3:].T)
        expected_beta = (x @ weights.tensor(p + "w_beta.weight").float().T).sigmoid()
        close(trace["gdp_beta"], expected_beta.reshape(-1, 2, 3).transpose(1, 2))
        a = (x @ weights.tensor(p + "w_decay.weight").float().T) + weights.tensor(p + "decay.dt_bias")
        alpha = (-weights.tensor(p + "decay.A_log").float().exp() * torch.log1p(a.exp())).exp()
        close(trace["gdp_alpha"], alpha)
        final_state = torch.zeros(2, 2, 2)
        for t in range(len(x)):
            for head in range(2):
                state = final_state[head] * alpha[t, head]
                for j in range(3):
                    key = trace["gdp_k"][t, j, head]
                    value = trace["gdp_v"][t, j, head]
                    beta = trace["gdp_beta"][t, j, head]
                    state = state @ (torch.eye(2) - beta * torch.outer(key, key)) + beta * torch.outer(value, key)
                close(trace["gdp_readout"][t, head], state @ trace["gdp_q"][t, head])
                final_state[head] = state
        close(trace["gdp_state"], final_state)
        gated = trace["gdp_readout"] * F.silu(trace["gdp_z"])
        close(trace["gdp_group_norm"], gated / (gated.square().mean(-1, keepdim=True) + 1e-5).sqrt())
        print("PASS GDP convolution, FP32 gates, rank-three recurrence, gated group norm and wide residual")

        packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe] * 4], dtype=torch.uint8)
        unpacked = dequant_mxfp4(packed, torch.tensor([[128, 126]], dtype=torch.uint8))
        magnitudes = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
        signed = torch.cat((magnitudes, -magnitudes)).repeat(2)
        close(unpacked, torch.cat((signed * 2, signed / 2))[None], rtol=0, atol=0)
        assert torch.signbit(unpacked[0, 8])
        assert dequant_mxfp4(packed, torch.tensor([[255, 127]], dtype=torch.uint8))[0, :32].isnan().all()
        close(clamped_relu2(torch.tensor([-1000., 0., 16., 1000.]), 16.),
              torch.tensor([0., 0., (16 * math.tanh(1.))**2, 256.]))
        _, scales = quant_e4m3(torch.tensor([[0., 0., 448., 449.]]), 2)
        close(scales, torch.tensor([[0., 2.]]), rtol=0, atol=0)
        print("PASS exact E2M1 nibble order, UE8M0 scale/NaN, clamped ReLU² and upward FP8 scale")

        ref.trace.clear()
        ref.layer(h, 5)
        trace = ref.trace
        assert trace["dsa_indices"].tolist() == [[0, -1], [0, 1], [0, 1], [0, 1]]
        close(trace["dsa_index_scores"].tril(), torch.zeros(4, 4))
        assert torch.isneginf(trace["dsa_index_scores"][0, 1:]).all()
        assert trace["dsa_kv_fp8_bytes"].shape == (4, 2 * 16 + 4 * 4)
        k = trace["dsa_k_bf16"][:2].float()
        v = trace["dsa_v_bf16"][:2].float()
        q = trace["dsa_q"][-1]
        attention = ((q @ k.T) / 4).softmax(-1) @ v
        close(trace["dsa_context_bf16"][-1], attention.flatten())
        assert not torch.equal(trace["dsa_output_bf16"], trace["dsa_output_fp8"])
        assert trace["router_ids"].tolist() == [[1, 0]] * len(h)
        scores = trace["router_scores"]
        assert torch.all(scores[:, 1] < scores[:, 0])
        selected = scores[:, [1, 0]]
        close(trace["router_weights"], 3.16 * selected / selected.sum(-1, keepdim=True))
        mixed = (trace["moe_expert_outputs"] * trace["router_weights"][:, :, None]).sum(1)
        close(trace["moe_latent_sum"], mixed)
        norm = weights.tensor("layers.5.routed_expert_norm.weight")
        close(trace["moe_latent_norm"], rms(mixed, norm, 1e-5))
        close(trace["shortcut_input_raw"], h.sum(1) / 2)
        shared = trace["residual_post_mixer"] * trace["shared_input_gate"][:, None]
        close(trace["shared_input_raw"], shared.sum(1))
        probe = directory / "probe.npz"
        write_probe(probe, trace)
        with np.load(probe) as data:
            np.testing.assert_array_equal(data["router_ids"], trace["router_ids"].numpy())
        # Exercise the indexer score with nonzero positive and negative head
        # weights. Recompute from the emitted E4M3 bytes and scale factors.
        class NonzeroIndexerWeights:
            def __contains__(self, name):
                return name in weights

            def tensor(self, name):
                value = weights.tensor(name)
                if name == "layers.5.attention.indexer.weights_proj.weight":
                    return torch.stack((torch.ones_like(value[0]), -torch.ones_like(value[0])))
                return value

        nonzero = Oracle(NonzeroIndexerWeights(), params, "cpu", torch.float32, trace=True)
        nonzero.dsa(trace["mixer_input"], "layers.5.attention")
        index = nonzero.trace
        query = index["dsa_index_q"].view(torch.float8_e4m3fn).float()
        key = index["dsa_index_k"].view(torch.float8_e4m3fn).float()
        raw = index["dsa_index_weights"]
        expected = []
        for j in range(len(h)):
            terms = []
            for head in range(2):
                q_dequant = query[-1, head] * index["dsa_index_q_scales"][-1, head]
                k_dequant = key[j] * index["dsa_index_k_scales"][j]
                terms.append(torch.dot(q_dequant, k_dequant).relu() * raw[-1, head] / 4)
            expected.append(sum(terms))
        expected = torch.stack(expected)
        assert expected.abs().max() > 0
        close(index["dsa_index_scores"][-1], expected)
        assert index["dsa_indices"][-1].tolist() == sorted(
            sorted(range(len(h)), key=lambda j: (-expected[j].item(), j))[:2]
        )
        print("PASS DSA scaled scores, causal tie-break, FP8/BF16 KV, score-space routing, latent norm and shortcut reads")

        bf16 = Oracle(weights, params, "cpu", torch.bfloat16, kv_cache="bf16")
        gold = directory / "gold.f32"
        write_logits(gold, bf16.logits(ids), params["vocab_size"], len(ids))
        report, _ = evaluate(gold, gold, params["vocab_size"], "f32")
        assert report["kld"] == 0 and report["rows"] == len(ids) and report["top1_pct"] == 100
        assert gold.stat().st_size == len(ids) * params["vocab_size"] * 4
        print("PASS BF16 full streaming forward and eval_kld.py float32 round-trip")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--mode", choices=("layer-probe", "full-logits"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, help="Probe .npz or full logits .f32; also writes PATH.json")
    parser.add_argument("--layer", type=int, default=0, help="Checkpoint sublayer index for layer-probe")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--token-ids", help="Comma/space separated IDs, JSON array, or @file")
    inputs.add_argument("--prompt", help="Plain Tekken text with BOS (requires mistral-common)")
    inputs.add_argument("--residual-in", type=Path, help="Layer-probe input NumPy array [T,3,D]")
    parser.add_argument("--backend", choices=("torch", "vllm"), default="torch")
    parser.add_argument("--device", default="auto", help="PyTorch device (auto selects CUDA if available)")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16",
                        help="PyTorch activation storage and rounding boundaries")
    parser.add_argument("--kv-cache", choices=("fp8", "bf16"), default="fp8",
                        help="KV used for the PyTorch result; probes also dump both attention outputs")
    parser.add_argument("--dense-mode", choices=("mxfp8", "bf16"), default="mxfp8",
                        help="Use checkpoint-scaled MXFP8 weights and activations, or original BF16 weights")
    parser.add_argument("--vllm-options", default="{}", help="JSON object of extra vLLM LLM engine arguments")
    args = parser.parse_args()
    if args.self_test:
        with torch.inference_mode():
            self_test()
        return
    if not args.mode or not args.model_dir or not args.output:
        parser.error("--mode, --model-dir and --output are required")
    if args.mode == "layer-probe" and args.backend != "torch":
        parser.error("layer-probe uses the torch backend")
    if args.residual_in is not None and args.mode != "layer-probe":
        parser.error("--residual-in requires layer-probe mode")
    if args.token_ids is None and args.prompt is None and args.residual_in is None:
        parser.error("provide --token-ids, --prompt or --residual-in")
    if args.mode == "full-logits" and args.output.suffix.lower() == ".txt":
        parser.error("full-logits writes binary float32; use a .f32 output path")

    try:
        params = json.loads((args.model_dir / "params.json").read_text(encoding="utf-8"))
        validate_config(params)
        vocab = params["vocab_size"]
        ids = read_token_ids(args, vocab)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        info = dict(backend=args.backend, token_ids=ids)
        if args.backend == "torch":
            info.update(dtype=args.dtype, dense_mode=args.dense_mode, kv_cache=args.kv_cache)
        with torch.inference_mode(), ExitStack() as stack:
            if args.backend == "vllm":
                opts = json.loads(args.vllm_options)
                if not isinstance(opts, dict):
                    raise ValueError("--vllm-options must be a JSON object")
                batches = vllm_logits(args.model_dir, ids, vocab, opts)
            else:
                ckpt = Checkpoint(args.model_dir, stack)
                ref = Oracle(ckpt, params, device, dtype, args.dense_mode, args.kv_cache,
                             trace=args.mode == "layer-probe")
                batches = None
            if args.mode == "layer-probe":
                if not 0 <= args.layer < params["n_layers"]:
                    raise ValueError("layer index is out of range")
                if args.residual_in is None:
                    h = ref.embed(ids)
                else:
                    array = np.load(args.residual_in, allow_pickle=False)
                    expected = (ref.wide["num_residuals"], params["dim"])
                    if (not isinstance(array, np.ndarray) or not np.issubdtype(array.dtype, np.floating)
                            or array.ndim != 3 or not len(array) or array.shape[1:] != expected
                            or not np.isfinite(array).all()):
                        raise ValueError(f"--residual-in must be a finite floating array [T,{expected[0]},{expected[1]}]")
                    h = torch.from_numpy(array.astype(np.float32, copy=False)).to(device, dtype)
                ref.layer(h, args.layer)
                write_probe(args.output, ref.trace, **info, sublayer=args.layer,
                            kind=params["hybrid_layer_pattern"][args.layer], tokens=len(h))
            else:
                if batches is None:
                    batches = ref.logits(ids)
                write_logits(args.output, batches, vocab, len(ids))
                metadata(args.output, **info, rows=len(ids), vocab=vocab, format="native-float32-row-major")
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
