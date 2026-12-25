"""Numerically exact, CPU-testable losses, manual-VJP chunked projections, and checks for v05 trainers."""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

QWEN4_VOCAB_SIZE = 248320
DEFAULT_MAX_SEQ_LEN = 16384
DEFAULT_CHUNK_TOKENS = 128
DEFAULT_LORA_SEED = 42
OPSD_TAU_MIN = 3.0
OPSD_TAU_MAX = 5.0


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - np.max(values, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def clipped_forward_kl_np(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    tau: float = 5.0,
) -> float:
    """Mean over tokens of sum_v min(p_T * (log p_T - log p_S), tau)."""
    if tau <= 0 or not math.isfinite(tau):
        raise ValueError("tau must be finite and positive")
    tlog = _log_softmax_np(teacher_logits)
    slog = _log_softmax_np(student_logits)
    if tlog.shape != slog.shape or tlog.ndim < 2:
        raise ValueError("teacher/student logits must have equal [..., vocab] shapes")
    terms = np.minimum(np.exp(tlog) * (tlog - slog), tau)
    return float(terms.sum(axis=-1).mean())


def chunked_hidden_forward_kl_np(
    teacher_hidden: np.ndarray,
    student_hidden: np.ndarray,
    teacher_head: np.ndarray,
    student_head: np.ndarray,
    tau: float = 5.0,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> float:
    """Project hidden states to vocabulary in token chunks; never builds [T,V] globally."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    th = np.asarray(teacher_hidden)
    sh = np.asarray(student_hidden)
    tw = np.asarray(teacher_head)
    sw = np.asarray(student_head)
    if th.shape != sh.shape or th.ndim != 2 or tw.shape != sw.shape or tw.ndim != 2:
        raise ValueError("hidden states and language-model heads must be matching matrices")
    if th.shape[1] != tw.shape[1]:
        raise ValueError("hidden width does not match language-model head")
    total = 0.0
    token_count = th.shape[0]
    if token_count == 0:
        raise ValueError("at least one token is required")
    for start in range(0, token_count, chunk_tokens):
        end = min(token_count, start + chunk_tokens)
        tlogits = th[start:end] @ tw.T
        slogits = sh[start:end] @ sw.T
        tlog = _log_softmax_np(tlogits)
        slog = _log_softmax_np(slogits)
        total += float(np.minimum(np.exp(tlog) * (tlog - slog), tau).sum())
    return total / token_count


def dapo_per_token_loss_np(token_loss_sums: Sequence[float], active_tokens: Sequence[int]) -> float:
    """Normalize all token-loss sums by the total active-token count."""
    if len(token_loss_sums) != len(active_tokens) or not active_tokens:
        raise ValueError("token loss sums and active token counts must be nonempty and aligned")
    denominator = sum(int(n) for n in active_tokens)
    if denominator <= 0 or any(int(n) < 0 for n in active_tokens):
        raise ValueError("active token counts must be nonnegative with a positive total")
    return sum(float(loss) for loss in token_loss_sums) / denominator


def count_thinking_tokens(text: str) -> int:
    """Count tokens within visible <think> blocks without counting surrounding text."""
    import re

    return sum(len(block.split()) for block in re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL))


def count_trajectory_thinking_tokens(messages: Sequence[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        reasoning = str(message.get("reasoning_content") or "")
        if reasoning:
            total += len(reasoning.split())
        else:
            total += count_thinking_tokens(str(message.get("content") or ""))
    return total


def shape_thinking_reward(
    pass_reward: float,
    thinking_tokens: int,
    thinking_lambda: float,
    target_budget: int = 0,
    cap: int = 0,
) -> float:
    if thinking_tokens < 0 or thinking_lambda < 0:
        raise ValueError("thinking token count and lambda must be nonnegative")
    tokens = min(thinking_tokens, cap) if cap > 0 else thinking_tokens
    excess = max(0, tokens - target_budget) if target_budget > 0 else tokens
    return float(pass_reward) - float(thinking_lambda) * excess


def resolve_trajectory_reward(
    trajectory: dict[str, Any],
    thinking_lambda: float = 0.0,
    thinking_target_budget: int = 0,
    thinking_cap: int = 0,
) -> tuple[float, float, int]:
    """Return (raw_v_exec, grace_or_shaped_reward, thinking_tokens).

    Prefers precomputed grace-zone `trajectory["reward"]` (which already applies effort-scaled
    grace-zone length, loop, slop, and schema-leak penalties) over penalizing uncapped whitespace
    word counts. Falls back to `shape_thinking_reward` on `v_exec` only when `reward` is absent.
    """
    thinking_tokens = count_trajectory_thinking_tokens(trajectory.get("messages") or [])
    raw_v_exec = float(trajectory.get("v_exec", 0))
    precomputed = trajectory.get("reward")
    if precomputed is not None:
        grace_reward = float(precomputed)
        if math.isfinite(grace_reward):
            return raw_v_exec, grace_reward, thinking_tokens
    shaped = shape_thinking_reward(
        raw_v_exec,
        thinking_tokens,
        thinking_lambda,
        target_budget=thinking_target_budget,
        cap=thinking_cap,
    )
    return raw_v_exec, shaped, thinking_tokens


def warmup_cosine_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.10,
    min_lr_ratio: float = 0.10,
) -> float:
    """10% linear warmup followed by cosine decay down to min_lr_ratio * lr."""
    if total_steps <= 1:
        return 1.0
    if not 0.0 <= warmup_frac < 1.0 or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("warmup_frac must be in [0,1) and min_lr_ratio in [0,1]")
    warmup_steps = max(1, int(math.ceil(total_steps * warmup_frac))) if warmup_frac > 0.0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def seed_lora_init(seed: int = DEFAULT_LORA_SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for identical lora_A init across arms."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def order_training_groups(
    groups: Sequence[dict[str, Any]],
    seed: int = DEFAULT_LORA_SEED,
) -> list[dict[str, Any]]:
    """Interleave anchors uniformly across coding groups, moderate difficulty first."""
    coding: list[dict[str, Any]] = []
    anchors: list[dict[str, Any]] = []
    for g in groups:
        is_anchor = (
            str(g.get("source") or "") == "code_math_anchor"
            or str(g.get("harness") or "") == "plain"
            or bool(g.get("is_anchor"))
        )
        (anchors if is_anchor else coding).append(g)

    rng = random.Random(seed)
    rng.shuffle(coding)
    rng.shuffle(anchors)

    def _difficulty_rank(g: dict[str, Any]) -> tuple[int, float]:
        trajs = g.get("trajectories") or []
        if not trajs:
            return (2, 1.0)
        n = len(trajs)
        passed = sum(1 for t in trajs if int(t.get("v_exec", 0)) == 1)
        rate = passed / float(n)
        # Prioritize moderate pass rates (roughly 2/6..4/6) before extreme 1/6 or 5/6 groups.
        dist_mid = abs(rate - 0.5)
        tier = 0 if (0.25 <= rate <= 0.75) else 1
        return (tier, dist_mid)

    coding.sort(key=_difficulty_rank)
    if not anchors or not coding:
        return coding + anchors

    # Interleave anchors evenly across coding groups (~1 anchor per N_coding/N_anchors).
    ordered: list[dict[str, Any]] = []
    stride = max(1.0, len(coding) / float(len(anchors)))
    next_anchor_at = stride
    anchor_idx = 0
    for idx, group in enumerate(coding, 1):
        ordered.append(group)
        while anchor_idx < len(anchors) and idx >= next_anchor_at:
            ordered.append(anchors[anchor_idx])
            anchor_idx += 1
            next_anchor_at += stride
    ordered.extend(anchors[anchor_idx:])
    return ordered


def default_qwen4_cpu_ple_device_map(num_gpus: int = 2, num_layers: int = 40) -> dict[str, int | str]:
    """Canonical Qwen4-35B-A3B layout descriptor pinning Layer-1 PLE N-gram table to CPU."""
    gpus = max(1, int(num_gpus))
    last_gpu = gpus - 1
    prefix = "model.language_model"
    device_map: dict[str, int | str] = {
        f"{prefix}.embed_tokens": 0,
        f"{prefix}.rotary_emb": 0,
        "model.visual": 0,
        f"{prefix}.norm": last_gpu,
        "lm_head": last_gpu,
    }
    for layer_idx in range(num_layers):
        gpu = min(last_gpu, (layer_idx * gpus) // max(1, num_layers))
        if layer_idx == 1:
            device_map[f"{prefix}.layers.1.ple.ple_embedding"] = "cpu"
        else:
            device_map[f"{prefix}.layers.{layer_idx}"] = gpu
    return device_map


def _assign_module_tree(
    module: Any,
    prefix: str,
    default_device: int | str,
    cpu_targets: set[str],
    out: dict[str, int | str],
) -> None:
    """Recursively expand only ancestors of cpu_targets so device_map has zero overlapping keys."""
    if prefix in cpu_targets:
        out[prefix] = "cpu"
        return
    has_cpu_descendant = any(t.startswith(prefix + ".") for t in cpu_targets)
    if not has_cpu_descendant:
        out[prefix] = default_device
        return
    for child_name, child in module.named_children():
        full = f"{prefix}.{child_name}" if prefix else child_name
        _assign_module_tree(child, full, default_device, cpu_targets, out)
    for param_name, _ in module.named_parameters(recurse=False):
        out[f"{prefix}.{param_name}" if prefix else param_name] = default_device
    for buf_name, _ in module.named_buffers(recurse=False):
        out[f"{prefix}.{buf_name}" if prefix else buf_name] = default_device


def build_cpu_ple_device_map(
    model_path: str | Path,
    num_gpus: int | None = None,
) -> dict[str, int | str]:
    """Build an explicit non-overlapping device_map pinning Layer-1 PLE N-gram table to CPU.

    Without explicit CPU pinning, `max_memory={0: "72GiB", 1: "72GiB", "cpu": "140GiB"}` sums to
    144 GiB > ~104 GiB total BF16 weights so accelerate keeps the ~38.15 GiB Layer-1 PLE table on
    GPU (~52 GiB/GPU). Pinning the PLE N-gram table to `"cpu"` drops GPU weights to ~33 GiB/GPU.
    """
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    gpus = max(1, int(num_gpus if num_gpus is not None else torch.cuda.device_count()))
    last_gpu = gpus - 1
    cfg = AutoConfig.from_pretrained(str(model_path))
    with init_empty_weights():
        empty = AutoModelForCausalLM.from_config(cfg)

    all_modules = dict(empty.named_modules())
    lm_prefix = "model.language_model" if "model.language_model" in all_modules else "model"
    lm_mod = all_modules[lm_prefix]
    layers = getattr(lm_mod, "layers", None)
    num_layers = len(layers) if layers is not None else 40

    # Prefer pinning the PLE embedding table submodule itself (keeps ngram shards + offset buffers
    # together on CPU); fall back to ngram_embedding or the Layer-1 ple submodule if needed.
    cpu_targets = {n for n in all_modules if n.endswith(".ple_embedding")}
    if not cpu_targets:
        cpu_targets = {n for n in all_modules if n.endswith(".ngram_embedding")}
    if not cpu_targets:
        cpu_targets = {n for n in all_modules if n.endswith(".layers.1.ple") or n.endswith(".ple")}

    device_map: dict[str, int | str] = {}

    def _assign_root_child(name: str, mod: Any, default_dev: int | str) -> None:
        if name == "model" and lm_prefix == "model.language_model":
            for sub_name, sub_mod in mod.named_children():
                sub_full = f"model.{sub_name}"
                if sub_full == lm_prefix:
                    _assign_lm(sub_full, sub_mod)
                else:
                    _assign_module_tree(sub_mod, sub_full, 0, cpu_targets, device_map)
            for p_name, _ in mod.named_parameters(recurse=False):
                device_map[f"model.{p_name}"] = 0
            for b_name, _ in mod.named_buffers(recurse=False):
                device_map[f"model.{b_name}"] = 0
        elif name == lm_prefix:
            _assign_lm(name, mod)
        else:
            _assign_module_tree(mod, name, default_dev, cpu_targets, device_map)

    def _assign_lm(prefix: str, mod: Any) -> None:
        for sub_name, sub_mod in mod.named_children():
            sub_full = f"{prefix}.{sub_name}"
            if sub_name == "layers":
                for idx, layer_mod in enumerate(sub_mod):
                    gpu = min(last_gpu, (idx * gpus) // max(1, num_layers))
                    _assign_module_tree(layer_mod, f"{sub_full}.{idx}", gpu, cpu_targets, device_map)
            elif sub_name == "norm":
                _assign_module_tree(sub_mod, sub_full, last_gpu, cpu_targets, device_map)
            else:
                _assign_module_tree(sub_mod, sub_full, 0, cpu_targets, device_map)
        for p_name, _ in mod.named_parameters(recurse=False):
            device_map[f"{prefix}.{p_name}"] = 0
        for b_name, _ in mod.named_buffers(recurse=False):
            device_map[f"{prefix}.{b_name}"] = 0

    for top_name, top_mod in empty.named_children():
        default_dev = last_gpu if top_name == "lm_head" else 0
        _assign_root_child(top_name, top_mod, default_dev)
    for p_name, _ in empty.named_parameters(recurse=False):
        device_map[p_name] = 0
    for b_name, _ in empty.named_buffers(recurse=False):
        device_map[b_name] = 0

    pinned = sorted(k for k, v in device_map.items() if v == "cpu")
    print(f"[device_map] gpus={gpus} layers={num_layers} cpu_pinned={pinned}", flush=True)
    return device_map


def forward_hidden_states(core: Any, input_ids: Any) -> Any:
    """Run transformer backbone without materializing full [1, T, V] logits; return [T-1, H]."""
    inner = getattr(core, "model", None)
    if inner is not None:
        out = inner(input_ids=input_ids, use_cache=False)
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is not None:
            return hidden[0, :-1]
        lm = getattr(inner, "language_model", None)
        if lm is not None:
            out_lm = lm(input_ids=input_ids, use_cache=False)
            return out_lm.last_hidden_state[0, :-1]
    out_core = core(input_ids=input_ids, use_cache=False, output_hidden_states=True)
    return out_core.hidden_states[-1][0, :-1]


def qat_distill_loss_np(
    student_logits: np.ndarray,
    teacher_logits: np.ndarray,
    labels: np.ndarray,
    coef: float = 0.5,
    temperature: float = 1.0,
) -> float:
    """Exact (1-coef)*CE + coef*forward-KL; deliberately has no T**2 factor."""
    if not 0.0 <= coef <= 1.0 or temperature <= 0:
        raise ValueError("coef must be in [0,1] and temperature must be positive")
    sl = np.asarray(student_logits, dtype=np.float64) / temperature
    tl = np.asarray(teacher_logits, dtype=np.float64) / temperature
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    sl = sl.reshape((-1, sl.shape[-1]))
    tl = tl.reshape((-1, tl.shape[-1]))
    if sl.shape != tl.shape or len(target) != len(sl) or not len(target):
        raise ValueError("logit/label shapes must align and contain at least one token")
    slsm, tlsm = _log_softmax_np(sl), _log_softmax_np(tl)
    rows = np.arange(len(target))
    if np.any(target < 0) or np.any(target >= sl.shape[-1]):
        raise ValueError("label index outside vocabulary")
    ce = -float(slsm[rows, target].mean())
    forward_kl = float((np.exp(tlsm) * (tlsm - slsm)).sum(axis=-1).mean())
    return (1.0 - coef) * ce + coef * forward_kl


def chunked_hidden_forward_kl_torch(
    teacher_hidden: Any,
    student_hidden: Any,
    lm_head: Any,
    tau: float = 5.0,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    backward: bool = False,
    loss_scale: float = 1.0,
    return_stats: bool = False,
) -> float | dict[str, float]:
    """Detached-leaf manual-VJP chunked clipped forward KL (single backbone backward, zero retain_graph)."""
    import torch
    import torch.nn.functional as F

    if tau <= 0 or chunk_tokens <= 0:
        raise ValueError("tau and chunk_tokens must be positive")
    if teacher_hidden.shape != student_hidden.shape or teacher_hidden.ndim != 2:
        raise ValueError("teacher/student hidden states must be aligned [tokens, hidden] matrices")
    token_count = int(teacher_hidden.shape[0])
    if token_count == 0:
        raise ValueError("at least one token is required")

    lm_weight = lm_head.weight.detach().float()
    h_leaf = student_hidden.detach().requires_grad_(True) if backward else student_hidden.detach()
    total = 0.0
    clipped_argmax = 0

    for start in range(0, token_count, chunk_tokens):
        end = min(token_count, start + chunk_tokens)
        with torch.no_grad():
            teacher_logits = F.linear(teacher_hidden[start:end].float(), lm_weight)
            teacher_logp = F.log_softmax(teacher_logits, dim=-1)
            teacher_prob = teacher_logp.exp()
            teacher_argmax = teacher_logits.argmax(dim=-1)
        if backward:
            student_logits = F.linear(h_leaf[start:end].float(), lm_weight)
            student_logp = F.log_softmax(student_logits, dim=-1)
            raw_terms = teacher_prob * (teacher_logp - student_logp)
            terms = torch.minimum(raw_terms, teacher_logits.new_tensor(tau))
            chunk_mean = terms.sum() / float(token_count)
            total += float(chunk_mean.detach().item())
            with torch.no_grad():
                argmax_terms = raw_terms.gather(-1, teacher_argmax.unsqueeze(-1)).squeeze(-1)
                clipped_argmax += int((argmax_terms > tau).sum().item())
            (chunk_mean * loss_scale).backward()
        else:
            with torch.no_grad():
                student_logits = F.linear(h_leaf[start:end].float(), lm_weight)
                student_logp = F.log_softmax(student_logits, dim=-1)
                raw_terms = teacher_prob * (teacher_logp - student_logp)
                terms = torch.minimum(raw_terms, teacher_logits.new_tensor(tau))
                total += float((terms.sum() / float(token_count)).item())
                argmax_terms = raw_terms.gather(-1, teacher_argmax.unsqueeze(-1)).squeeze(-1)
                clipped_argmax += int((argmax_terms > tau).sum().item())

    if backward and h_leaf.grad is not None:
        student_hidden.backward(h_leaf.grad.to(dtype=student_hidden.dtype))

    if return_stats:
        return {
            "clipped_forward_kl": total,
            "argmax_clipped_frac": clipped_argmax / float(token_count),
            "tokens": float(token_count),
        }
    return total


def chunked_unclipped_forward_kl_torch(
    ref_hidden: Any,
    student_hidden: Any,
    lm_head: Any,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> float:
    """No-grad exact full-vocab forward KL(pi_ref || pi_student) in bounded chunks."""
    import torch
    import torch.nn.functional as F

    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if ref_hidden.shape != student_hidden.shape or ref_hidden.ndim != 2:
        raise ValueError("ref/student hidden states must be aligned [tokens, hidden] matrices")
    token_count = int(ref_hidden.shape[0])
    if token_count == 0:
        raise ValueError("at least one token is required")
    lm_weight = lm_head.weight.detach().float()
    total = 0.0
    with torch.no_grad():
        for start in range(0, token_count, chunk_tokens):
            end = min(token_count, start + chunk_tokens)
            ref_logp = F.log_softmax(F.linear(ref_hidden[start:end].float(), lm_weight), dim=-1)
            stu_logp = F.log_softmax(F.linear(student_hidden[start:end].float(), lm_weight), dim=-1)
            total += float((ref_logp.exp() * (ref_logp - stu_logp)).sum().item())
    return total / float(token_count)


def chunked_qat_distill_torch(
    student_hidden: Any,
    teacher_hidden: Any,
    lm_head: Any,
    labels: Any,
    coef: float = 1.0,
    temperature: float = 1.0,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    backward: bool = False,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    """Detached-leaf manual-VJP chunked QAT/QAD loss (single backbone backward, zero retain_graph)."""
    import torch
    import torch.nn.functional as F

    if not 0.0 <= coef <= 1.0 or temperature <= 0 or chunk_tokens <= 0:
        raise ValueError("invalid QAT distillation coefficient, temperature, or chunk size")
    if student_hidden.shape != teacher_hidden.shape or student_hidden.shape[0] != labels.numel():
        raise ValueError("student, teacher, and label token dimensions must align")
    count = int(labels.numel())
    if count == 0:
        raise ValueError("at least one token is required")

    lm_weight = lm_head.weight.detach().float()
    h_leaf = student_hidden.detach().requires_grad_(True) if backward else student_hidden.detach()
    ce_total = 0.0
    kl_total = 0.0

    for start in range(0, count, chunk_tokens):
        end = min(count, start + chunk_tokens)
        with torch.no_grad():
            teacher_logits = F.linear(teacher_hidden[start:end].float(), lm_weight) / temperature
            teacher_logp = F.log_softmax(teacher_logits, dim=-1)
            teacher_prob = teacher_logp.exp()
        if backward:
            student_logits = F.linear(h_leaf[start:end].float(), lm_weight) / temperature
            student_logp = F.log_softmax(student_logits, dim=-1)
            kl_sum = (teacher_prob * (teacher_logp - student_logp)).sum()
            if coef < 1.0:
                ce_sum = F.cross_entropy(student_logits, labels[start:end], reduction="sum")
                chunk_loss = (((1.0 - coef) * ce_sum + coef * kl_sum) / float(count)) * loss_scale
            else:
                with torch.no_grad():
                    ce_sum = F.cross_entropy(student_logits.detach(), labels[start:end], reduction="sum")
                chunk_loss = (kl_sum / float(count)) * loss_scale
            ce_total += float((ce_sum.detach() / float(count)).item())
            kl_total += float((kl_sum.detach() / float(count)).item())
            chunk_loss.backward()
        else:
            with torch.no_grad():
                student_logits = F.linear(h_leaf[start:end].float(), lm_weight) / temperature
                student_logp = F.log_softmax(student_logits, dim=-1)
                ce_sum = F.cross_entropy(student_logits, labels[start:end], reduction="sum")
                kl_sum = (teacher_prob * (teacher_logp - student_logp)).sum()
                ce_total += float((ce_sum / float(count)).item())
                kl_total += float((kl_sum / float(count)).item())

    if backward and h_leaf.grad is not None:
        student_hidden.backward(h_leaf.grad.to(dtype=student_hidden.dtype))

    return {
        "loss": (1.0 - coef) * ce_total + coef * kl_total,
        "ce": ce_total,
        "forward_kl": kl_total,
    }


def chunked_dpo_hidden_stats_torch(
    policy_hidden: Any,
    ref_hidden: Any,
    lm_head: Any,
    target_ids: Any,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> tuple[float, float, float, float]:
    """No-grad Pass-1 chunked stats from hidden states: (logp_sum, ref_logp_sum, kl_mean, ent_mean)."""
    import torch
    import torch.nn.functional as F

    n_tok = int(target_ids.numel())
    if n_tok <= 0:
        raise ValueError("at least one supervised token is required")
    lm_weight = lm_head.weight.detach().float()
    logp_sum = 0.0
    ref_logp_sum = 0.0
    kl_sum = 0.0
    ent_sum = 0.0
    with torch.no_grad():
        for start in range(0, n_tok, chunk_tokens):
            end = min(n_tok, start + chunk_tokens)
            tgt = target_ids[start:end]
            sl = F.linear(policy_hidden[start:end].float(), lm_weight)
            rl = F.linear(ref_hidden[start:end].float(), lm_weight)
            lsm = F.log_softmax(sl, dim=-1)
            rlsm = F.log_softmax(rl, dim=-1)
            probs = lsm.exp()
            rprobs = rlsm.exp()
            logp_sum += float(lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
            ref_logp_sum += float(rlsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
            ent_sum -= float((probs * lsm).sum().item())
            kl_sum += float((rprobs * (rlsm - lsm)).sum().item())
    return logp_sum, ref_logp_sum, kl_sum / float(n_tok), ent_sum / float(n_tok)


def chunked_dpo_hidden_backward_torch(
    policy_hidden: Any,
    cached_ref_hidden: Any,
    lm_head: Any,
    target_ids: Any,
    coef_logp: float,
    beta_kl: float,
    lambda_h: float,
    loss_scale: float,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
) -> dict[str, float]:
    """Manual-VJP Pass-2 DPO+RPO+KL+entropy backward reusing Pass-1 cached ref hidden states."""
    import torch
    import torch.nn.functional as F

    n_tok = int(target_ids.numel())
    if n_tok <= 0:
        raise ValueError("at least one supervised token is required")
    lm_weight = lm_head.weight.detach().float()
    h_leaf = policy_hidden.detach().requires_grad_(True)
    logp_sum = 0.0
    kl_sum = 0.0
    ent_sum = 0.0

    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        tgt = target_ids[start:end]
        with torch.no_grad():
            rl = F.linear(cached_ref_hidden[start:end].float(), lm_weight)
            rlsm = F.log_softmax(rl, dim=-1)
            rprobs = rlsm.exp()
        sl = F.linear(h_leaf[start:end].float(), lm_weight)
        lsm = F.log_softmax(sl, dim=-1)
        probs = lsm.exp()
        lp_chunk = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()
        ent_chunk = -(probs * lsm).sum()
        kl_chunk = (rprobs * (rlsm - lsm)).sum()
        chunk_surr = (
            coef_logp * (lp_chunk / float(n_tok))
            + beta_kl * (kl_chunk / float(n_tok))
            - lambda_h * (ent_chunk / float(n_tok))
        ) * loss_scale
        chunk_surr.backward()
        logp_sum += float(lp_chunk.detach().item())
        kl_sum += float(kl_chunk.detach().item())
        ent_sum += float(ent_chunk.detach().item())

    if h_leaf.grad is not None:
        policy_hidden.backward(h_leaf.grad.to(dtype=policy_hidden.dtype))

    return {
        "logp_sum": logp_sum,
        "kl_mean": kl_sum / float(n_tok),
        "ent_mean": ent_sum / float(n_tok),
    }


def chunked_dapo_hidden_backward_torch(
    policy_hidden: Any,
    base_hidden: Any,
    old_hidden: Any,
    lm_head: Any,
    target_ids: Any,
    advantage: float,
    eps_low: float,
    eps_high: float,
    beta_kl: float,
    pg_scale: float,
    kl_scale: float,
    loss_scale: float,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    cispo: bool = False,
    selective_log_softmax_fn: Callable[[Any, Any], Any] | None = None,
) -> dict[str, float]:
    """Manual-VJP chunked Dr.GRPO + DAPO (or opt-in CISPO) backward with zero full-[T,V] logits."""
    import torch
    import torch.nn.functional as F

    n_tok = int(target_ids.numel())
    if n_tok <= 0:
        raise ValueError("at least one supervised token is required")
    lm_weight = lm_head.weight.detach().float()
    h_leaf = policy_hidden.detach().requires_grad_(True)
    same_old_base = old_hidden is base_hidden
    pg_total = 0.0
    kl_total = 0.0
    n_clipped = 0

    for start in range(0, n_tok, chunk_tokens):
        end = min(n_tok, start + chunk_tokens)
        tgt = target_ids[start:end]
        with torch.no_grad():
            bl = F.linear(base_hidden[start:end].float(), lm_weight)
            blsm = F.log_softmax(bl, dim=-1)
            bprobs = blsm.exp()
            if same_old_base:
                old_lp = (
                    selective_log_softmax_fn(bl, tgt)
                    if selective_log_softmax_fn is not None
                    else blsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                )
            else:
                ol = F.linear(old_hidden[start:end].float(), lm_weight)
                old_lp = (
                    selective_log_softmax_fn(ol, tgt)
                    if selective_log_softmax_fn is not None
                    else F.log_softmax(ol, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                )
        sl = F.linear(h_leaf[start:end].float(), lm_weight)
        lsm = F.log_softmax(sl, dim=-1)
        cur_lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        rho = torch.exp(torch.clamp(cur_lp - old_lp, -20.0, 20.0))
        rho_clip = torch.clamp(rho, 1.0 - eps_low, 1.0 + eps_high)
        if cispo:
            # CISPO (arXiv:2506.13585): stop-grad clipped importance weight * A * log pi_theta
            pg_chunk = -(rho_clip.detach() * advantage * cur_lp).sum()
            n_clipped += int(((rho < 1.0 - eps_low) | (rho > 1.0 + eps_high)).sum().item())
        else:
            surr1 = rho * advantage
            surr2 = rho_clip * advantage
            pg_chunk = -torch.minimum(surr1, surr2).sum()
            n_clipped += int((surr2 < surr1).sum().item())
        kl_chunk = (bprobs * (blsm - lsm)).sum()
        chunk_loss = (pg_chunk * pg_scale + beta_kl * kl_chunk * kl_scale) * loss_scale
        chunk_loss.backward()
        pg_total += float(pg_chunk.detach().item())
        kl_total += float(kl_chunk.detach().item())

    if h_leaf.grad is not None:
        policy_hidden.backward(h_leaf.grad.to(dtype=policy_hidden.dtype))

    return {
        "pg_sum": pg_total,
        "kl_sum": kl_total,
        "kl_mean": kl_total * kl_scale,
        "pg_loss": pg_total * pg_scale,
        "n_clipped": float(n_clipped),
    }


def tensor_checksum(tensor: Any) -> str:
    """Stable byte checksum used to guard frozen BF16 MoE expert tensors."""
    import torch

    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def frozen_expert_checksums(model: Any) -> dict[str, str]:
    """Hash named MoE expert parameters and require their original BF16 dtype."""
    checksums = {}
    for name, parameter in model.named_parameters():
        lowered = name.lower()
        if "expert" in lowered or "experts" in lowered:
            if str(parameter.dtype).lower() not in {"torch.bfloat16", "bfloat16"}:
                raise AssertionError(f"frozen MoE expert tensor {name} is not BF16")
            checksums[name] = tensor_checksum(parameter)
    if not checksums:
        raise AssertionError("model exposes no MoE expert tensors to protect")
    return checksums


def assert_expert_checksums(model: Any, before: dict[str, str]) -> None:
    after = frozen_expert_checksums(model)
    if after != before:
        changed = sorted(set(before) ^ set(after) | {k for k in before.keys() & after.keys() if before[k] != after[k]})
        raise AssertionError(f"frozen BF16 MoE expert tensors changed: {changed[:5]}")


def bitwise_snapshot(arrays: dict[str, np.ndarray]) -> dict[str, bytes]:
    """Create a small CPU fixture snapshot preserving exact BF16 storage bits."""
    return {name: np.ascontiguousarray(value).view(np.uint8).tobytes() for name, value in arrays.items()}


def assert_bitwise_snapshot(arrays: dict[str, np.ndarray], before: dict[str, bytes]) -> None:
    after = bitwise_snapshot(arrays)
    if after != before:
        raise AssertionError("frozen tensor bitwise snapshot changed")


def ddp_gradient_equivalence_smoke_test(tolerance: float = 1e-10) -> dict[str, float]:
    """Two-step tiny-MoE CPU test comparing accumulated and two-rank shard gradients."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    x = np.array([[1.0, -2.0], [0.5, 3.0], [-1.5, 0.25], [2.0, 1.0]])
    y = np.array([0.25, -1.0, 0.5, 1.5])
    routes = np.array([0, 1, 0, 1])
    weights = np.array([[[0.2], [-0.1]], [[0.4], [0.3]]])
    deltas = []
    for step in range(2):
        grad_full = np.zeros_like(weights)
        grad_shards = np.zeros_like(weights)
        batch_x = x + step * 0.1
        pred = np.array([batch_x[i] @ weights[routes[i], :, 0] for i in range(len(batch_x))])
        error = pred - y
        for i, route in enumerate(routes):
            grad_full[route, :, 0] += 2.0 * batch_x[i] * error[i] / len(batch_x)
        for shard in np.array_split(np.arange(len(batch_x)), 2):
            for i in shard:
                route = routes[i]
                shard_error = batch_x[i] @ weights[route, :, 0] - y[i]
                grad_shards[route, :, 0] += 2.0 * batch_x[i] * shard_error / len(batch_x)
        difference = float(np.max(np.abs(grad_full - grad_shards)))
        deltas.append(difference)
        if difference > tolerance:
            raise AssertionError(f"simulated two-rank gradients diverged by {difference}")
        weights -= 0.01 * grad_full
    return {"steps": 2.0, "max_gradient_difference": max(deltas)}


def fake_q6_32_quantize_torch(values: Any, enabled: bool = True, group_size: int = 32) -> Any:
    """Straight-through Extensa Q6_32 weight-only fake quantization.

    Matches `bf16_to_q6_32_kernel` in `src/ops/fp8_pack.cu`:
      - per-row F32 scale: rscale = max(row_max / (31 * 256), 1e-30)
      - per-32-weight FP8 E4M3 group scale (clamped to 448.0)
      - signed 6-bit symmetric integer grid [-31, 31] with round-to-nearest
    """
    if not enabled:
        return values
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    import torch

    original_shape = values.shape
    flat = values.float().reshape(-1, original_shape[-1])
    pad = (-flat.shape[-1]) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    rmax = flat.detach().abs().amax(dim=-1, keepdim=True)
    nonzero_row = rmax > 0.0
    rscale = torch.where(nonzero_row, (rmax / (31.0 * 256.0)).clamp_min(1e-30), torch.ones_like(rmax))
    inv_rscale = torch.where(nonzero_row, 1.0 / rscale, torch.zeros_like(rscale))
    scaled = flat * inv_rscale

    blocks = scaled.reshape(flat.shape[0], -1, group_size)
    gamax = blocks.detach().abs().amax(dim=-1, keepdim=True)
    gs_raw = (gamax / 31.0).clamp(0.0, 448.0)
    if hasattr(torch, "float8_e4m3fn"):
        gs_exact = gs_raw.to(torch.float8_e4m3fn).float()
    else:
        gs_exact = gs_raw
    safe_gs = torch.where(gs_exact > 0.0, gs_exact, torch.ones_like(gs_exact))
    qi = torch.where(gs_exact > 0.0, torch.round(blocks / safe_gs).clamp(-31.0, 31.0), torch.zeros_like(blocks))
    deq = (qi * gs_exact).reshape(flat.shape) * rscale
    if pad:
        deq = deq[:, :-pad]
    deq = deq.reshape(original_shape).to(dtype=values.dtype)
    return values + (deq - values).detach()


def fake_nvfp4_quantize_torch(values: Any, enabled: bool = True, group_size: int = 16) -> Any:
    """Straight-through groupwise NVFP4 E2M1 fake quantization."""
    if not enabled:
        return values
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    import torch

    original_shape = values.shape
    flat = values.reshape(-1, original_shape[-1])
    pad = (-flat.shape[-1]) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    blocks = flat.reshape(flat.shape[0], -1, group_size)
    scale = blocks.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 6.0
    magnitude = (blocks / scale).abs().clamp(0.0, 6.0)
    levels = values.new_tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
    nearest = (magnitude.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    quantized = levels[nearest] * scale * blocks.sign()
    result = quantized.reshape(flat.shape)
    if pad:
        result = result[:, :-pad]
    result = result.reshape(original_shape)
    return values + (result - values).detach()
