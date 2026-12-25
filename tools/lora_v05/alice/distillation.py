"""Numerically exact, CPU-testable losses and checks for the v05 training arms."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Sequence

import numpy as np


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
    chunk_tokens: int = 128,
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
    chunk_tokens: int = 128,
    backward: bool = False,
) -> float:
    """Project hidden states in bounded chunks and optionally backprop each immediately."""
    import torch
    import torch.nn.functional as F

    if tau <= 0 or chunk_tokens <= 0:
        raise ValueError("tau and chunk_tokens must be positive")
    if teacher_hidden.shape != student_hidden.shape or teacher_hidden.ndim != 2:
        raise ValueError("teacher/student hidden states must be aligned [tokens, hidden] matrices")
    token_count = teacher_hidden.shape[0]
    if token_count == 0:
        raise ValueError("at least one token is required")
    total = 0.0
    chunks = list(range(0, token_count, chunk_tokens))
    for chunk_index, start in enumerate(chunks):
        end = min(token_count, start + chunk_tokens)
        with torch.no_grad():
            teacher_logits = F.linear(teacher_hidden[start:end].float(), lm_head.weight.float())
            teacher_logp = F.log_softmax(teacher_logits, dim=-1)
            teacher_prob = teacher_logp.exp()
        student_logits = F.linear(student_hidden[start:end].float(), lm_head.weight.float())
        student_logp = F.log_softmax(student_logits, dim=-1)
        terms = torch.minimum(teacher_prob * (teacher_logp - student_logp), teacher_logits.new_tensor(tau))
        loss = terms.sum() / token_count
        total += float(loss.detach().item())
        if backward:
            loss.backward(retain_graph=chunk_index < len(chunks) - 1)
    return total


def chunked_qat_distill_torch(
    student_hidden: Any,
    teacher_hidden: Any,
    lm_head: Any,
    labels: Any,
    coef: float = 0.5,
    temperature: float = 1.0,
    chunk_tokens: int = 128,
    backward: bool = False,
) -> dict[str, float]:
    """Chunked deployment-aligned CE + forward-KL with no temperature-squared factor."""
    import torch
    import torch.nn.functional as F

    if not 0.0 <= coef <= 1.0 or temperature <= 0 or chunk_tokens <= 0:
        raise ValueError("invalid QAT distillation coefficient, temperature, or chunk size")
    if student_hidden.shape != teacher_hidden.shape or student_hidden.shape[0] != labels.numel():
        raise ValueError("student, teacher, and label token dimensions must align")
    count = int(labels.numel())
    ce_total = 0.0
    kl_total = 0.0
    starts = list(range(0, count, chunk_tokens))
    for chunk_index, start in enumerate(starts):
        end = min(count, start + chunk_tokens)
        with torch.no_grad():
            teacher_logits = F.linear(teacher_hidden[start:end].float(), lm_head.weight.float()) / temperature
            teacher_logp = F.log_softmax(teacher_logits, dim=-1)
            teacher_prob = teacher_logp.exp()
        student_logits = F.linear(student_hidden[start:end].float(), lm_head.weight.float()) / temperature
        student_logp = F.log_softmax(student_logits, dim=-1)
        ce_sum = F.cross_entropy(student_logits, labels[start:end], reduction="sum")
        kl_sum = (teacher_prob * (teacher_logp - student_logp)).sum()
        chunk_loss = ((1.0 - coef) * ce_sum + coef * kl_sum) / count
        ce_total += float((ce_sum.detach() / count).item())
        kl_total += float((kl_sum.detach() / count).item())
        if backward:
            chunk_loss.backward(retain_graph=chunk_index < len(starts) - 1)
    return {
        "loss": (1.0 - coef) * ce_total + coef * kl_total,
        "ce": ce_total,
        "forward_kl": kl_total,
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
