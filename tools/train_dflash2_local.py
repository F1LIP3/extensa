#!/usr/bin/env python3
"""Standalone Single-5090 B=8 DFlash2 NVFP4-QAT Trainer (Path B).

Loads contiguous sequential binary shards dumped by `extensa dump-hidden`
(W4A16 + deterministic NVFP4+Q6_32+LoRA taps & post-mixer final_hidden),
warm-starts from an existing drop-in B=8 DFlash2 checkpoint (`incoai` / `RadixArk`),
trains with Dual-Target WTV (T=0.7 exact full-vocab) + SoloSpec EAL + TVP annealing
+ soft selector KL (with 25% scheduled predecessor sampling) + consecutive-block anchor chains
+ split AdamW param groups + decoupled proximal anchor decay + BF16 autocast SDPA/linears
+ NVFP4 4/6 QAT STE + pre-QAT & QAT EMA + periodic/SIGTERM crash-save,
and exports drop-in 81-tensor BF16 `model.safetensors` + `config.json` checkpoints
(including an automatic pre-QAT EMA BF16 snapshot `ckpt-pre-qat` for live ABBA gating
and Stage B warm-start).

Loss (whole-anchor chunked, anchors_per_chunk = loss_chunk // 7 = 73 for B=8):
  L = sum_{j=0..6} w_j * [
      0.35 * (0.7^2) * KL(p_{T=0.7} || q_{T=0.7})
    + 0.15 * KL(p_{T=1.0} || q_{T=1.0})
    + 0.15 * CE(q_{T=1.0}, argmax p)
    + sel_weight * soft_selector_KL(S_j, p_{T=0.7}|top16)
  ] + lambda_eal(step) * L_EAL_WTV(p_{0.7}, q_{0.7}, q_{1.0})
  + decoupled proximal anchor decay on transformer matrices only (in torch.no_grad()).

Usage:
  python3 tools/train_dflash2_local.py \\
      --shards-dir /srv/datasets/dflash2-v05-cache \\
      --lm-head /srv/datasets/dflash2-v05-cache/lm_head.bf16 \\
      --base-model /path/to/Qwen4-35B-A3B-NVFP4 \\
      --init-drafter /path/to/qwen4-35b-a3b-dflash2-incoai \\
      --out-dir /srv/checkpoints/dflash2-v05-local

  # Self-test (runs full PyTorch STE/loss/81-tensor test if torch is installed,
  # or pure-NumPy shard + NVFP4 4/6 + WTV/EAL + param-group + provenance test otherwise):
  python3 tools/train_dflash2_local.py --self-test
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import shutil
import signal
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# ---------------------------------------------------------------------------
# EXTHID01 shard constants (must match include/extensa/models/qwen4_moe/hidden_dump.hpp)
# ---------------------------------------------------------------------------
SHARD_MAGIC = b"EXTHID01"
SHARD_VERSION = 1
SHARD_HEADER_FMT = "<8s4I8I3Q"
SHARD_HEADER_SIZE = struct.calcsize(SHARD_HEADER_FMT)
SEQ_HEADER_FMT = "<Q6I"
SEQ_HEADER_SIZE = struct.calcsize(SEQ_HEADER_FMT)
assert SHARD_HEADER_SIZE == 80 and SEQ_HEADER_SIZE == 32

FLAG_TAP_FP8 = 1 << 0
FLAG_PARITY_DECODE = 1 << 1
FLAG_FP4_TC = 1 << 2
FLAG_FP8_TC = 1 << 3
FLAG_DETERMINISTIC_PREFILL = 1 << 4

F64_ROPE_FROM = 262144  # dflash2_ops.cu: FP32 angles below 262144, FP64 from it on
FP8_E4M3_MAX = 448.0
NVFP4_ROW_DIV = 6.0 * 240.0  # src/ops/fp8_pack.cu:208 (rmax / 1440.0)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = sign * (2.0 ** -6) * (mant / 8.0)
        elif exp == 15 and mant == 7:
            val = float("nan")
        else:
            val = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        lut[b] = np.float32(val)
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
# Sorted positive finite E4M3 grid (127 values: 0.0 .. 448.0) for exact NVFP4 group-scale rounding
FP8_E4M3_POS_GRID = np.unique(
    np.array([float(FP8_E4M3_LUT[b]) for b in range(127)], dtype=np.float32)
)  # 0x00..0x7E (0x7F is NaN)


def bf16_u16_to_f32_np(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16_np(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def expected_dflash2_tensor_names(num_layers: int = 5) -> list[str]:
    """Exact 81 tensor keys expected by Extensa's DFlash2Drafter::load (dflash2.cpp)."""
    names = [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ]
    for l in range(num_layers):
        p = f"layers.{l}."
        names.extend(
            [
                p + "input_layernorm.weight",
                p + "attention_conv.base_kernel",
                p + "attention_conv.kernel_projection.weight",
                p + "self_attn.q_proj.weight",
                p + "self_attn.k_proj.weight",
                p + "self_attn.v_proj.weight",
                p + "self_attn.o_proj.weight",
                p + "self_attn.q_norm.weight",
                p + "self_attn.k_norm.weight",
                p + "post_attention_layernorm.weight",
                p + "mlp_conv.base_kernel",
                p + "mlp_conv.kernel_projection.weight",
                p + "mlp.gate_proj.weight",
                p + "mlp.up_proj.weight",
                p + "mlp.down_proj.weight",
            ]
        )
    return names


def classify_param_group(name: str) -> str:
    """Split DFlash2 parameters into 3 optimizer groups to prevent codebook/norm decay tug-of-war.

    - "codebooks": selector predecessor/successor codebooks (127.1M params) -> weight_decay=0.0, scaled LR, no anchor pull.
    - "no_decay":  RMSNorm weights & conv base_kernels -> weight_decay=0.0, full LR, no anchor pull.
    - "decay":     47 transformer linear weight matrices -> weight_decay>0, full LR, decoupled proximal anchor decay.
    """
    if "predecessor_codebook" in name or "successor_codebook" in name:
        return "codebooks"
    if "norm" in name or "base_kernel" in name:
        return "no_decay"
    return "decay"


def anchors_per_chunk_for(loss_chunk: int, block_size: int = 8) -> int:
    """Whole-anchor chunk count so all (block_size - 1) slots of an anchor stay together.

    Fixes the 512 % 7 = 1 split-anchor bug: for B=8 and loss_chunk=512, returns 73 (<= 511 rows).
    """
    slots = max(1, int(block_size) - 1)
    return max(1, int(loss_chunk) // slots)


def anneal_eal_weight(step: int, total_steps: int, target_weight: float, warmup_frac: float = 0.20) -> float:
    """TVP linear annealing for lambda_eal: ramps 0.0 -> target_weight over first warmup_frac of steps."""
    if target_weight <= 0.0:
        return 0.0
    if warmup_frac <= 0.0:
        return float(target_weight)
    warmup_steps = max(1, int(round(max(1, total_steps) * warmup_frac)))
    return float(target_weight) * min(1.0, max(0.0, float(step)) / float(warmup_steps))


def sample_anchors(
    valid_anchors: np.ndarray,
    max_anchors: int,
    rng: np.random.Generator,
    block_size: int = 8,
    chain_frac: float = 0.5,
) -> np.ndarray:
    """Sample up to max_anchors valid anchors: chain_frac consecutive 2-4 step chains + uniform remainder.

    Consecutive chains [a, a+k1, a+k1+k2, ...] with stride k in [2, block_size - 1] simulate multi-round
    speculative advances without altering runtime MASK slot inputs (zero train-inference mismatch).
    """
    va = np.asarray(valid_anchors, dtype=np.int64)
    if va.size <= max_anchors:
        return np.sort(va)
    if chain_frac <= 0.0:
        return np.sort(rng.choice(va, size=max_anchors, replace=False))

    valid_set = set(int(x) for x in va.tolist())
    n_chain_target = min(max_anchors, max(0, int(round(max_anchors * min(1.0, chain_frac)))))
    selected: set[int] = set()
    max_step = max(2, int(block_size) - 1)
    attempts = 0
    max_attempts = max(64, n_chain_target * 6)
    while len(selected) < n_chain_target and attempts < max_attempts:
        attempts += 1
        cur = int(va[int(rng.integers(0, va.size))])
        if cur in selected:
            continue
        chain_len = int(rng.integers(2, 5))  # 2..4 step consecutive chain
        selected.add(cur)
        for _ in range(chain_len - 1):
            if len(selected) >= n_chain_target:
                break
            nxt = cur + int(rng.integers(2, max_step + 1))
            if nxt in valid_set and nxt not in selected:
                selected.add(nxt)
                cur = nxt
            else:
                break

    rem = max_anchors - len(selected)
    if rem > 0:
        pool = np.array([x for x in va.tolist() if x not in selected], dtype=np.int64)
        if pool.size > 0:
            take = min(rem, int(pool.size))
            extra = rng.choice(pool, size=take, replace=False)
            selected.update(int(x) for x in extra.tolist())
    return np.sort(np.fromiter(selected, dtype=np.int64, count=len(selected)))


def inspect_shards_provenance(
    shards_dir: Path,
    expected_lora_sha256: str | None = None,
    require_parity_pass: bool = False,
    parity_report_path: Path | None = None,
) -> dict[str, Any]:
    """Read and validate LoRA / Step-0 parity provenance from shard manifest.json and optional parity report."""
    manifest_path = shards_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    lora_path = manifest.get("lora_path") or manifest.get("lora")
    lora_sha256 = manifest.get("lora_sha256")
    if expected_lora_sha256 is not None and lora_sha256 is None and manifest.get("lora_dir"):
        adapter = Path(manifest["lora_dir"]) / "adapter_model.safetensors"
        if adapter.is_file():
            digest = hashlib.sha256()
            with adapter.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            lora_sha256 = digest.hexdigest()
    if expected_lora_sha256 is not None:
        if lora_sha256 is None:
            raise ValueError(
                f"{shards_dir}: --expect-lora-sha256={expected_lora_sha256} requested, "
                "but manifest.json has no lora_sha256 provenance field"
            )
        if str(lora_sha256).lower() != str(expected_lora_sha256).lower():
            raise ValueError(
                f"{shards_dir}: shard manifest lora_sha256={lora_sha256!r} != expected {expected_lora_sha256!r} "
                "(refusing to mix Stage A base and Stage B LoRA shards!)"
            )

    parity_report: dict[str, Any] | None = None
    parity_passed: bool | None = None
    if isinstance(manifest.get("parity_report"), dict):
        parity_report = manifest["parity_report"]
        if "pass" in parity_report:
            parity_passed = bool(parity_report["pass"])
    if "parity_passed" in manifest and parity_passed is None:
        parity_passed = bool(manifest["parity_passed"])

    if parity_report_path is not None:
        if not parity_report_path.is_file():
            raise FileNotFoundError(f"parity report not found: {parity_report_path}")
        ext_rep = json.loads(parity_report_path.read_text(encoding="utf-8"))
        if not isinstance(ext_rep, dict) or "pass" not in ext_rep:
            raise ValueError(f"{parity_report_path}: invalid parity report JSON (missing 'pass' field)")
        if not bool(ext_rep["pass"]):
            raise ValueError(f"{parity_report_path}: Step-0 parity report FAILED (pass=False); refusing to train")
        parity_report = ext_rep
        parity_passed = True

    if require_parity_pass and parity_passed is not True:
        raise ValueError(
            f"{shards_dir}: --require-parity-receipt set, but no passing Step-0 parity receipt was found "
            "(embed in manifest.json or pass --parity-report FILE)"
        )

    return {
        "shards_manifest_path": str(manifest_path) if manifest_path.is_file() else None,
        "shards_mode": manifest.get("mode"),
        "lora_path": lora_path,
        "lora_sha256": lora_sha256,
        "parity_passed": parity_passed,
        "parity_report_path": str(parity_report_path) if parity_report_path is not None else None,
        "parity_kld_mean": (
            parity_report.get("logits", {}).get("mean_kld") if isinstance(parity_report, dict) else None
        ),
        "parity_gate_mode": parity_report.get("kld_gate_mode") if isinstance(parity_report, dict) else None,
    }


def new_accum_stats() -> dict[str, float]:
    return {
        "rows": 0.0,
        "anchors": 0.0,
        "loss": 0.0,
        "kl_07": 0.0,
        "kl_10": 0.0,
        "ce": 0.0,
        "sel_kl": 0.0,
        "eal_wtv": 0.0,
        "eal_stoch": 0.0,
        "eal_greedy": 0.0,
        "w": 0.0,
        "n_seqs": 0.0,
    }


def merge_accum_stats(acc: dict[str, float], st: dict[str, float]) -> None:
    for k in ("rows", "anchors", "loss", "kl_07", "kl_10", "ce", "sel_kl", "eal_wtv", "eal_stoch", "eal_greedy", "w"):
        acc[k] += float(st.get(k, 0.0))
    if st.get("rows", 0.0) > 0.0:
        acc["n_seqs"] += 1.0


# ---------------------------------------------------------------------------
# Pure-NumPy reference NVFP4 4/6 quantizer matching src/ops/fp8_pack.cu:153-259
# ---------------------------------------------------------------------------
def _round_pos_to_fp8_e4m3_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(np.asarray(x, dtype=np.float32), 0.0, FP8_E4M3_MAX)
    idx = np.searchsorted(FP8_E4M3_POS_GRID, x_c)
    idx_hi = np.minimum(idx, len(FP8_E4M3_POS_GRID) - 1)
    idx_lo = np.maximum(idx - 1, 0)
    d_hi = np.abs(FP8_E4M3_POS_GRID[idx_hi] - x_c)
    d_lo = np.abs(x_c - FP8_E4M3_POS_GRID[idx_lo])
    # Ties round to nearest even index (IEEE round-to-nearest-even)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    return np.where(choose_hi, FP8_E4M3_POS_GRID[idx_hi], FP8_E4M3_POS_GRID[idx_lo]).astype(np.float32)


def _quantize_e2m1_np(x: np.ndarray) -> np.ndarray:
    """Exact match to f32_to_e2m1_nibble in src/ops/fp8_pack.cu:154-169."""
    ax = np.abs(x)
    mag = np.where(
        ax < 0.25,
        0.0,
        np.where(
            ax < 0.75,
            0.5,
            np.where(
                ax < 1.25,
                1.0,
                np.where(
                    ax < 1.75,
                    1.5,
                    np.where(ax < 2.50, 2.0, np.where(ax < 3.50, 3.0, np.where(ax < 5.00, 4.0, 6.0))),
                ),
            ),
        ),
    ).astype(np.float32)
    return np.where(x < 0.0, -mag, mag).astype(np.float32)


def quantize_nvfp4_46_np(w_f32: np.ndarray) -> np.ndarray:
    """Exact NumPy dequantized output of Extensa's quantize_bf16_to_nvfp4_46(w)."""
    rows, cols = w_f32.shape
    assert cols % 16 == 0, f"NVFP4 requires cols % 16 == 0, got {cols}"
    w_bf16 = bf16_u16_to_f32_np(f32_to_bf16_u16_np(w_f32))
    rmax = np.max(np.abs(w_bf16), axis=-1, keepdims=True)
    rscale = np.where(rmax > 0.0, np.maximum(rmax / np.float32(NVFP4_ROW_DIV), np.float32(1e-30)), np.float32(1.0))
    inv_rscale = np.where(rmax > 0.0, np.float32(1.0) / rscale, np.float32(0.0))
    v = (w_bf16 * inv_rscale).reshape(rows, cols // 16, 16)
    gamax = np.max(np.abs(v), axis=-1, keepdims=True)

    s6 = _round_pos_to_fp8_e4m3_np(gamax / np.float32(6.0))
    s4 = _round_pos_to_fp8_e4m3_np(gamax / np.float32(4.0))
    inv6 = np.where(s6 > 0.0, np.float32(1.0) / np.where(s6 > 0.0, s6, np.float32(1.0)), np.float32(0.0))
    inv4 = np.where(s4 > 0.0, np.float32(1.0) / np.where(s4 > 0.0, s4, np.float32(1.0)), np.float32(0.0))

    q6 = _quantize_e2m1_np(v * inv6) * s6
    q4 = _quantize_e2m1_np(v * inv4) * s4
    mse6 = np.sum((q6 - v) ** 2, axis=-1, keepdims=True)
    mse4 = np.sum((q4 - v) ** 2, axis=-1, keepdims=True)
    use4 = (s4 > 0.0) & (mse4 < mse6)
    out = np.where(gamax == 0.0, np.float32(0.0), np.where(use4, q4, q6))
    return (out.reshape(rows, cols) * rscale).astype(np.float32)


# ---------------------------------------------------------------------------
# Sequential shard streaming reader (EXTHID01)
# ---------------------------------------------------------------------------
@dataclass
class ShardSequence:
    seq_id: int
    seq_len: int
    tap_span_start: int
    tap_span_len: int
    num_scored: int
    token_ids: np.ndarray        # [seq_len] int32
    scored_mask: np.ndarray      # [seq_len] uint8
    taps_f32: np.ndarray         # [tap_span_len, num_taps * hidden_size] float32
    final_hidden_f32: np.ndarray # [num_scored, hidden_size] float32
    tap_layers: list[int]


def list_shard_files(shards_dir: Path) -> list[Path]:
    manifest = shards_dir / "manifest.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        return [shards_dir / s["file"] for s in m["shards"]]
    if shards_dir.is_file():
        return [shards_dir]
    files = sorted(shards_dir.glob("shard_*.bin"))
    if not files:
        raise FileNotFoundError(f"no shard_*.bin files found in {shards_dir}")
    return files


def validate_training_shard_header(
    shard_path: Path, flags: int, tap_layers: list[int], expected_layers: list[int] | None
) -> None:
    """Training shards must be deterministic GPU-prefill dumps whose taps match the drafter exactly."""
    if flags & FLAG_FP4_TC:
        raise ValueError(f"{shard_path}: refusing W4A4 FP4-TC shard (FLAG_FP4_TC=1)")
    if flags & FLAG_PARITY_DECODE:
        raise ValueError(f"{shard_path}: refusing --parity-decode reference shard for training")
    if not flags & FLAG_DETERMINISTIC_PREFILL:
        raise ValueError(f"{shard_path}: refusing nondeterministic prefill shard (FLAG_DETERMINISTIC_PREFILL=0)")
    if expected_layers is not None and list(tap_layers) != list(expected_layers):
        raise ValueError(
            f"{shard_path}: tap layers {list(tap_layers)} do not match drafter target_layer_ids {list(expected_layers)}"
        )


def iter_shard_sequences(shard_path: Path, expected_layers: list[int] | None = None) -> Iterator[ShardSequence]:
    with shard_path.open("rb") as fh:
        raw_hdr = fh.read(SHARD_HEADER_SIZE)
        if len(raw_hdr) != SHARD_HEADER_SIZE:
            raise ValueError(f"{shard_path}: truncated header")
        u = struct.unpack(SHARD_HEADER_FMT, raw_hdr)
        if u[0] != SHARD_MAGIC or u[1] != SHARD_VERSION:
            raise ValueError(f"{shard_path}: invalid magic/version {u[0]!r}/{u[1]}")
        flags, hidden_size, num_taps = u[2], u[3], u[4]
        tap_layers = list(u[5 : 5 + num_taps])
        validate_training_shard_header(shard_path, flags, tap_layers, expected_layers)
        num_sequences = u[13]
        tap_fp8 = bool(flags & FLAG_TAP_FP8)

        for _ in range(num_sequences):
            raw_sh = fh.read(SEQ_HEADER_SIZE)
            if len(raw_sh) != SEQ_HEADER_SIZE:
                raise ValueError(f"{shard_path}: truncated sequence header")
            seq_id, seq_len, tap_start, tap_len, num_scored, _, _ = struct.unpack(SEQ_HEADER_FMT, raw_sh)
            toks = np.frombuffer(fh.read(seq_len * 4), dtype="<i4").copy()
            mask = np.frombuffer(fh.read(seq_len), dtype=np.uint8).copy()
            if tap_fp8:
                q_fp8 = np.frombuffer(fh.read(tap_len * num_taps * hidden_size), dtype=np.uint8)
                sc = np.frombuffer(fh.read(tap_len * num_taps * 4), dtype="<f4")
                taps = (
                    FP8_E4M3_LUT[q_fp8].reshape(tap_len, num_taps, hidden_size) * sc.reshape(tap_len, num_taps, 1)
                ).reshape(tap_len, num_taps * hidden_size)
            else:
                raw_bf16 = np.frombuffer(fh.read(tap_len * num_taps * hidden_size * 2), dtype="<u2")
                taps = bf16_u16_to_f32_np(raw_bf16).reshape(tap_len, num_taps * hidden_size)
            raw_hid = np.frombuffer(fh.read(num_scored * hidden_size * 2), dtype="<u2")
            hid = bf16_u16_to_f32_np(raw_hid).reshape(num_scored, hidden_size)
            yield ShardSequence(
                seq_id=seq_id,
                seq_len=seq_len,
                tap_span_start=tap_start,
                tap_span_len=tap_len,
                num_scored=num_scored,
                token_ids=toks,
                scored_mask=mask,
                taps_f32=taps,
                final_hidden_f32=hid,
                tap_layers=tap_layers,
            )


# ---------------------------------------------------------------------------
# Pure-NumPy multi-temperature distillation loss helper (used for CPU self-test)
# ---------------------------------------------------------------------------
def multi_temp_distill_loss_np(
    logits_p: np.ndarray,
    logits_q: np.ndarray,
    sel_scores: np.ndarray,
    cand_indices: np.ndarray,
    sel_weight: float = 1.0,
) -> dict[str, float]:
    """Exact NumPy reference for:
    0.45 * 0.7^2 * KL(p_{0.7} || q_{0.7}) + 0.30 * KL(p_{1.0} || q_{1.0}) + 0.25 * CE(q, argmax p) + sel_w * soft_sel_KL
    """
    def log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        z = x - m
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    lp = logits_p.astype(np.float64)
    lq = logits_q.astype(np.float64)
    logp_10 = log_softmax(lp)
    p_10 = np.exp(logp_10)
    logq_10 = log_softmax(lq)
    logp_07 = log_softmax(lp / 0.7)
    p_07 = np.exp(logp_07)
    logq_07 = log_softmax(lq / 0.7)

    kl_07 = np.sum(p_07 * (logp_07 - logq_07), axis=-1) * (0.7 * 0.7)
    kl_10 = np.sum(p_10 * (logp_10 - logq_10), axis=-1)
    lab = np.argmax(lp, axis=-1)
    ce = -logq_10[np.arange(lp.shape[0]), lab]

    rows = np.arange(lp.shape[0])[:, None]
    p_cand_raw = p_07[rows, cand_indices]
    cand_mass = np.sum(p_cand_raw, axis=-1, keepdims=True)
    has_mass = (cand_mass[:, 0] > 1e-6).astype(np.float64)
    p_cand = p_cand_raw / np.maximum(cand_mass, 1e-12)
    log_sel = log_softmax(sel_scores.astype(np.float64) / 0.7)
    sel_kl = np.sum(p_cand * (np.log(np.maximum(p_cand, 1e-12)) - log_sel), axis=-1) * has_mass * (0.7 * 0.7)

    total = 0.45 * kl_07 + 0.30 * kl_10 + 0.25 * ce + sel_weight * sel_kl
    return {
        "total": float(np.mean(total)),
        "kl_07": float(np.mean(kl_07)),
        "kl_10": float(np.mean(kl_10)),
        "ce": float(np.mean(ce)),
        "sel_kl": float(np.mean(sel_kl)),
    }


def dual_target_wtv_eal_loss_np(
    logits_p: np.ndarray,
    logits_q: np.ndarray,
    valid_mask: np.ndarray,
    gamma: float = 7.0,
    eal_weight: float = 1.5,
    loss_chunk: int = 512,
) -> dict[str, float]:
    """Exact NumPy reference for whole-anchor-chunked Dual-Target WTV (T=0.7) + SoloSpec EAL + KL/CE.

    Inputs:
      logits_p:   [A, S, V] target logits (S = block_size - 1 = 7)
      logits_q:   [A, S, V] drafter logits
      valid_mask: [A, S] bool valid slots (enforced contiguous prefix via cumprod)
    """
    def log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        z = x - m
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    A, S, _ = logits_p.shape
    cum_valid = np.cumprod(valid_mask.astype(np.int32), axis=1).astype(np.float64)
    valid_len = np.sum(cum_valid, axis=1)
    total_valid_anchors = max(1, int(np.sum(valid_len > 0.0)))
    slot_decay = np.exp(-np.arange(S, dtype=np.float64) / float(gamma))[None, :]
    weight = slot_decay * cum_valid
    total_w = max(1.0, float(np.sum(weight)))

    ap_chunk = anchors_per_chunk_for(loss_chunk, S + 1)
    kl_07_sum = kl_10_sum = ce_sum = eal_wtv_sum = eal_s_sum = eal_g_sum = 0.0
    for a0 in range(0, A, ap_chunk):
        a1 = min(A, a0 + ap_chunk)
        cv = cum_valid[a0:a1]
        vl = valid_len[a0:a1]
        has_v = (vl > 0.0).astype(np.float64)
        lp = logits_p[a0:a1].astype(np.float64)
        lq = logits_q[a0:a1].astype(np.float64)
        logp_10 = log_softmax(lp)
        p_10 = np.exp(logp_10)
        logp_07 = log_softmax(lp / 0.7)
        p_07 = np.exp(logp_07)
        logq_10 = log_softmax(lq)
        logq_07 = log_softmax(lq / 0.7)
        q_07 = np.exp(logq_07)

        kl_07 = np.sum(p_07 * (logp_07 - logq_07), axis=-1) * (0.7 * 0.7)
        kl_10 = np.sum(p_10 * (logp_10 - logq_10), axis=-1)
        lab = np.argmax(lp, axis=-1)
        a_idx = np.arange(a1 - a0)[:, None]
        s_idx = np.arange(S)[None, :]
        ce = -logq_10[a_idx, s_idx, lab]

        alpha_s = np.clip(np.sum(np.minimum(p_07, q_07), axis=-1), 0.0, 1.0)
        alpha_g = np.clip(np.exp(logq_10[a_idx, s_idx, lab]), 0.0, 1.0)

        a_s_safe = np.where(cv > 0.0, alpha_s, 1.0)
        a_g_safe = np.where(cv > 0.0, alpha_g, 1.0)
        surv_s = np.cumprod(a_s_safe, axis=1) * cv
        surv_g = np.cumprod(a_g_safe, axis=1) * cv
        eal_s = np.sum(surv_s, axis=1) / np.maximum(vl, 1.0)
        eal_g = np.sum(surv_g, axis=1) / np.maximum(vl, 1.0)
        eal_dual = 0.65 * eal_s + 0.35 * eal_g
        eal_wtv = (1.0 - eal_dual) * has_v

        wt = weight[a0:a1]
        kl_07_sum += float(np.sum(wt * kl_07))
        kl_10_sum += float(np.sum(wt * kl_10))
        ce_sum += float(np.sum(wt * ce))
        eal_wtv_sum += float(np.sum(eal_wtv))
        eal_s_sum += float(np.sum(eal_s * has_v))
        eal_g_sum += float(np.sum(eal_g * has_v))

    token_term = (0.35 * kl_07_sum + 0.15 * kl_10_sum + 0.15 * ce_sum) / total_w
    eal_term = eal_wtv_sum / float(total_valid_anchors)
    return {
        "total": float(token_term + eal_weight * eal_term),
        "kl_07": float(kl_07_sum / total_w),
        "kl_10": float(kl_10_sum / total_w),
        "ce": float(ce_sum / total_w),
        "eal_wtv": float(eal_term),
        "eal_stoch": float(eal_s_sum / float(total_valid_anchors)),
        "eal_greedy": float(eal_g_sum / float(total_valid_anchors)),
        "anchors_per_chunk": float(ap_chunk),
    }


# ---------------------------------------------------------------------------
# PyTorch DFlash2 Model + Exact NVFP4 4/6 QAT STE + EMA + Single-5090 Trainer
# ---------------------------------------------------------------------------
def _import_torch():
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    return torch, nn, F


def build_torch_components():
    torch, nn, F = _import_torch()

    _POS_GRID_CACHE: dict[torch.device, torch.Tensor] = {}

    def _pos_grid_on(device: torch.device) -> torch.Tensor:
        g = _POS_GRID_CACHE.get(device)
        if g is None:
            g = torch.from_numpy(FP8_E4M3_POS_GRID).to(device=device, dtype=torch.float32)
            _POS_GRID_CACHE[device] = g
        return g

    def round_pos_to_fp8_e4m3_torch(x: torch.Tensor) -> torch.Tensor:
        x_c = x.float().clamp(0.0, FP8_E4M3_MAX)
        # Prefer native torch.float8_e4m3fn when supported (exact IEEE/CUDA E4M3 round-to-nearest-even!)
        if hasattr(torch, "float8_e4m3fn"):
            try:
                return x_c.to(torch.float8_e4m3fn).float()
            except Exception:
                pass
        grid = _pos_grid_on(x_c.device)
        idx = torch.searchsorted(grid, x_c)
        idx_hi = idx.clamp(max=grid.numel() - 1)
        idx_lo = (idx - 1).clamp(min=0)
        d_hi = (grid[idx_hi] - x_c).abs()
        d_lo = (x_c - grid[idx_lo]).abs()
        choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
        return torch.where(choose_hi, grid[idx_hi], grid[idx_lo])

    def quantize_e2m1_torch(x: torch.Tensor) -> torch.Tensor:
        ax = x.abs()
        mag = torch.zeros_like(ax)
        mag = torch.where(ax >= 0.25, torch.full_like(ax, 0.5), mag)
        mag = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), mag)
        mag = torch.where(ax >= 1.25, torch.full_like(ax, 1.5), mag)
        mag = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), mag)
        mag = torch.where(ax >= 2.50, torch.full_like(ax, 3.0), mag)
        mag = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), mag)
        mag = torch.where(ax >= 5.00, torch.full_like(ax, 6.0), mag)
        return torch.where(x < 0.0, -mag, mag)

    def nvfp4_46_fake_quant_ste(w: torch.Tensor) -> torch.Tensor:
        """Exact STE matching src/ops/fp8_pack.cu:bf16_to_nvfp4_46_kernel."""
        rows, cols = w.shape
        if (cols & 15) != 0:
            return w.float()
        with torch.no_grad():
            w_bf16 = w.to(torch.bfloat16).float()
            rmax = w_bf16.abs().amax(dim=-1, keepdim=True)
            rscale = torch.where(rmax > 0.0, (rmax / NVFP4_ROW_DIV).clamp(min=1e-30), torch.ones_like(rmax))
            inv_rscale = torch.where(rmax > 0.0, 1.0 / rscale, torch.zeros_like(rmax))
            v = (w_bf16 * inv_rscale).view(rows, cols // 16, 16)
            gamax = v.abs().amax(dim=-1, keepdim=True)

            s6 = round_pos_to_fp8_e4m3_torch(gamax / 6.0)
            s4 = round_pos_to_fp8_e4m3_torch(gamax / 4.0)
            inv6 = torch.where(s6 > 0.0, 1.0 / s6.clamp(min=1e-30), torch.zeros_like(s6))
            inv4 = torch.where(s4 > 0.0, 1.0 / s4.clamp(min=1e-30), torch.zeros_like(s4))

            q6 = quantize_e2m1_torch(v * inv6) * s6
            q4 = quantize_e2m1_torch(v * inv4) * s4
            mse6 = (q6 - v).square().sum(dim=-1, keepdim=True)
            mse4 = (q4 - v).square().sum(dim=-1, keepdim=True)
            use4 = (s4 > 0.0) & (mse4 < mse6)
            q_out = torch.where(gamax == 0.0, torch.zeros_like(q6), torch.where(use4, q4, q6))
            q_out = q_out.view(rows, cols) * rscale
        wf = w.float()
        return wf + (q_out - wf).detach()

    @dataclass
    class DFlash2Config:
        hidden_size: int = 2048
        intermediate_size: int = 6144
        num_hidden_layers: int = 5
        num_attention_heads: int = 16
        num_key_value_heads: int = 2
        head_dim: int = 128
        vocab_size: int = 248320
        rms_norm_eps: float = 1e-6
        rope_theta: float = 1e7
        sliding_window: int = 2048
        is_causal: bool = True
        block_size: int = 8
        mask_token_id: int = 248077
        conv_kernel_size: int = 2
        conv_group_size: int = 16
        selector_rank: int = 256
        selector_top_k: int = 16
        target_layer_ids: list[int] | None = None

        def __post_init__(self):
            if self.target_layer_ids is None:
                self.target_layer_ids = [19, 23, 27, 31, 35]
            assert self.block_size == 8, f"v1.0.0 trainer is strictly B=8 drop-in (got block_size={self.block_size})"
            assert self.conv_kernel_size == 2 and self.hidden_size % self.conv_group_size == 0

        @classmethod
        def from_dir(cls, path: Path) -> "DFlash2Config":
            c = json.loads((path / "config.json").read_text(encoding="utf-8"))
            d = c["dflash_config"]
            return cls(
                hidden_size=c["hidden_size"],
                intermediate_size=c["intermediate_size"],
                num_hidden_layers=c["num_hidden_layers"],
                num_attention_heads=c["num_attention_heads"],
                num_key_value_heads=c["num_key_value_heads"],
                head_dim=c["head_dim"],
                vocab_size=c["vocab_size"],
                rms_norm_eps=c["rms_norm_eps"],
                rope_theta=c["rope_theta"],
                sliding_window=c["sliding_window"],
                is_causal=c["is_causal"],
                block_size=d["block_size"],
                mask_token_id=d["mask_token_id"],
                conv_kernel_size=d["conv_kernel_size"],
                conv_group_size=d["conv_group_size"],
                selector_rank=d["selector_rank"],
                selector_top_k=d["selector_top_k"],
                target_layer_ids=list(d["target_layer_ids"]),
            )

    def _cuda_autocast_bf16_active(x: torch.Tensor) -> bool:
        if not x.is_cuda:
            return False
        try:
            return bool(torch.is_autocast_enabled("cuda"))
        except TypeError:
            return bool(torch.is_autocast_enabled())

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()

    class QatLinear(nn.Linear):
        def __init__(self, in_features: int, out_features: int):
            super().__init__(in_features, out_features, bias=False)
            self.qat_enabled = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = nvfp4_46_fake_quant_ste(self.weight) if self.qat_enabled else self.weight
            if _cuda_autocast_bf16_active(x):
                return F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))
            return F.linear(x.float(), w.float())

    class DynamicConv(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.group = cfg.conv_group_size
            self.groups = cfg.hidden_size // cfg.conv_group_size
            self.base_kernel = nn.Parameter(torch.zeros(2, 2, cfg.hidden_size))
            self.kernel_projection = QatLinear(cfg.hidden_size, 4 * self.groups)

        def kernels(self, xn: torch.Tensor):
            dyn = self.kernel_projection(xn).float().unflatten(-1, (2, 2, self.groups))
            k = self.base_kernel.float() + dyn.repeat_interleave(self.group, dim=-1)
            return k[..., 0, :, :], k[..., 1, :, :]

        @staticmethod
        def apply_kernel(z: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
            zf = z.float()
            prev = F.pad(zf[..., :-1, :], (0, 0, 1, 0))
            return k[..., 0, :] * zf + k[..., 1, :] * prev

    def rope_cos_sin(pos: torch.Tensor, head_dim: int, theta: float):
        inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64, device=pos.device) / head_dim)
        ang = pos.float()[:, None] * inv.float()[None]
        c, s = ang.cos(), ang.sin()
        far = pos.abs() >= F64_ROPE_FROM
        if bool(far.any()):
            a64 = pos.double()[:, None] * inv[None]
            c = torch.where(far[:, None], a64.cos().float(), c)
            s = torch.where(far[:, None], a64.sin().float(), s)
        return c, s

    def apply_rope(x: torch.Tensor, cs):
        c, s = cs[0][:, None], cs[1][:, None]
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * c - b * s, a * s + b * c), dim=-1)

    class Attention(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            h, hd = cfg.hidden_size, cfg.head_dim
            self.nq, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, hd
            self.q_proj = QatLinear(h, self.nq * hd)
            self.k_proj = QatLinear(h, self.nkv * hd)
            self.v_proj = QatLinear(h, self.nkv * hd)
            self.o_proj = QatLinear(self.nq * hd, h)
            self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)

        def kv(self, x: torch.Tensor, cs):
            k = self.k_norm(self.k_proj(x).view(-1, self.nkv, self.hd))
            return apply_rope(k, cs), self.v_proj(x).float().view(-1, self.nkv, self.hd)

        def forward(self, h: torch.Tensor, cs, ctx_k: torch.Tensor, ctx_v: torch.Tensor, mask: torch.Tensor):
            q = apply_rope(self.q_norm(self.q_proj(h).view(-1, self.nq, self.hd)), cs)
            k, v = self.kv(h, cs)
            k, v = torch.cat((ctx_k, k), dim=0), torch.cat((ctx_v, v), dim=0)
            rep = self.nq // self.nkv
            q_t = q.transpose(0, 1)[None]
            k_e = k.transpose(0, 1).repeat_interleave(rep, dim=0)[None]
            v_e = v.transpose(0, 1).repeat_interleave(rep, dim=0)[None]
            if _cuda_autocast_bf16_active(q_t):
                q_t = q_t.to(torch.bfloat16)
                k_e = k_e.to(torch.bfloat16)
                v_e = v_e.to(torch.bfloat16)
            o = F.scaled_dot_product_attention(q_t, k_e, v_e, attn_mask=mask[None, None])
            return self.o_proj(o[0].transpose(0, 1).flatten(1))

    class MLP(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.gate_proj = QatLinear(cfg.hidden_size, cfg.intermediate_size)
            self.up_proj = QatLinear(cfg.hidden_size, cfg.intermediate_size)
            self.down_proj = QatLinear(cfg.intermediate_size, cfg.hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class DecoderLayer(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.attention_conv = DynamicConv(cfg)
            self.self_attn = Attention(cfg)
            self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.mlp_conv = DynamicConv(cfg)
            self.mlp = MLP(cfg)

        def forward(self, x: torch.Tensor, cs, ctx_k: torch.Tensor, ctx_v: torch.Tensor, mask: torch.Tensor):
            xn = self.input_layernorm(x)
            pre, post = self.attention_conv.kernels(xn)
            h = DynamicConv.apply_kernel(xn, pre)
            h = self.self_attn(h.flatten(0, 1), cs, ctx_k, ctx_v, mask).view_as(x)
            x = x + DynamicConv.apply_kernel(h, post)
            xn = self.post_attention_layernorm(x)
            pre, post = self.mlp_conv.kernels(xn)
            return x + DynamicConv.apply_kernel(self.mlp(DynamicConv.apply_kernel(xn, pre)), post)

    class CandidateSelector(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.hidden_projection = QatLinear(cfg.hidden_size, cfg.selector_rank)
            self.predecessor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))
            self.successor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))

        def score(self, cand_ids: torch.Tensor, unary: torch.Tensor, hidden: torch.Tensor, prev_ids: torch.Tensor):
            ctx = F.embedding(prev_ids, self.predecessor_codebook).float() * self.hidden_projection(hidden).float()
            succ = F.embedding(cand_ids, self.successor_codebook).float()
            return unary.float() + torch.einsum("nr,nkr->nk", ctx, succ)

    class DFlash2DraftModel(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.cfg = cfg
            self.fc = QatLinear(cfg.hidden_size * len(cfg.target_layer_ids), cfg.hidden_size)
            self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
            self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.candidate_selector = CandidateSelector(cfg)

        def set_nvfp4_qat(self, enabled: bool, skip_sensitive: bool = False) -> int:
            n = 0
            for name, mod in self.named_modules():
                if isinstance(mod, QatLinear):
                    if skip_sensitive and ("candidate_selector" in name or "kernel_projection" in name):
                        mod.qat_enabled = False
                    else:
                        mod.qat_enabled = enabled
                        if enabled:
                            n += 1
            return n

        def encode_context(self, taps: torch.Tensor, start: int = 0):
            ctx = self.hidden_norm(self.fc(taps))
            cs = rope_cos_sin(
                torch.arange(start, start + taps.shape[0], device=taps.device),
                self.cfg.head_dim,
                self.cfg.rope_theta,
            )
            return [layer.self_attn.kv(ctx, cs) for layer in self.layers]

        def draft_hidden(
            self,
            context,
            anchor_ids: torch.Tensor,
            anchor_pos: torch.Tensor,
            embed_weight: torch.Tensor,
            start: int = 0,
            chunk: int = 128,
        ) -> torch.Tensor:
            order = torch.argsort(anchor_pos)
            parts = [
                self._chunk(context, anchor_ids[i], anchor_pos[i], embed_weight, start) for i in order.split(chunk)
            ]
            return torch.cat(parts, dim=0)[torch.argsort(order)]

        def _chunk(self, context, ids: torch.Tensor, pos: torch.Tensor, embed_weight: torch.Tensor, start: int):
            cfg, dev, A, B = self.cfg, pos.device, ids.numel(), self.cfg.block_size
            tok = torch.full((A, B), cfg.mask_token_id, dtype=torch.long, device=dev)
            tok[:, 0] = ids
            x = F.embedding(tok.to(embed_weight.device), embed_weight).to(dev).float()
            rows = (pos[:, None] + torch.arange(B, device=dev)).flatten()
            owner = torch.arange(A, device=dev).repeat_interleave(B)
            lo = max(start, int(pos.min().item()) - cfg.sliding_window + 1)
            hi = max(lo, int(pos.max().item()))
            assert hi - start <= context[0][0].shape[0], "context shorter than last anchor position"
            cp = torch.arange(lo, hi, device=dev)
            vis_ctx = (cp[None] < pos.repeat_interleave(B)[:, None]) & (cp[None] > rows[:, None] - cfg.sliding_window)
            vis_blk = owner[:, None] == owner[None]
            if cfg.is_causal:
                vis_blk = vis_blk & (rows[None] <= rows[:, None])
            mask = torch.cat((vis_ctx, vis_blk), dim=1)
            cs = rope_cos_sin(rows, cfg.head_dim, cfg.rope_theta)
            for layer, (k, v) in zip(self.layers, context):
                x = layer(x, cs, k[lo - start : hi - start], v[lo - start : hi - start], mask)
            return self.norm(x[:, 1:])

    class ModelEMA:
        def __init__(self, model: nn.Module, decay: float = 0.995):
            self.decay = decay
            self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

        @torch.no_grad()
        def update(self, model: nn.Module) -> None:
            d = self.decay
            for k, v in model.state_dict().items():
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

        def export_state_dict_bf16(self) -> dict[str, torch.Tensor]:
            return {k: v.to("cpu", dtype=torch.bfloat16).contiguous() for k, v in self.shadow.items()}

    def build_adamw_param_groups(
        model: nn.Module,
        lr: float,
        weight_decay: float,
        codebook_lr_scale: float = 0.25,
    ) -> list[dict[str, Any]]:
        buckets: dict[str, list[nn.Parameter]] = {"decay": [], "no_decay": [], "codebooks": []}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            buckets[classify_param_group(name)].append(p)
        groups: list[dict[str, Any]] = []
        if buckets["decay"]:
            groups.append(
                {"group_name": "decay", "params": buckets["decay"], "weight_decay": float(weight_decay),
                 "lr": float(lr), "lr_scale": 1.0}
            )
        if buckets["no_decay"]:
            groups.append(
                {"group_name": "no_decay", "params": buckets["no_decay"], "weight_decay": 0.0,
                 "lr": float(lr), "lr_scale": 1.0}
            )
        if buckets["codebooks"]:
            groups.append(
                {"group_name": "codebooks", "params": buckets["codebooks"], "weight_decay": 0.0,
                 "lr": float(lr) * float(codebook_lr_scale), "lr_scale": float(codebook_lr_scale)}
            )
        return groups

    @torch.no_grad()
    def apply_proximal_anchor_decay(
        model: nn.Module,
        init_params: dict[str, torch.Tensor],
        lr_now: float,
        anchor_pull: float,
    ) -> None:
        """Decoupled proximal anchor decay on transformer matrices only (avoids Adam sign-step distortion)."""
        if anchor_pull <= 0.0 or not init_params:
            return
        alpha = min(0.5, max(0.0, float(lr_now) * float(anchor_pull)))
        if alpha <= 0.0:
            return
        for name, p in model.named_parameters():
            init_p = init_params.get(name)
            if init_p is not None:
                p.add_(init_p - p, alpha=alpha)

    def save_bf16_checkpoint(
        state_dict: dict[str, torch.Tensor],
        src_config_path: Path,
        out_dir: Path,
        num_layers: int = 5,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from safetensors.torch import save_file  # type: ignore

        expected = set(expected_dflash2_tensor_names(num_layers))
        actual = set(state_dict.keys())
        assert actual == expected, f"tensor schema mismatch: missing={expected - actual}, extra={actual - expected}"
        sd_bf16 = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in state_dict.items()}
        bad = [k for k, v in sd_bf16.items() if not bool(torch.isfinite(v).all())]
        assert not bad, f"refusing to export non-finite tensors: {bad[:4]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        tmp_st = out_dir / f".model.safetensors.tmp.{pid}"
        tmp_cfg = out_dir / f".config.json.tmp.{pid}"
        save_file(sd_bf16, str(tmp_st))
        shutil.copyfile(src_config_path, tmp_cfg)
        os.replace(tmp_st, out_dir / "model.safetensors")
        os.replace(tmp_cfg, out_dir / "config.json")
        if metadata is not None:
            tmp_meta = out_dir / f".checkpoint_state.json.tmp.{pid}"
            tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_meta, out_dir / "checkpoint_state.json")

    def load_embed_tokens_from_base(base_model_dir: Path, vocab_size: int, hidden_size: int) -> torch.Tensor:
        from safetensors import safe_open  # type: ignore

        index_path = base_model_dir / "model.safetensors.index.json"
        candidates = ["model.language_model.embed_tokens.weight", "model.embed_tokens.weight"]
        if index_path.is_file():
            wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            for key in candidates:
                if key in wmap:
                    with safe_open(str(base_model_dir / wmap[key]), framework="pt", device="cpu") as sf:
                        t = sf.get_tensor(key)
                        assert tuple(t.shape) == (vocab_size, hidden_size), t.shape
                        return t.to(torch.bfloat16).contiguous()
        for sp in sorted(base_model_dir.glob("*.safetensors")):
            with safe_open(str(sp), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for key in candidates:
                    if key in keys:
                        t = sf.get_tensor(key)
                        assert tuple(t.shape) == (vocab_size, hidden_size), t.shape
                        return t.to(torch.bfloat16).contiguous()
        raise FileNotFoundError(f"embed_tokens not found in {base_model_dir}")

    def load_lm_head_bf16(lm_head_path: Path, vocab_size: int, hidden_size: int, device: torch.device) -> torch.Tensor:
        mm = np.memmap(lm_head_path, dtype="<u2", mode="r", shape=(vocab_size, hidden_size))
        return torch.from_numpy(np.array(mm, copy=True)).view(torch.bfloat16).to(device)

    def sequence_step_backward(
        draft: DFlash2DraftModel,
        seq: ShardSequence,
        embed_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        device: torch.device,
        max_anchors: int,
        gamma: float,
        sel_weight: float,
        loss_chunk: int,
        grad_accum_div: float,
        rng: np.random.Generator,
        *,
        eal_weight: float = 1.5,
        chain_anchor_frac: float = 0.5,
        pred_sample_prob: float = 0.25,
        bf16_amp: bool = True,
    ) -> dict[str, float]:
        B = draft.cfg.block_size
        S_slots = B - 1
        scored_pos = np.flatnonzero(seq.scored_mask)
        if scored_pos.size < 2:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}

        # Map sequence-global position -> dense index inside seq.final_hidden_f32
        pos_to_hid = np.full(seq.seq_len, -1, dtype=np.int32)
        pos_to_hid[scored_pos] = np.arange(scored_pos.size, dtype=np.int32)

        # Valid anchors a: position a >= max(1, tap_span_start) so context has >= 1 tap,
        # and at least position a has a scored final_hidden target (for predicting token a+1).
        min_a = max(1, seq.tap_span_start)
        valid_anchors = scored_pos[(scored_pos >= min_a) & (scored_pos + 1 < seq.seq_len)]
        if valid_anchors.size == 0:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}
        chosen = sample_anchors(valid_anchors, max_anchors, rng, block_size=B, chain_frac=chain_anchor_frac)

        A = int(chosen.size)
        j_off = np.arange(S_slots, dtype=np.int64)[None, :]  # 0..6 -> predicts pos a+1..a+7 using hid[a+0..a+6]
        hid_pos = chosen[:, None] + j_off                    # [A, 7]
        in_bounds = hid_pos < seq.seq_len - 1
        hid_pos_clamped = np.minimum(hid_pos, seq.seq_len - 1)
        hid_idx = np.where(in_bounds, pos_to_hid[hid_pos_clamped], -1)
        valid_slot = hid_idx >= 0
        # Enforce contiguous valid prefix per anchor (never train across unmasked gaps)
        valid_slot = np.cumprod(valid_slot.astype(np.int32), axis=1).astype(bool)

        if not np.any(valid_slot):
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}

        max_ctx_pos = int(chosen.max())
        ctx_len = max_ctx_pos - seq.tap_span_start
        if ctx_len <= 0 or ctx_len > seq.tap_span_len:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}

        taps_t = torch.from_numpy(seq.taps_f32[:ctx_len]).to(device=device, dtype=torch.float32)
        ids_t = torch.from_numpy(seq.token_ids).to(device=device, dtype=torch.long)
        a_t = torch.from_numpy(chosen).to(device=device, dtype=torch.long)
        hid_t = torch.from_numpy(seq.final_hidden_f32).to(device=device, dtype=torch.float32)
        hid_idx_t = torch.from_numpy(np.maximum(hid_idx, 0)).to(device=device, dtype=torch.long)
        valid_t = torch.from_numpy(valid_slot).to(device=device)

        slot_decay = torch.exp(-torch.arange(S_slots, device=device, dtype=torch.float32) / gamma)[None, :]
        cum_valid_all = valid_t.float().cumprod(dim=1)
        weight = slot_decay * cum_valid_all
        den = weight.sum().clamp_min(1.0) * grad_accum_div
        total_valid_anchors = int((cum_valid_all.sum(dim=1) > 0.0).sum().item())
        if total_valid_anchors == 0:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}
        eal_den = float(total_valid_anchors) * grad_accum_div

        use_amp = bool(bf16_amp and device.type == "cuda")
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
        with amp_ctx:
            context = draft.encode_context(taps_t, start=seq.tap_span_start)
            h_all = draft.draft_hidden(context, ids_t[a_t], a_t, embed_w, start=seq.tap_span_start)

        # Whole-anchor chunking: anchors_per_chunk = max(1, loss_chunk // 7) = 73 (<= 511 rows).
        # Guarantees all 7 slots of every anchor stay in the same chunk for exact EAL/WTV survival products
        # AND for 25% scheduled predecessor sampling from slot j-1's own argmax prediction!
        anchors_per_chunk = anchors_per_chunk_for(loss_chunk, B)
        leaf_all = h_all.detach().requires_grad_()

        lm_f32 = lm_head_w.float() if lm_head_w.device.type == "cpu" else lm_head_w
        stats = {
            "rows": 0.0,
            "anchors": float(total_valid_anchors),
            "loss": 0.0,
            "kl_07": 0.0,
            "kl_10": 0.0,
            "ce": 0.0,
            "sel_kl": 0.0,
            "eal_wtv": 0.0,
            "eal_stoch": 0.0,
            "eal_greedy": 0.0,
            "w": 0.0,
        }

        for a0 in range(0, A, anchors_per_chunk):
            a1 = min(A, a0 + anchors_per_chunk)
            C_chunk = a1 - a0
            valid_c = valid_t[a0:a1]
            cum_valid_c = valid_c.float().cumprod(dim=1)
            valid_len_c = cum_valid_c.sum(dim=1)
            has_valid_c = valid_len_c > 0.0
            ci, ji = (cum_valid_c > 0.0).nonzero(as_tuple=True)
            if ci.numel() == 0:
                continue

            h_c = leaf_all[a0:a1]
            h = h_c[ci, ji]
            wt = weight[a0:a1][ci, ji]
            h_tgt = hid_t[hid_idx_t[a0:a1][ci, ji]]

            if lm_head_w.device.type == "cuda":
                logits_q = F.linear(h.to(torch.bfloat16), lm_head_w).float()
                with torch.no_grad():
                    logits_p = F.linear(h_tgt.to(torch.bfloat16), lm_head_w).float()
            else:
                logits_q = F.linear(h, lm_f32).float()
                with torch.no_grad():
                    logits_p = F.linear(h_tgt, lm_f32).float()

            with torch.no_grad():
                lab = logits_p.argmax(dim=-1)
                logp_10 = F.log_softmax(logits_p, dim=-1)
                p_10 = logp_10.exp()
                logp_07 = F.log_softmax(logits_p / 0.7, dim=-1)
                p_07 = logp_07.exp()

            logq_10 = F.log_softmax(logits_q, dim=-1)
            logq_07 = F.log_softmax(logits_q / 0.7, dim=-1)
            kl_07 = (p_07 * (logp_07 - logq_07)).sum(dim=-1) * (0.7 * 0.7)
            kl_10 = (p_10 * (logp_10 - logq_10)).sum(dim=-1)
            ce = -logq_10.gather(1, lab[:, None])[:, 0]

            # Dual-Target WTV (exact full-vocab T=0.7 overlap) + SoloSpec EAL (greedy argmax acceptance)
            alpha_stoch_flat = torch.minimum(p_07, logq_07.exp()).sum(dim=-1).clamp(0.0, 1.0)
            alpha_greedy_flat = logq_10.gather(1, lab[:, None])[:, 0].exp().clamp(0.0, 1.0)

            alpha_stoch = torch.zeros((C_chunk, S_slots), device=device, dtype=torch.float32)
            alpha_greedy = torch.zeros((C_chunk, S_slots), device=device, dtype=torch.float32)
            alpha_stoch[ci, ji] = alpha_stoch_flat
            alpha_greedy[ci, ji] = alpha_greedy_flat

            # Explicit S_slots-step survival product (avoids cumprod 0/0 backward edge cases)
            surv_s_terms = []
            surv_g_terms = []
            run_s = torch.ones((C_chunk,), device=device, dtype=torch.float32)
            run_g = torch.ones((C_chunk,), device=device, dtype=torch.float32)
            for k in range(S_slots):
                m_k = cum_valid_c[:, k]
                run_s = run_s * torch.where(m_k > 0.0, alpha_stoch[:, k], torch.ones_like(run_s))
                run_g = run_g * torch.where(m_k > 0.0, alpha_greedy[:, k], torch.ones_like(run_g))
                surv_s_terms.append(run_s * m_k)
                surv_g_terms.append(run_g * m_k)
            surv_s = torch.stack(surv_s_terms, dim=1)
            surv_g = torch.stack(surv_g_terms, dim=1)
            eal_s_per_anchor = surv_s.sum(dim=1) / valid_len_c.clamp_min(1.0)
            eal_g_per_anchor = surv_g.sum(dim=1) / valid_len_c.clamp_min(1.0)
            eal_dual_per_anchor = 0.65 * eal_s_per_anchor + 0.35 * eal_g_per_anchor
            eal_wtv_per_anchor = (1.0 - eal_dual_per_anchor) * has_valid_c.float()

            # Soft top-16 target-mass-weighted selector KL with 25% scheduled predecessor sampling (ji >= 1)
            with torch.no_grad():
                gt_prev_ids = ids_t[a_t[a0:a1][ci] + ji]
                if pred_sample_prob > 0.0:
                    pred_tok_grid = torch.full((C_chunk, S_slots), -1, device=device, dtype=torch.long)
                    pred_tok_grid[ci, ji] = logits_q.argmax(dim=-1)
                    prev_j_clamped = (ji - 1).clamp_min(0)
                    draft_prev_ids = pred_tok_grid[ci, prev_j_clamped]
                    use_draft = (
                        (ji > 0)
                        & (draft_prev_ids >= 0)
                        & (torch.rand(ji.shape, device=device) < float(pred_sample_prob))
                    )
                    prev_ids_chunk = torch.where(use_draft, draft_prev_ids, gt_prev_ids)
                else:
                    prev_ids_chunk = gt_prev_ids

            unary, cand = logits_q.topk(draft.cfg.selector_top_k, dim=-1)
            score = draft.candidate_selector.score(cand, unary, h, prev_ids_chunk)
            with torch.no_grad():
                p_cand_raw = p_07.gather(1, cand)
                cand_mass = p_cand_raw.sum(dim=-1, keepdim=True)
                has_mass = (cand_mass[:, 0] > 1e-6).float()
                p_cand = p_cand_raw / cand_mass.clamp_min(1e-12)
            log_sel = F.log_softmax(score / 0.7, dim=-1)
            sel_kl = (p_cand * (p_cand.clamp_min(1e-12).log() - log_sel)).sum(dim=-1) * has_mass * (0.7 * 0.7)

            token_loss = (wt * (0.35 * kl_07 + 0.15 * kl_10 + 0.15 * ce + sel_weight * sel_kl)).sum() / den
            eal_loss = eal_wtv_per_anchor.sum() / eal_den
            chunk_loss = token_loss + (float(eal_weight) * eal_loss if eal_weight > 0.0 else 0.0)
            chunk_loss.backward()

            with torch.no_grad():
                stats["rows"] += float(ci.numel())
                stats["loss"] += float(chunk_loss.item())
                stats["kl_07"] += float((wt * kl_07).sum().item())
                stats["kl_10"] += float((wt * kl_10).sum().item())
                stats["ce"] += float((wt * ce).sum().item())
                stats["sel_kl"] += float((wt * sel_kl).sum().item())
                stats["eal_wtv"] += float(eal_wtv_per_anchor.sum().item())
                stats["eal_stoch"] += float((eal_s_per_anchor * has_valid_c.float()).sum().item())
                stats["eal_greedy"] += float((eal_g_per_anchor * has_valid_c.float()).sum().item())
                stats["w"] += float(wt.sum().item())

        if leaf_all.grad is not None:
            h_all.backward(leaf_all.grad)
        return stats

    return {
        "nvfp4_46_fake_quant_ste": nvfp4_46_fake_quant_ste,
        "DFlash2Config": DFlash2Config,
        "DFlash2DraftModel": DFlash2DraftModel,
        "ModelEMA": ModelEMA,
        "build_adamw_param_groups": build_adamw_param_groups,
        "apply_proximal_anchor_decay": apply_proximal_anchor_decay,
        "save_bf16_checkpoint": save_bf16_checkpoint,
        "load_embed_tokens_from_base": load_embed_tokens_from_base,
        "load_lm_head_bf16": load_lm_head_bf16,
        "sequence_step_backward": sequence_step_backward,
    }


def cosine_lr(progress: float, lr_start: float, lr_end: float) -> float:
    p = max(0.0, min(1.0, progress))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * p))


def train_main(args: argparse.Namespace) -> int:
    torch, nn, _ = _import_torch()
    from safetensors.torch import load_file  # type: ignore

    comp = build_torch_components()
    DFlash2Config = comp["DFlash2Config"]
    DFlash2DraftModel = comp["DFlash2DraftModel"]
    ModelEMA = comp["ModelEMA"]
    build_adamw_param_groups = comp["build_adamw_param_groups"]
    apply_proximal_anchor_decay = comp["apply_proximal_anchor_decay"]
    save_bf16_checkpoint = comp["save_bf16_checkpoint"]
    load_embed_tokens_from_base = comp["load_embed_tokens_from_base"]
    load_lm_head_bf16 = comp["load_lm_head_bf16"]
    sequence_step_backward = comp["sequence_step_backward"]

    provenance = inspect_shards_provenance(
        args.shards_dir,
        expected_lora_sha256=args.expect_lora_sha256,
        require_parity_pass=args.require_parity_receipt,
        parity_report_path=args.parity_report,
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = DFlash2Config.from_dir(args.init_drafter)
    model = DFlash2DraftModel(cfg).to(device=device, dtype=torch.float32)
    init_sd = load_file(str(args.init_drafter / "model.safetensors"))
    model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in init_sd.items()}, strict=True)
    # Only clone transformer linear matrices for decoupled proximal anchor decay (never 127.1M codebooks/norms/convs).
    init_params = (
        {n: p.detach().clone() for n, p in model.named_parameters() if classify_param_group(n) == "decay"}
        if args.anchor_pull > 0.0
        else {}
    )

    embed_w = load_embed_tokens_from_base(args.base_model, cfg.vocab_size, cfg.hidden_size).to(device)
    lm_head_w = load_lm_head_bf16(args.lm_head, cfg.vocab_size, cfg.hidden_size, device)
    shard_files = list_shard_files(args.shards_dir)

    # Validate every shard up front (flags, exact ordered tap IDs, hidden size) and count sequences
    # for exact epoch/step progress scheduling.
    total_seqs = 0
    for sp in shard_files:
        with sp.open("rb") as fh:
            u = struct.unpack(SHARD_HEADER_FMT, fh.read(SHARD_HEADER_SIZE))
        if u[0] != SHARD_MAGIC or u[1] != SHARD_VERSION:
            raise ValueError(f"{sp}: invalid magic/version {u[0]!r}/{u[1]}")
        validate_training_shard_header(sp, int(u[2]), list(u[5 : 5 + u[4]]), cfg.target_layer_ids)
        if int(u[3]) != cfg.hidden_size:
            raise ValueError(f"{sp}: hidden_size {u[3]} != drafter hidden_size {cfg.hidden_size}")
        total_seqs += int(u[13])
    assert total_seqs > 0, "0 sequences in shards"

    steps_per_epoch = max(1, math.ceil(total_seqs / args.grad_accum))
    total_steps = max(1, int(round(steps_per_epoch * args.epochs)))
    qat_start_step = int(round(steps_per_epoch * args.qat_start_epoch))
    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))

    param_groups = build_adamw_param_groups(
        model, lr=args.lr, weight_decay=args.weight_decay, codebook_lr_scale=args.codebook_lr_scale
    )
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    rng = np.random.default_rng(args.seed)
    # Track EMA from step 0 so ckpt-pre-qat and BF16-only runs always benefit from EMA smoothing.
    ema = ModelEMA(model, decay=args.ema_decay)
    qat_active = False
    pre_qat_saved = False
    global_step = 0
    qat_steps = 0
    accum_count = 0
    accum_st = new_accum_stats()
    exported_ckpts: list[str] = []
    step_t0 = time.time()
    opt.zero_grad(set_to_none=True)

    stop_sig = [0]

    def _handle_stop_signal(signum, _frame):
        stop_sig[0] = int(signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop_signal)
    prev_sigint = signal.signal(signal.SIGINT, _handle_stop_signal)

    def _write_run_manifest(*, interrupted: bool, signal_num: int = 0) -> None:
        manifest_out = {
            "format": "extensa_dflash2_train_manifest_v2",
            "shards_dir": str(args.shards_dir),
            "lm_head": str(args.lm_head),
            "base_model": str(args.base_model),
            "init_drafter": str(args.init_drafter),
            "provenance": provenance,
            "optimizer_steps": global_step,
            "qat_steps": qat_steps,
            "planned_steps": total_steps,
            "sequences": total_seqs,
            "qat_active": qat_active,
            "interrupted": interrupted,
            "signal": signal_num,
            "loss_config": {
                "anchors_per_chunk": anchors_per_chunk_for(args.loss_chunk, cfg.block_size),
                "eal_weight": args.eal_weight,
                "eal_warmup_frac": args.eal_warmup_frac,
                "selector_weight": args.selector_weight,
                "chain_anchor_frac": args.chain_anchor_frac,
                "pred_sample_prob": args.pred_sample_prob,
                "gamma": args.gamma,
                "bf16_amp": not args.no_bf16_amp,
            },
            "param_groups": [
                {
                    "group_name": pg["group_name"],
                    "num_tensors": len(pg["params"]),
                    "weight_decay": pg["weight_decay"],
                    "lr_scale": pg["lr_scale"],
                }
                for pg in param_groups
            ],
            "anchor_pull": args.anchor_pull,
            "checkpoints": sorted(set(exported_ckpts)),
        }
        pid = os.getpid()
        for fname, payload in (
            ("manifest.json", manifest_out),
            (
                "train_summary.json",
                {
                    "optimizer_steps": global_step,
                    "qat_steps": qat_steps,
                    "planned_steps": total_steps,
                    "sequences": total_seqs,
                    "qat_active": qat_active,
                    "interrupted": interrupted,
                    "provenance": provenance,
                },
            ),
        ):
            tmp_p = args.out_dir / f".{fname}.tmp.{pid}"
            tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_p, args.out_dir / fname)

    print(
        f"[dflash2-local] device={device} bf16_amp={not args.no_bf16_amp and device.type == 'cuda'} "
        f"shards={len(shard_files)} seqs={total_seqs} epochs={args.epochs} total_steps={total_steps} "
        f"qat_start_step={qat_start_step} (ep {args.qat_start_epoch}) "
        f"anchors_per_chunk={anchors_per_chunk_for(args.loss_chunk, cfg.block_size)} "
        f"eal_weight={args.eal_weight} (warmup={args.eal_warmup_frac})",
        flush=True,
    )

    def optimizer_step(n_accum: int, acc: dict[str, float], eal_w_now: float) -> None:
        nonlocal global_step, qat_steps, accum_count, accum_st, step_t0
        # sequence_step_backward scaled every loss by 1/grad_accum; rescale a partial batch to a true mean.
        if n_accum < args.grad_accum:
            fix = float(args.grad_accum) / float(n_accum)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(fix)

        if not qat_active:
            if global_step < warmup_steps:
                lr_now = args.lr * float(global_step + 1) / float(warmup_steps)
            else:
                prog = (global_step - warmup_steps) / max(1, qat_start_step - warmup_steps)
                lr_now = cosine_lr(prog, args.lr, args.qat_lr_start)
        else:
            prog = (global_step - qat_start_step) / max(1, total_steps - qat_start_step)
            lr_now = cosine_lr(prog, args.qat_lr_start, args.qat_lr_end)
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        opt.step()
        apply_proximal_anchor_decay(model, init_params, lr_now, args.anchor_pull)
        opt.zero_grad(set_to_none=True)
        ema.update(model)

        global_step += 1
        if qat_active:
            qat_steps += 1

        if global_step % args.log_every == 0 or global_step == total_steps:
            dt = time.time() - step_t0
            step_t0 = time.time()
            w_den = max(1e-6, acc["w"])
            a_den = max(1.0, acc["anchors"])
            rec = {
                "step": global_step,
                "epoch": round(global_step / steps_per_epoch, 4),
                "qat": int(qat_active),
                "lr": lr_now,
                "eal_w": round(eal_w_now, 4),
                "grad_norm": grad_norm,
                "seqs": int(acc["n_seqs"]),
                "rows": int(acc["rows"]),
                "kl_07": acc["kl_07"] / w_den,
                "kl_10": acc["kl_10"] / w_den,
                "ce": acc["ce"] / w_den,
                "sel_kl": acc["sel_kl"] / w_den,
                "eal_wtv": acc["eal_wtv"] / a_den,
                "eal_stoch": acc["eal_stoch"] / a_den,
                "eal_greedy": acc["eal_greedy"] / a_den,
                "sec": round(dt, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(f"[step {global_step}/{total_steps}] {json.dumps(rec)}", flush=True)

        if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0):
            latest_dir = args.out_dir / "ckpt-latest"
            save_bf16_checkpoint(
                ema.export_state_dict_bf16(),
                args.init_drafter / "config.json",
                latest_dir,
                cfg.num_hidden_layers,
                metadata={
                    "step": global_step,
                    "qat_active": qat_active,
                    "qat_steps": qat_steps,
                    "epoch": round(global_step / steps_per_epoch, 4),
                    "reason": "periodic",
                },
            )
            exported_ckpts.append("ckpt-latest")
            print(f"[dflash2-local] saved periodic EMA crash-save -> {latest_dir} (step {global_step})", flush=True)

        accum_count = 0
        accum_st = new_accum_stats()

    try:
        n_full_epochs = math.ceil(args.epochs)
        for _ep in range(n_full_epochs):
            order = list(shard_files)
            rng.shuffle(order)
            for sp in order:
                for seq in iter_shard_sequences(sp, cfg.target_layer_ids):
                    if global_step >= total_steps or stop_sig[0] != 0:
                        break
                    # Pre-QAT EMA snapshot + transition into NVFP4 4/6 QAT STE + fresh QAT EMA
                    if not qat_active and global_step >= qat_start_step and args.qat_start_epoch < args.epochs:
                        if not pre_qat_saved:
                            pre_dir = args.out_dir / "ckpt-pre-qat"
                            save_bf16_checkpoint(
                                ema.export_state_dict_bf16(),
                                args.init_drafter / "config.json",
                                pre_dir,
                                cfg.num_hidden_layers,
                                metadata={
                                    "step": global_step,
                                    "qat_active": False,
                                    "epoch": round(global_step / steps_per_epoch, 4),
                                    "reason": "pre_qat_ema",
                                },
                            )
                            exported_ckpts.append("ckpt-pre-qat")
                            print(f"[dflash2-local] saved pre-QAT EMA BF16 snapshot -> {pre_dir}", flush=True)
                            pre_qat_saved = True
                        n_qat = model.set_nvfp4_qat(True, skip_sensitive=args.qat_skip_sensitive)
                        ema = ModelEMA(model, decay=args.ema_decay)
                        qat_active = True
                        print(
                            f"[dflash2-local] enabled NVFP4 4/6 QAT STE on {n_qat} linear matrices + QAT EMA(decay={args.ema_decay})",
                            flush=True,
                        )

                    eal_w_now = anneal_eal_weight(global_step, total_steps, args.eal_weight, args.eal_warmup_frac)
                    st = sequence_step_backward(
                        model,
                        seq,
                        embed_w,
                        lm_head_w,
                        device,
                        args.max_anchors,
                        args.gamma,
                        args.selector_weight,
                        args.loss_chunk,
                        float(args.grad_accum),
                        rng,
                        eal_weight=eal_w_now,
                        chain_anchor_frac=args.chain_anchor_frac,
                        pred_sample_prob=args.pred_sample_prob,
                        bf16_amp=not args.no_bf16_amp,
                    )
                    if st["rows"] <= 0:
                        continue
                    accum_count += 1
                    merge_accum_stats(accum_st, st)
                    if accum_count >= args.grad_accum:
                        optimizer_step(accum_count, accum_st, eal_w_now)
                if global_step >= total_steps or stop_sig[0] != 0:
                    break
            # Flush the epoch's partial accumulation instead of silently dropping it.
            if accum_count > 0 and global_step < total_steps and stop_sig[0] == 0:
                eal_w_now = anneal_eal_weight(global_step, total_steps, args.eal_weight, args.eal_warmup_frac)
                optimizer_step(accum_count, accum_st, eal_w_now)
            if global_step >= total_steps or stop_sig[0] != 0:
                break

        if stop_sig[0] != 0:
            if accum_count > 0:
                eal_w_now = anneal_eal_weight(global_step, total_steps, args.eal_weight, args.eal_warmup_frac)
                optimizer_step(accum_count, accum_st, eal_w_now)
            intr_dir = args.out_dir / "ckpt-interrupt"
            save_bf16_checkpoint(
                ema.export_state_dict_bf16(),
                args.init_drafter / "config.json",
                intr_dir,
                cfg.num_hidden_layers,
                metadata={
                    "step": global_step,
                    "qat_active": qat_active,
                    "qat_steps": qat_steps,
                    "signal": stop_sig[0],
                    "reason": "signal_interrupt",
                },
            )
            exported_ckpts.append("ckpt-interrupt")
            _write_run_manifest(interrupted=True, signal_num=stop_sig[0])
            print(
                f"[dflash2-local] caught signal {stop_sig[0]} at step {global_step}; saved crash checkpoint -> {intr_dir}",
                flush=True,
            )
            return 128 + stop_sig[0]

        if global_step == 0:
            raise RuntimeError(
                "training made zero optimizer updates (no sequence produced loss rows); refusing to export unchanged weights"
            )
        if qat_active and qat_steps == 0:
            raise RuntimeError("QAT was enabled but made zero QAT optimizer updates; refusing to export")
        print(f"[dflash2-local] optimizer updates={global_step} (QAT updates={qat_steps})", flush=True)

        final_name = "ckpt-qat-final" if qat_active else "ckpt-final"
        final_dir = args.out_dir / final_name
        save_bf16_checkpoint(
            model.state_dict(),
            args.init_drafter / "config.json",
            final_dir,
            cfg.num_hidden_layers,
            metadata={"step": global_step, "qat_active": qat_active, "qat_steps": qat_steps, "reason": "final"},
        )
        exported_ckpts.append(final_name)
        print(f"[dflash2-local] exported final checkpoint -> {final_dir}", flush=True)

        ema_name = "ckpt-qat-ema" if qat_active else "ckpt-ema"
        ema_dir = args.out_dir / ema_name
        save_bf16_checkpoint(
            ema.export_state_dict_bf16(),
            args.init_drafter / "config.json",
            ema_dir,
            cfg.num_hidden_layers,
            metadata={"step": global_step, "qat_active": qat_active, "qat_steps": qat_steps, "reason": "final_ema"},
        )
        exported_ckpts.append(ema_name)
        print(f"[dflash2-local] exported EMA checkpoint -> {ema_dir}", flush=True)
        _write_run_manifest(interrupted=False)
        return 0
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def _write_test_shard(path: Path, H: int, layers: list[int], tap_fp8: bool, rng: np.random.Generator) -> ShardSequence:
    seq_len = 24
    toks = rng.integers(5, 60, size=seq_len, dtype=np.int32)
    mask = np.zeros(seq_len, dtype=np.uint8)
    mask[8:] = 1
    num_scored = int(mask.sum())
    taps = rng.standard_normal((seq_len, len(layers), H)).astype(np.float32) * 0.5
    hid = rng.standard_normal((num_scored, H)).astype(np.float32) * 0.5
    flags = (FLAG_TAP_FP8 if tap_fp8 else 0) | FLAG_FP8_TC | FLAG_DETERMINISTIC_PREFILL
    layers_pad = layers + [0] * (8 - len(layers))
    with path.open("wb") as fh:
        fh.write(
            struct.pack(
                SHARD_HEADER_FMT,
                SHARD_MAGIC,
                SHARD_VERSION,
                flags,
                H,
                len(layers),
                *layers_pad,
                1,
                seq_len,
                num_scored,
            )
        )
        fh.write(struct.pack(SEQ_HEADER_FMT, 7, seq_len, 0, seq_len, num_scored, 0, 0))
        fh.write(toks.astype("<i4").tobytes())
        fh.write(mask.astype(np.uint8).tobytes())
        if tap_fp8:
            # Simple rowwise E4M3 quantization matching C++
            rmax = np.max(np.abs(taps), axis=-1)
            sc = np.where(rmax > 0, np.maximum(rmax / FP8_E4M3_MAX, 1e-30), 1.0).astype(np.float32)
            inv = np.where(rmax > 0, 1.0 / sc, 0.0).astype(np.float32)
            scaled = np.clip(taps * inv[..., None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
            finite_codes = np.array([i for i in range(256) if not math.isnan(float(FP8_E4M3_LUT[i]))], dtype=np.uint8)
            finite_vals = FP8_E4M3_LUT[finite_codes]
            order = np.argsort(finite_vals)
            sv, scodes = finite_vals[order], finite_codes[order]
            flat = scaled.reshape(-1)
            idx = np.searchsorted(sv, flat)
            hi = np.minimum(idx, len(sv) - 1)
            lo = np.maximum(idx - 1, 0)
            q = np.where(np.abs(sv[hi] - flat) < np.abs(flat - sv[lo]), scodes[hi], scodes[lo]).astype(np.uint8)
            fh.write(q.tobytes())
            fh.write(sc.astype("<f4").tobytes())
        else:
            fh.write(f32_to_bf16_u16_np(taps).tobytes())
        fh.write(f32_to_bf16_u16_np(hid).tobytes())
    return ShardSequence(
        seq_id=7,
        seq_len=seq_len,
        tap_span_start=0,
        tap_span_len=seq_len,
        num_scored=num_scored,
        token_ids=toks,
        scored_mask=mask,
        taps_f32=taps.reshape(seq_len, len(layers) * H),
        final_hidden_f32=hid,
        tap_layers=layers,
    )


def self_test() -> int:
    rng = np.random.default_rng(2026)
    H = 64
    layers = [19, 23, 27, 31, 35]

    # 0. Training shard guards: decode-reference, nondeterministic and wrong-tap shards are rejected.
    ok_flags = FLAG_FP8_TC | FLAG_DETERMINISTIC_PREFILL
    validate_training_shard_header(Path("ok.bin"), ok_flags, layers, layers)
    for bad_flags, bad_layers, needle in (
        (ok_flags | FLAG_PARITY_DECODE, layers, "parity-decode"),
        (FLAG_FP8_TC, layers, "nondeterministic"),
        (ok_flags | FLAG_FP4_TC, layers, "W4A4"),
        (ok_flags, [19, 23, 27, 35, 31], "target_layer_ids"),
        (ok_flags, [18, 23, 27, 31, 35], "target_layer_ids"),
    ):
        try:
            validate_training_shard_header(Path("bad.bin"), bad_flags, bad_layers, layers)
            raise AssertionError(f"shard guard should have rejected {needle}")
        except ValueError as e:
            assert needle in str(e), str(e)

    # 1. Exact 81-tensor schema count check
    names_81 = expected_dflash2_tensor_names(5)
    assert len(names_81) == 81 and len(set(names_81)) == 81, f"expected 81 unique tensors, got {len(names_81)}"

    # 2. Shard format round-trip (both BF16 & FP8) + W4A4 rejection
    with tempfile.TemporaryDirectory(prefix="train_dflash2_selftest_") as td:
        tmp = Path(td)
        for fp8 in (False, True):
            sp = tmp / f"shard_{'fp8' if fp8 else 'bf16'}.bin"
            ref = _write_test_shard(sp, H, layers, fp8, rng)
            got = list(iter_shard_sequences(sp))
            assert len(got) == 1
            s = got[0]
            assert s.seq_id == ref.seq_id and s.seq_len == ref.seq_len and s.num_scored == ref.num_scored
            assert np.array_equal(s.token_ids, ref.token_ids)
            assert np.array_equal(s.scored_mask, ref.scored_mask)
            rel_err = np.linalg.norm(s.taps_f32 - ref.taps_f32) / max(1e-6, np.linalg.norm(ref.taps_f32))
            tol = 0.05 if fp8 else 0.01
            assert rel_err < tol, f"tap round-trip rel_err={rel_err} > {tol}"
            hid_err = np.linalg.norm(s.final_hidden_f32 - ref.final_hidden_f32) / max(
                1e-6, np.linalg.norm(ref.final_hidden_f32)
            )
            assert hid_err < 0.01, f"final_hidden round-trip rel_err={hid_err}"

        # 3. Reference NVFP4 4/6 quantization invariants
        w_np = rng.standard_normal((16, 64)).astype(np.float32) * 0.4
        w_np[0, :] = 0.0  # all-zero row safety
        w_q = quantize_nvfp4_46_np(w_np)
        assert np.all(w_q[0] == 0.0), "zero row must stay zero"
        assert np.isfinite(w_q).all()
        q_rel = np.linalg.norm(w_q[1:] - w_np[1:]) / np.linalg.norm(w_np[1:])
        assert q_rel < 0.12, f"NVFP4 4/6 relative error too high: {q_rel}"

        # 4. Multi-temperature distillation + Dual-Target WTV/EAL + whole-anchor chunking + param groups check
        logits_p = rng.standard_normal((8, 128)).astype(np.float32) * 2.0
        cand = np.argsort(-logits_p, axis=-1)[:, :16]
        rows_i = np.arange(8)[:, None]
        exact_zero = multi_temp_distill_loss_np(logits_p, logits_p, logits_p[rows_i, cand], cand)
        assert exact_zero["kl_07"] < 1e-10 and exact_zero["kl_10"] < 1e-10 and exact_zero["sel_kl"] < 1e-10, exact_zero
        assert exact_zero["ce"] > 0.0
        shifted = multi_temp_distill_loss_np(logits_p, logits_p + rng.standard_normal(logits_p.shape) * 0.5, logits_p[rows_i, cand], cand)
        assert shifted["kl_07"] > 0.0 and shifted["kl_10"] > 0.0 and shifted["total"] > exact_zero["total"], shifted

        # Whole-anchor chunking (512 // 7 == 73), WTV+EAL exactness & chunk-invariance, contiguous cumprod masking
        assert anchors_per_chunk_for(512, 8) == 73
        lp_blk = rng.standard_normal((10, 7, 64)).astype(np.float32) * 2.0
        lq_blk = lp_blk + rng.standard_normal((10, 7, 64)).astype(np.float32) * 0.35
        vm_blk = np.ones((10, 7), dtype=bool)
        vm_blk[2, 3] = False  # gap at slot 3 -> cumprod must mask slots 3..6!
        vm_blk[5, 5:] = False
        r_c512 = dual_target_wtv_eal_loss_np(lp_blk, lq_blk, vm_blk, loss_chunk=512)
        r_c14 = dual_target_wtv_eal_loss_np(lp_blk, lq_blk, vm_blk, loss_chunk=14)
        assert abs(r_c512["total"] - r_c14["total"]) < 1e-10, (r_c512, r_c14)
        assert abs(r_c512["eal_wtv"] - r_c14["eal_wtv"]) < 1e-10, (r_c512, r_c14)
        r_id = dual_target_wtv_eal_loss_np(lp_blk, lp_blk, vm_blk, loss_chunk=512)
        assert abs(r_id["eal_stoch"] - 1.0) < 1e-10 and r_id["eal_wtv"] < r_c512["eal_wtv"], (r_id, r_c512)

        # Param group split check across all 81 tensor names
        grp_counts = {"decay": 0, "no_decay": 0, "codebooks": 0}
        for n in names_81:
            grp_counts[classify_param_group(n)] += 1
        assert grp_counts == {"decay": 47, "no_decay": 32, "codebooks": 2}, grp_counts

        # TVP lambda_eal annealing & consecutive-block anchor chains
        assert anneal_eal_weight(0, 100, 1.5, 0.2) == 0.0
        assert abs(anneal_eal_weight(10, 100, 1.5, 0.2) - 0.75) < 1e-12
        assert abs(anneal_eal_weight(20, 100, 1.5, 0.2) - 1.5) < 1e-12
        assert abs(anneal_eal_weight(0, 100, 1.5, 0.0) - 1.5) < 1e-12
        va = np.arange(10, 400, dtype=np.int64)
        ch = sample_anchors(va, 64, rng, block_size=8, chain_frac=0.5)
        assert ch.size == 64 and np.all(np.diff(ch) > 0)

        # 5. Full PyTorch STE + DFlash2 model + WTV/EAL + param groups + 81-tensor export check (when torch is installed)
        try:
            torch, _, _ = _import_torch()
        except ImportError:
            print(
                "PASS: train_dflash2_local --self-test (NumPy mode: 81-tensor schema, param groups, EXTHID01 BF16/FP8 round-trip, "
                "NVFP4 4/6 quantizer, whole-anchor WTV+EAL+TVP loss, anchor chains; PyTorch not installed in this Python env)"
            )
            return 0

        comp = build_torch_components()
        ste_fn = comp["nvfp4_46_fake_quant_ste"]
        wt = torch.from_numpy(w_np).requires_grad_(True)
        wq_t = ste_fn(wt)
        max_diff = float(np.max(np.abs(wq_t.detach().numpy() - w_q)))
        assert max_diff < 1e-5, f"Torch vs NumPy NVFP4 4/6 parity mismatch: {max_diff}"
        wq_t.sum().backward()
        assert torch.allclose(wt.grad, torch.ones_like(wt)), "STE backward must pass unity gradient"

        # Tiny 5-layer B=8 DFlash2 model must have EXACTLY 81 tensors matching dflash2.cpp!
        tiny_cfg = comp["DFlash2Config"](
            hidden_size=H,
            intermediate_size=128,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            sliding_window=64,
            block_size=8,
            mask_token_id=127,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=8,
            target_layer_ids=layers,
        )
        model = comp["DFlash2DraftModel"](tiny_cfg)
        sd_keys = set(model.state_dict().keys())
        assert len(sd_keys) == 81 and sd_keys == set(names_81), f"model keys mismatch: {len(sd_keys)}"
        pgs = comp["build_adamw_param_groups"](model, lr=4e-5, weight_decay=0.01, codebook_lr_scale=0.25)
        pg_map = {g["group_name"]: g for g in pgs}
        assert len(pg_map["decay"]["params"]) == 47 and pg_map["decay"]["weight_decay"] == 0.01
        assert len(pg_map["no_decay"]["params"]) == 32 and pg_map["no_decay"]["weight_decay"] == 0.0
        assert len(pg_map["codebooks"]["params"]) == 2 and pg_map["codebooks"]["weight_decay"] == 0.0
        assert abs(pg_map["codebooks"]["lr_scale"] - 0.25) < 1e-12

        n_qat = model.set_nvfp4_qat(True)
        assert n_qat == 47, f"expected 47 NVFP4 linear matrices (fc + sel_h + 5*9), got {n_qat}"

        embed_w = torch.randn(128, H, dtype=torch.bfloat16)
        lm_head_w = torch.randn(128, H, dtype=torch.bfloat16)
        seq = list(iter_shard_sequences(tmp / "shard_fp8.bin"))[0]
        ema = comp["ModelEMA"](model, decay=0.99)
        st = comp["sequence_step_backward"](
            model, seq, embed_w, lm_head_w, torch.device("cpu"), 8, 7.0, 1.0, 14, 1.0, rng,
            eal_weight=1.5, chain_anchor_frac=0.5, pred_sample_prob=0.25, bf16_amp=False,
        )
        assert st["rows"] > 0 and math.isfinite(st["loss"]) and st["loss"] > 0.0 and math.isfinite(st["eal_wtv"]), st
        assert any(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        ema.update(model)
        ema_bf16 = ema.export_state_dict_bf16()
        assert len(ema_bf16) == 81 and all(v.dtype == torch.bfloat16 for v in ema_bf16.values())

        # Optional safetensors round-trip if installed
        try:
            import safetensors.torch  # type: ignore

            cfg_json = tmp / "config.json"
            cfg_json.write_text(json.dumps({"dflash_config": {"block_size": 8}}), encoding="utf-8")
            export_dir = tmp / "export_ckpt"
            comp["save_bf16_checkpoint"](ema_bf16, cfg_json, export_dir, 5)
            reloaded = safetensors.torch.load_file(str(export_dir / "model.safetensors"))
            assert len(reloaded) == 81 and set(reloaded.keys()) == set(names_81)
        except ImportError:
            pass

    print("PASS: train_dflash2_local --self-test (full PyTorch: 81-tensor schema, EXTHID01 round-trip, NVFP4 4/6 STE parity, loss+EMA+export)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", type=Path, default=None, help="Directory of EXTHID01 shards from extensa dump-hidden")
    ap.add_argument("--lm-head", type=Path, default=None, help="Q6_32-dequantized lm_head.bf16 exported by dump-hidden")
    ap.add_argument("--base-model", type=Path, default=None, help="Base Qwen4-35B-A3B model dir (for embed_tokens.weight)")
    ap.add_argument("--init-drafter", type=Path, default=None, help="Warm-start B=8 DFlash2 dir (incoai / RadixArk)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for checkpoints & metrics.jsonl")
    ap.add_argument("--device", default="", help="Torch device (default: cuda if available else cpu)")
    ap.add_argument("--epochs", type=float, default=2.0, help="Total training epochs (default 2.0)")
    ap.add_argument("--qat-start-epoch", type=float, default=1.4, help="Epoch to save pre-QAT BF16 snapshot & enable NVFP4 4/6 QAT (default 1.4)")
    ap.add_argument("--qat-skip-sensitive", action="store_true", help="Exclude sel_h and conv kernel_projection from NVFP4 QAT")
    ap.add_argument("--lr", type=float, default=4e-5, help="Peak pre-QAT learning rate (default 4e-5)")
    ap.add_argument("--qat-lr-start", type=float, default=1e-5, help="QAT starting LR (default 1e-5)")
    ap.add_argument("--qat-lr-end", type=float, default=1e-6, help="QAT final cosine LR (default 1e-6)")
    ap.add_argument("--warmup-frac", type=float, default=0.05, help="Linear warmup fraction (default 0.05)")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay on transformer linear matrices only (default 0.01; 0 on norms/convs/codebooks)")
    ap.add_argument("--codebook-lr-scale", type=float, default=0.25, help="LR multiplier for selector predecessor/successor codebooks (default 0.25)")
    ap.add_argument("--anchor-pull", type=float, default=0.01, help="Decoupled proximal anchor decay on transformer matrices (default 0.01; 0.02 for Stage B)")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay for pre-QAT and QAT phases (default 0.995)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Sequences per optimizer step (default 4)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-anchors", type=int, default=512, help="Max anchors sampled per sequence (default 512)")
    ap.add_argument("--gamma", type=float, default=7.0, help="Slot decay gamma for B=8 (default 7.0)")
    ap.add_argument("--selector-weight", type=float, default=1.0, help="Weight on soft selector KL (default 1.0)")
    ap.add_argument("--eal-weight", type=float, default=1.5, help="Target Dual-Target WTV+EAL loss weight (default 1.5; 0 disables)")
    ap.add_argument("--eal-warmup-frac", type=float, default=0.20, help="TVP linear ramp fraction for lambda_eal 0->eal-weight (default 0.20; 0 for Stage B)")
    ap.add_argument("--chain-anchor-frac", type=float, default=0.50, help="Fraction of anchors sampled as consecutive 2-4 step chains (default 0.50)")
    ap.add_argument("--pred-sample-prob", type=float, default=0.25, help="Scheduled predecessor sampling prob for CandidateSelector slots j>=1 (default 0.25)")
    ap.add_argument("--loss-chunk", type=int, default=512, help="Max vocab loss chunk rows; rounded down to whole-anchor multiples of B-1 (default 512 -> 73 anchors)")
    ap.add_argument("--no-bf16-amp", action="store_true", help="Disable CUDA BF16 autocast on SDPA/linears")
    ap.add_argument("--save-every-steps", type=int, default=250, help="Periodic atomic EMA crash-save interval in optimizer steps (default 250; 0 disables)")
    ap.add_argument("--expect-lora-sha256", type=str, default=None, help="Require shard manifest.json lora_sha256 to match exactly")
    ap.add_argument("--parity-report", type=Path, default=None, help="Optional passing Step-0 verify_dump_hidden_parity.py JSON report to validate & embed in manifest.json")
    ap.add_argument("--require-parity-receipt", action="store_true", help="Refuse training unless a passing Step-0 parity receipt is present")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true", help="Run built-in CPU self-test")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    missing = [
        flag
        for flag, val in (
            ("--shards-dir", args.shards_dir),
            ("--lm-head", args.lm_head),
            ("--base-model", args.base_model),
            ("--init-drafter", args.init_drafter),
            ("--out-dir", args.out_dir),
        )
        if val is None
    ]
    if missing:
        ap.error("missing required arguments: " + ", ".join(missing))
    return train_main(args)


if __name__ == "__main__":
    sys.exit(main())
