#!/usr/bin/env python3
"""Zero-cost intra-basin SVD-denoised rank-32 LoRA checkpoint souping.

Averages 2+ checkpoints from the SAME v05 initialization basin directly in
effective weight-delta space Delta W = (alpha / r) * B @ A, then truncates SVD
back to rank r = 32 to strip tail gradient noise and tighten KLD.

HARD SAFETY GUARD:
  Refuses cross-family orthogonal soups! Independent adapters (e.g. v05 vs
  pi-adapted) have Frobenius cosine ~0.0001; adding orthogonal deltas inflates
  ||Delta W||_F and KLD without constructive alignment. Every pair of input
  checkpoints must exceed --min-cosine (default 0.35).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BASE_MODEL_ID,
    LORA_ALPHA,
    LORA_R,
    assert_attention_only_40_pairs,
    build_peft_config_dict,
    load_safetensors_f32,
    save_safetensors,
    validate_adapter_config,
)


def _pair_deltas(
    tensors: dict[str, np.ndarray],
    alpha: float,
    rank: int,
    enforce_40_pairs: bool = True,
) -> dict[str, np.ndarray]:
    """Reconstruct exact Delta W = (alpha / r) * B @ A for each LoRA module."""
    modules: dict[str, dict[str, np.ndarray]] = {}
    for name, arr in tensors.items():
        if name.endswith(".lora_A.weight"):
            base = name[: -len(".lora_A.weight")]
            modules.setdefault(base, {})["A"] = arr
        elif name.endswith(".lora_B.weight"):
            base = name[: -len(".lora_B.weight")]
            modules.setdefault(base, {})["B"] = arr
    if enforce_40_pairs:
        assert_attention_only_40_pairs(list(modules.keys()))
    scale = float(alpha) / float(rank)
    deltas: dict[str, np.ndarray] = {}
    for base in sorted(modules):
        pair = modules[base]
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"incomplete LoRA pair for {base}")
        deltas[base] = scale * (pair["B"].astype(np.float64) @ pair["A"].astype(np.float64))
    return deltas


def frobenius_cosine(
    deltas_a: dict[str, np.ndarray],
    deltas_b: dict[str, np.ndarray],
) -> float:
    """Compute global Frobenius inner-product cosine across all shared modules."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    keys = sorted(set(deltas_a) & set(deltas_b))
    if not keys:
        raise ValueError("no shared LoRA modules between checkpoints")
    for k in keys:
        a = deltas_a[k]
        b = deltas_b[k]
        dot += float(np.sum(a * b))
        norm_a += float(np.sum(a * a))
        norm_b += float(np.sum(b * b))
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 0.0:
        return 0.0
    return dot / denom


def effective_rank(singular_values: np.ndarray) -> float:
    s2 = singular_values * singular_values
    total = float(np.sum(s2))
    if total <= 0.0:
        return 0.0
    p = s2 / total
    p = p[p > 0.0]
    return float(math.exp(-np.sum(p * np.log(p))))


def svd_factorize_delta(delta: np.ndarray, rank: int, alpha: float) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Truncate Delta W to target rank and factorize back into (lora_A, lora_B).

    Guarantees (alpha / rank) * B @ A == U_r diag(S_r) Vt_r.
    """
    u, s, vt = np.linalg.svd(delta, full_matrices=False)
    r = min(rank, u.shape[1], vt.shape[0])
    s_r = s[:r]
    inv_scale = float(rank) / float(alpha)
    root_s = np.sqrt(np.maximum(s_r, 0.0) * inv_scale)
    b = (u[:, :r] * root_s[None, :]).astype(np.float32)
    a = (root_s[:, None] * vt[:r, :]).astype(np.float32)
    # Pad rows/cols with zeros only if matrix min-dim < target rank.
    if r < rank:
        b_pad = np.zeros((delta.shape[0], rank), dtype=np.float32)
        a_pad = np.zeros((rank, delta.shape[1]), dtype=np.float32)
        b_pad[:, :r] = b
        a_pad[:r, :] = a
        b, a = b_pad, a_pad

    total_energy = float(np.sum(s * s))
    kept_energy = float(np.sum(s_r * s_r))
    stats = {
        "fro_norm": float(np.sqrt(kept_energy)),
        "energy_retained": (kept_energy / total_energy) if total_energy > 0 else 1.0,
        "effective_rank": effective_rank(s_r),
        "sigma1_share": (float(s_r[0] ** 2) / kept_energy) if kept_energy > 0 else 0.0,
    }
    return a, b, stats


def soup_checkpoints(
    ckpt_dirs: list[Path],
    out_dir: Path,
    weights: list[float] | None = None,
    rank: int = LORA_R,
    alpha: float = LORA_ALPHA,
    min_cosine: float = 0.35,
    dtype: str = "BF16",
    enforce_40_pairs: bool = True,
) -> dict[str, Any]:
    if len(ckpt_dirs) < 2:
        raise ValueError("SVD soup requires at least 2 checkpoints")
    if weights is None:
        norm_w = [1.0 / len(ckpt_dirs)] * len(ckpt_dirs)
    else:
        if len(weights) != len(ckpt_dirs) or any(w <= 0 for w in weights):
            raise ValueError("weights must match checkpoint count and be strictly positive")
        s_w = sum(weights)
        norm_w = [w / s_w for w in weights]

    all_deltas: list[dict[str, np.ndarray]] = []
    for d in ckpt_dirs:
        cfg_path = d / "adapter_config.json"
        st_path = d / "adapter_model.safetensors"
        if not cfg_path.is_file() or not st_path.is_file():
            raise ValueError(f"missing adapter_config.json or adapter_model.safetensors in {d}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if enforce_40_pairs:
            validate_adapter_config(cfg)
        tensors, _ = load_safetensors_f32(st_path)
        all_deltas.append(_pair_deltas(tensors, float(cfg["lora_alpha"]), int(cfg["r"]), enforce_40_pairs=enforce_40_pairs))

    # Enforce shared module set and reject cross-family orthogonal soups.
    module_keys = sorted(all_deltas[0].keys())
    for i, d_map in enumerate(all_deltas[1:], start=1):
        if sorted(d_map.keys()) != module_keys:
            raise ValueError(f"checkpoint {i} module keys differ from checkpoint 0")

    cos_matrix: list[dict[str, Any]] = []
    for i in range(len(all_deltas)):
        for j in range(i + 1, len(all_deltas)):
            cos = frobenius_cosine(all_deltas[i], all_deltas[j])
            cos_matrix.append({"pair": [i, j], "cosine": round(cos, 6)})
            if cos < min_cosine:
                raise ValueError(
                    f"cross-family / orthogonal soup REJECTED: checkpoints ({i}, {j}) "
                    f"Frobenius cosine={cos:.4f} < min_cosine={min_cosine:.4f}. "
                    "Only soup checkpoints from the same initialization basin!"
                )

    out_tensors: dict[str, np.ndarray] = {}
    eranks = []
    energies = []
    total_fro_sq = 0.0
    for key in module_keys:
        blended = np.zeros_like(all_deltas[0][key], dtype=np.float64)
        for w, d_map in zip(norm_w, all_deltas):
            blended += w * d_map[key]
        a, b, stats = svd_factorize_delta(blended, rank=rank, alpha=alpha)
        out_tensors[f"{key}.lora_A.weight"] = a
        out_tensors[f"{key}.lora_B.weight"] = b
        eranks.append(stats["effective_rank"])
        energies.append(stats["energy_retained"])
        total_fro_sq += stats["fro_norm"] ** 2

    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        out_dir / "adapter_model.safetensors",
        out_tensors,
        dtype=dtype,
        metadata={"format": "pt", "extensa_v05_soup": "intra_basin_svd_r32"},
    )
    cfg_out = build_peft_config_dict()
    cfg_out["r"] = rank
    cfg_out["lora_alpha"] = alpha
    cfg_out["base_model_name_or_path"] = BASE_MODEL_ID
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n", encoding="utf-8")

    summary = {
        "souped_checkpoints": len(ckpt_dirs),
        "weights": [round(w, 6) for w in norm_w],
        "rank": rank,
        "alpha": alpha,
        "module_count": len(module_keys),
        "total_fro_norm": round(math.sqrt(total_fro_sq), 6),
        "mean_effective_rank": round(sum(eranks) / len(eranks), 4),
        "mean_energy_retained": round(sum(energies) / len(energies), 6),
        "pairwise_cosines": cos_matrix,
        "checkpoints": [Path(c).name for c in ckpt_dirs],
    }
    # The shipped report carries relative labels only; the absolute out_dir is returned to the caller.
    (out_dir / "soup_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {**summary, "out_dir": str(out_dir)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True, help="2+ intra-basin checkpoint directories")
    ap.add_argument("--weights", type=float, nargs="+", default=None, help="Optional positive blend weights")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=LORA_R)
    ap.add_argument("--alpha", type=float, default=LORA_ALPHA)
    ap.add_argument("--min-cosine", type=float, default=0.35)
    ap.add_argument("--dtype", choices=["BF16", "F32"], default="BF16")
    args = ap.parse_args()

    try:
        summary = soup_checkpoints(
            ckpt_dirs=args.ckpts,
            out_dir=args.out_dir,
            weights=args.weights,
            rank=args.rank,
            alpha=args.alpha,
            min_cosine=args.min_cosine,
            dtype=args.dtype,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
