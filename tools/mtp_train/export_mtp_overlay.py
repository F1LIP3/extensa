#!/usr/bin/env python3
"""Export fine-tuned Mistral 5 native MTP weights for zero-C++-change Extensa loading.

Supports two drop-in delivery formats:
  1. Patched BF16 dense overlay + freshly recomputed `1x32` UE8M0 power-of-two
     `qscale_weight` tensors (~151 MiB standalone `mtp_overlay.safetensors`, OR
     a drop-in `--patched-dir` hardlinking untouched shards/MXFP4 experts).
  2. Optional PEFT LoRA adapter (`--lora-out <dir> --lora-rank 128`) computed via
     truncated SVD of `W_trained - W_base` across the MTP dense linear matrices,
     directly loadable by Extensa's existing `--lora` merger (`lora.cpp`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# The 8 MTP dense matrices that carry checkpoint 1x32 UE8M0 qscale_weight tensors
# (verified against src/models/mistral5/config.cpp:dense_tensor_specs).
MTP_QSCALE_WEIGHT_KEYS: tuple[str, ...] = (
    "mtp_linear.weight",
    "mtp_layers.0.attention.wq.weight",
    "mtp_layers.0.attention.wk.weight",
    "mtp_layers.0.attention.wv.weight",
    "mtp_layers.0.attention.wo.weight",
    "mtp_layers.0.attention.indexer.wq_b.weight",
    "mtp_layers.0.shared_experts.w1.weight",
    "mtp_layers.0.shared_experts.w2.weight",
)

# All 11 MTP dense linear matrices eligible for optional SVD LoRA projection.
MTP_LORA_WEIGHT_KEYS: tuple[str, ...] = (
    "mtp_linear.weight",
    "mtp_layers.0.attention.wq.weight",
    "mtp_layers.0.attention.wk.weight",
    "mtp_layers.0.attention.wv.weight",
    "mtp_layers.0.attention.wo.weight",
    "mtp_layers.0.attention.indexer.wq_b.weight",
    "mtp_layers.0.attention.indexer.wk.weight",
    "mtp_layers.0.routed_expert_down_proj.weight",
    "mtp_layers.0.routed_expert_up_proj.weight",
    "mtp_layers.0.shared_experts.w1.weight",
    "mtp_layers.0.shared_experts.w2.weight",
)


def compute_ue8m0_qscale_weight(weight: torch.Tensor) -> torch.Tensor:
    """Compute exact 1x32 F32 positive-normal power-of-two qscale_weight.

    Matches `quantize_bf16_to_mxfp8_block32_host` and `convert_checkpoint_mxfp8`
    in `src/models/mistral5/weights.cpp:286-330`:
      - Every scale is a positive normal power of two (`exponent in [1, 253]`).
      - All-zero blocks receive `1.0f` (exponent 127) so `convert_checkpoint_mxfp8`
        never rejects a zero/subnormal/inf scale.
    """
    if weight.ndim != 2 or weight.shape[1] % 32 != 0:
        raise ValueError(f"Expected 2-D matrix with cols % 32 == 0, got {tuple(weight.shape)}")
    bf16 = weight.detach().to(dtype=torch.bfloat16, device="cpu").float()
    rows, cols = bf16.shape
    blocks = bf16.view(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1)

    ratio = torch.clamp(amax * (1.0 / 448.0), min=1e-30)
    raw_bits = ratio.contiguous().view(torch.int32)
    exp = torch.clamp((raw_bits + 0x007FFFFF) >> 23, min=1, max=253)
    exp = torch.where(amax > 0.0, exp, torch.full_like(exp, 127))
    scale_bits = (exp << 23).to(torch.int32)
    return scale_bits.view(torch.float32).contiguous()


def qscale_name_for(weight_key: str) -> str:
    if not weight_key.endswith(".weight"):
        raise ValueError(f"Expected .weight suffix, got {weight_key}")
    return weight_key[: -len(".weight")] + ".qscale_weight"


def build_mtp_overlay_tensors(
    mtp_state_dict: dict[str, torch.Tensor],
    has_checkpoint_qscales: bool = True,
) -> dict[str, torch.Tensor]:
    """Build exact BF16/F32 MTP overlay dict with freshly recomputed qscale_weights."""
    overlay: dict[str, torch.Tensor] = {}
    for key, tensor in mtp_state_dict.items():
        if key == "mtp_layers.0.router_biases":
            overlay[key] = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
        else:
            overlay[key] = tensor.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    if has_checkpoint_qscales:
        for wkey in MTP_QSCALE_WEIGHT_KEYS:
            if wkey in overlay:
                overlay[qscale_name_for(wkey)] = compute_ue8m0_qscale_weight(overlay[wkey])
    return overlay


def extract_mtp_state_from_checkpoint(ckpt_path: str | Path) -> dict[str, torch.Tensor]:
    """Load trained MTP checkpoint (either Extensa key format or speculators state dict)."""
    ckpt_path = Path(ckpt_path)
    if ckpt_path.is_dir():
        candidates = sorted(ckpt_path.glob("*.safetensors"))
        if not candidates:
            pt_files = sorted(ckpt_path.glob("*.pt"))
            if not pt_files:
                raise FileNotFoundError(f"No .safetensors or .pt files in {ckpt_path}")
            raw = torch.load(pt_files[0], map_location="cpu", weights_only=True)
            sd = raw.get("model", raw.get("state_dict", raw))
        else:
            sd = {}
            for f in candidates:
                sd.update(load_file(str(f), device="cpu"))
    elif ckpt_path.suffix == ".safetensors":
        sd = load_file(str(ckpt_path), device="cpu")
    else:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = raw.get("model", raw.get("state_dict", raw))

    # Already in Mistral 5 checkpoint naming?
    if "mtp_linear.weight" in sd:
        return {k: v for k, v in sd.items() if k.startswith("mtp_") and not k.endswith(".qscale_weight")}

    # Map from speculators/Mistral5MtpLayer module attribute names -> Mistral 5 keys
    def strip_prefix(k: str) -> str:
        for pref in ("module.", "_speculators_model.", "mtp_layers.0.", "mtp_layer."):
            while k.startswith(pref):
                k = k[len(pref) :]
        return k

    p = "mtp_layers.0."
    attr_to_ckpt = {
        "mtp_norm_e": "mtp_norm_e.weight",
        "mtp_norm_h": "mtp_norm_h.weight",
        "mtp_linear.weight": "mtp_linear.weight",
        "mtp_norm": "mtp_norm.weight",
        "attention_norm": p + "attention_norm.weight",
        "ffn_norm": p + "ffn_norm.weight",
        "shortcut_moe_pre_norm": p + "shortcut_moe_pre_norm.weight",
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
    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        short = strip_prefix(k)
        if short in attr_to_ckpt:
            mapped[attr_to_ckpt[short]] = v
    if not mapped:
        raise ValueError(f"Could not find recognizable Mistral 5 MTP keys in {ckpt_path}")
    return mapped


def export_patched_checkpoint_dir(
    base_model_dir: str | Path,
    overlay: dict[str, torch.Tensor],
    patched_dir: str | Path,
    use_symlink: bool = False,
) -> dict[str, Any]:
    """Create drop-in Extensa checkpoint directory hardlinking untouched shards."""
    base_dir = Path(base_model_dir)
    out_dir = Path(patched_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rewritten_shards: list[str] = []
    linked_shards: list[str] = []
    replaced_keys: set[str] = set()

    for item in sorted(base_dir.iterdir()):
        dst = out_dir / item.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if item.suffix == ".safetensors":
            with safe_open(str(item), framework="pt", device="cpu") as h:
                keys = list(h.keys())
                overlap = [k for k in keys if k in overlay]
                if not overlap:
                    if use_symlink:
                        dst.symlink_to(item.resolve())
                    else:
                        os.link(item, dst)
                    linked_shards.append(item.name)
                    continue
                shard_tensors = {k: (overlay[k] if k in overlay else h.get_tensor(k)) for k in keys}
                save_file(shard_tensors, str(dst))
                rewritten_shards.append(item.name)
                replaced_keys.update(overlap)
        elif item.is_file():
            if use_symlink:
                dst.symlink_to(item.resolve())
            else:
                shutil.copy2(item, dst)

    missing = sorted(set(overlay.keys()) - replaced_keys)
    if missing:
        raise KeyError(f"Overlay keys not found in base checkpoint shards: {missing}")
    return {
        "patched_dir": str(out_dir),
        "linked_shards": linked_shards,
        "rewritten_shards": rewritten_shards,
        "replaced_tensors": len(replaced_keys),
    }


def export_mtp_lora_svd(
    base_model_dir: str | Path,
    overlay: dict[str, torch.Tensor],
    lora_out_dir: str | Path,
    rank: int = 128,
) -> dict[str, Any]:
    """Factor `W_trained - W_base` via truncated SVD into a PEFT LoRA adapter."""
    base_dir = Path(base_model_dir)
    out_dir = Path(lora_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_weights: dict[str, torch.Tensor] = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as h:
            for k in MTP_LORA_WEIGHT_KEYS:
                if k in h.keys():
                    base_weights[k] = h.get_tensor(k)

    lora_tensors: dict[str, torch.Tensor] = {}
    target_modules: list[str] = []
    max_rel_err = 0.0
    for wkey in MTP_LORA_WEIGHT_KEYS:
        if wkey not in overlay or wkey not in base_weights:
            continue
        delta = overlay[wkey].float() - base_weights[wkey].float()
        norm_delta = float(delta.norm().item())
        if norm_delta == 0.0:
            continue
        r = min(rank, delta.shape[0], delta.shape[1])
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        sqrt_s = s[:r].sqrt()
        lora_b = (u[:, :r] * sqrt_s.unsqueeze(0)).to(torch.bfloat16).contiguous()
        lora_a = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(torch.bfloat16).contiguous()
        recon = lora_b.float() @ lora_a.float()
        rel_err = float((delta - recon).norm().item() / max(norm_delta, 1e-12))
        max_rel_err = max(max_rel_err, rel_err)

        mod = wkey[: -len(".weight")]
        lora_tensors[f"base_model.model.{mod}.lora_A.weight"] = lora_a
        lora_tensors[f"base_model.model.{mod}.lora_B.weight"] = lora_b
        target_modules.append(mod)

    save_file(lora_tensors, str(out_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": target_modules,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    return {
        "lora_dir": str(out_dir),
        "rank": rank,
        "num_matrices": len(target_modules),
        "max_relative_svd_error": max_rel_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--trained-ckpt", type=Path, required=True)
    parser.add_argument("--overlay-out", type=Path, required=True, help="Output path for standalone ~151 MiB .safetensors overlay")
    parser.add_argument("--patched-dir", type=Path, default=None, help="Optional drop-in patched Extensa checkpoint dir")
    parser.add_argument("--symlink", action="store_true", help="Use symlinks instead of hardlinks in --patched-dir")
    parser.add_argument("--lora-out", type=Path, default=None, help="Optional PEFT LoRA output dir (SVD projection)")
    parser.add_argument("--lora-rank", type=int, default=128)
    args = parser.parse_args()

    params = json.loads((args.base_model_dir / "params.json").read_text(encoding="utf-8"))
    has_qscales = "quantization" in params
    raw_mtp = extract_mtp_state_from_checkpoint(args.trained_ckpt)
    overlay = build_mtp_overlay_tensors(raw_mtp, has_checkpoint_qscales=has_qscales)

    args.overlay_out.parent.mkdir(parents=True, exist_ok=True)
    save_file(overlay, str(args.overlay_out))
    total_mib = sum(t.numel() * t.element_size() for t in overlay.values()) / (1024 * 1024)
    report: dict[str, Any] = {
        "overlay_out": str(args.overlay_out),
        "overlay_tensors": len(overlay),
        "overlay_mib": round(total_mib, 2),
        "recomputed_qscales": sum(1 for k in overlay if k.endswith(".qscale_weight")),
    }
    if args.patched_dir is not None:
        report["patched"] = export_patched_checkpoint_dir(args.base_model_dir, overlay, args.patched_dir, args.symlink)
    if args.lora_out is not None:
        report["lora"] = export_mtp_lora_svd(args.base_model_dir, overlay, args.lora_out, rank=args.lora_rank)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
