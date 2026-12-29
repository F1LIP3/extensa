#!/usr/bin/env python3
"""Zero-LoRA identity check for Mistral 5 in Extensa (stdlib-only).

Generates a valid PEFT LoRA adapter (B = 0, A = non-zero) targeting Mistral 5's
non-GDP dense projections (DSA attention, MoE latent bottlenecks, shared experts,
and dense FFNs), runs `extensa dump-logits` with and without `--lora`, and verifies:
  1. The `[m5] lora=...` startup banner prints with skipped_experts=0 and full merge count.
  2. Base and zero-LoRA logits are byte-identical (max_abs == 0.0) under deterministic prefill.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], bytes]]) -> None:
    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (shape, raw) in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def build_zero_lora(out_dir: Path, rank: int = 64, alpha: int = 128) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Representative subset covering every non-GDP mergeable format in NemoChonk Nano:
    #   - Dense FFN Q6 (layer 1 w1/w2 — block 0 ffn_checkpoint_index=1)
    #   - DSA Q6 (layer 5 wq/wk/wv/wo — block 3 mixer_checkpoint_index=5)
    #   - MoE latent down (Q6) + up (MxFp8 -> exact BF16) (layer 5 — sublayer 6 folded via shortcut_moe_pos1)
    #   - MoE shared experts Q6 (layer 5 w1/w2 — block 3 ffn_checkpoint_index=5)
    targets = [
        ("layers.1.ffn.ffn.w1", 12288, 3072),
        ("layers.1.ffn.ffn.w2", 3072, 12288),
        ("layers.5.attention.wq", 4096, 3072),
        ("layers.5.attention.wk", 256, 3072),
        ("layers.5.attention.wv", 256, 3072),
        ("layers.5.attention.wo", 3072, 4096),
        ("layers.5.routed_expert_down_proj", 768, 3072),
        ("layers.5.routed_expert_up_proj", 3072, 768),
        ("layers.5.shared_experts.w1", 4096, 3072),
        ("layers.5.shared_experts.w2", 3072, 4096),
    ]
    bf16_one = struct.pack("<H", 0x3F80)  # 1.0 in BF16
    bf16_zero = b"\x00\x00"
    tensors: dict[str, tuple[list[int], bytes]] = {}
    for mod, out_f, in_f in targets:
        tensors[f"base_model.model.{mod}.lora_A.weight"] = ([rank, in_f], bf16_one * (rank * in_f))
        tensors[f"base_model.model.{mod}.lora_B.weight"] = ([out_f, rank], bf16_zero * (out_f * rank))

    write_safetensors(out_dir / "adapter_model.safetensors", tensors)
    cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted({m.split(".")[-1] for m, _, _ in targets}),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return len(targets)


def run_dump(extensa_bin: str, model: str, prompt: str, out_f32: Path, lora_dir: Path | None) -> str:
    cmd = [
        extensa_bin, "dump-logits", model,
        "--prompt", prompt,
        "--out", str(out_f32),
        "--no-mtp",
    ]
    if lora_dir is not None:
        cmd += ["--lora", str(lora_dir)]
    env = os.environ.copy()
    env["EXTENSA_DETERMINISTIC_PREFILL"] = "1"
    env.setdefault("CUDA_MODULE_LOADING", "EAGER")
    r = subprocess.run(cmd, env=env, text=True, capture_output=True, check=True)
    return r.stderr


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify zero-LoRA byte-exact merge parity on Mistral 5")
    ap.add_argument("--extensa-bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--prompt", default="Write a concise C++20 function to merge two sorted vectors without duplicates.")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="m5_zero_lora_") as td:
        root = Path(td)
        lora_dir = root / "zero_lora"
        n_targets = build_zero_lora(lora_dir, rank=args.rank, alpha=args.rank * 2)
        base_f32 = root / "base.f32"
        lora_f32 = root / "lora.f32"

        print(f"Generated zero-LoRA ({n_targets} targets, r={args.rank}) -> {lora_dir}", flush=True)
        run_dump(args.extensa_bin, args.model, args.prompt, base_f32, None)
        stderr = run_dump(args.extensa_bin, args.model, args.prompt, lora_f32, lora_dir)

        banner = [ln for ln in stderr.splitlines() if "[m5] lora=" in ln]
        if not banner:
            raise SystemExit(f"FAIL: missing [m5] lora=... startup banner!\nstderr:\n{stderr}")
        print(f"Banner: {banner[0]}", flush=True)
        expected_merged = f"merged={n_targets}/{n_targets} skipped_experts=0"
        if expected_merged not in banner[0]:
            raise SystemExit(f"FAIL: expected {expected_merged!r} in banner: {banner[0]}")

        b_raw = base_f32.read_bytes()
        l_raw = lora_f32.read_bytes()
        if len(b_raw) != len(l_raw):
            raise SystemExit(f"FAIL: logit byte size mismatch {len(b_raw)} vs {len(l_raw)}")
        if b_raw == l_raw:
            print(f"PASS: zero-LoRA logits are 100% BYTE-IDENTICAL to base ({len(b_raw)} bytes)!")
            return

        # Compute max_abs if any bit differs
        n_floats = len(b_raw) // 4
        b_vals = struct.unpack(f"<{n_floats}f", b_raw)
        l_vals = struct.unpack(f"<{n_floats}f", l_raw)
        max_abs = max(abs(x - y) for x, y in zip(b_vals, l_vals))
        n_diff = sum(x != y for x, y in zip(b_vals, l_vals))
        raise SystemExit(f"FAIL: zero-LoRA logits differed! n_diff={n_diff}/{n_floats}, max_abs={max_abs:.6e}")


if __name__ == "__main__":
    main()
