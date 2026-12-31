#!/usr/bin/env python3
"""Create a <2-min hardlinked BF16 dense-merged Mistral 5 checkpoint overlay for vLLM rollouts.

Merges an exported Extensa LoRA adapter (152 lossless BF16 dense matrices; 0 GDP,
0 routed MXFP4 experts) into a new checkpoint directory where:
  - Every untouched shard (including the 44.6 GiB of packed MXFP4 routed expert shards)
    and metadata file (params.json, tekken.json, etc.) is ZERO-COPY hardlinked (`os.link`).
  - Only shards containing at least one targeted dense weight are rewritten, with
    exact FP32 LoRA merge (`W_new = bf16(W_base + (alpha/r) * B @ A)`) AND freshly
    recomputed 1x32 UE8M0 `qscale_weight` siblings (matching Extensa's
    `src/core/kit/lora_merger.cpp:fresh_ue8m0_scale`) so vLLM never clips merged
    weights against stale checkpoint scales.
  - Uses PyTorch (GPU/CPU) when available for <30s H200 speed, with a pure-stdlib
    IEEE BF16/F32 fallback so offline CPU verification & unit tests need zero pip deps.

Strictly forbids modifying any routed MXFP4 expert tensor (`.experts.`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import export_unsloth_lora_to_extensa as exporter  # noqa: E402

E4M3_MAX = 448.0
GDP_PROJECTIONS = ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta")
DEFAULT_GDP_SPEC = {
    "n_qk_heads": 24,
    "n_v_heads": 24,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "num_householder": 3,
}


def _load_gdp_row_sizes(base_model_dir: Path) -> tuple[int, int, int, int, int, int]:
    """Derive GDP projection row counts matching `src/models/mistral5/lora.cpp:expand_fused`."""
    gdp: dict[str, Any] = dict(DEFAULT_GDP_SPEC)
    params_path = base_model_dir / "params.json"
    if params_path.is_file():
        params = json.loads(params_path.read_text(encoding="utf-8"))
        if isinstance(params.get("gdp"), dict):
            gdp.update(params["gdp"])
    n_qk = int(gdp["n_qk_heads"])
    n_v = int(gdp.get("n_v_heads", n_qk))
    qk_d = int(gdp["qk_head_dim"])
    v_d = int(gdp["v_head_dim"])
    h = int(gdp["num_householder"])
    return (
        n_qk * qk_d,        # wq
        n_qk * h * qk_d,    # wk
        n_v * h * v_d,      # wv
        n_v * v_d,          # wo_gate
        n_qk,               # w_decay
        n_qk * h,           # w_beta
    )


def _expand_fused_gdp_pairs(
    pairs: dict[str, dict[str, Any]],
    available_base_weights: set[str],
    gdp_sizes: tuple[int, int, int, int, int, int],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Expand fused `layers.N.attention.{in_proj,wqkv}` LoRA pairs into separate base projections.

    Mirrors `Mistral5LoraPolicy::expand_fused` (`src/models/mistral5/lora.cpp:89-123`).
    Note: `gdp_parity_gate.Plan.save()` already un-permuted Branch C K/V rows back into
    checkpoint order and stripped zero decay/beta rows (`b_rows == sum(gdp_sizes[:4])`).
    """
    first_three = sum(gdp_sizes[:3])
    first_four = sum(gdp_sizes[:4])
    all_six = sum(gdp_sizes)
    expanded: dict[str, dict[str, Any]] = {}
    expanded_fused_count = 0

    for wname, pair in pairs.items():
        is_fused = wname.endswith(".attention.in_proj.weight") or wname.endswith(".attention.wqkv.weight")
        if not is_fused or wname in available_base_weights:
            if wname in expanded:
                raise ValueError(f"Duplicate/colliding target weight {wname!r}")
            expanded[wname] = pair
            continue

        b_rows = int(pair["B"][1]["shape"][0])
        if b_rows == all_six:
            n_sections = 6
        elif b_rows == first_four:
            n_sections = 4
        elif b_rows == first_three:
            n_sections = 3
        else:
            raise ValueError(
                f"Fused GDP LoRA {wname!r} B has {b_rows} rows; expected "
                f"{first_three}, {first_four}, or {all_six}"
            )

        mod_no_w = wname[: -len(".weight")]
        prefix = mod_no_w.rsplit(".", 1)[0] + "."
        offset = 0
        for sec_idx in range(n_sections):
            sec_rows = gdp_sizes[sec_idx]
            target_wname = f"{prefix}{GDP_PROJECTIONS[sec_idx]}.weight"
            if target_wname in expanded or target_wname in pairs:
                raise ValueError(f"Fused GDP expansion collides with explicit adapter target {target_wname!r}")
            sec_pair = dict(pair)
            sec_pair["b_row_offset"] = offset
            sec_pair["b_row_count"] = sec_rows
            expanded[target_wname] = sec_pair
            offset += sec_rows
        expanded_fused_count += 1

    return expanded, expanded_fused_count


def fresh_ue8m0_scale_scalar(amax: float) -> float:
    """Exact Python mirror of src/core/kit/lora_merger.cpp:fresh_ue8m0_scale."""
    if not (amax > 0.0):
        return 1.0
    ratio = max(amax / E4M3_MAX, 1e-30)
    bits = struct.unpack("<I", struct.pack("<f", ratio))[0]
    exponent = max(1, min(253, (bits + 0x007FFFFF) >> 23))
    return struct.unpack("<f", struct.pack("<I", exponent << 23))[0]


def _bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    u32s = [u << 16 for u in u16s]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *u32s)))


def _f32_list_to_bf16_bytes(vals: list[float]) -> bytes:
    n = len(vals)
    u32s = struct.unpack(f"<{n}I", struct.pack(f"<{n}f", *vals))
    out = bytearray(n * 2)
    for i, u in enumerate(u32s):
        if (u & 0x7F800000) == 0x7F800000:
            if (u & 0x007FFFFF) != 0:
                u |= 0x00400000
            h = (u >> 16) & 0xFFFF
        else:
            lsb = (u >> 16) & 1
            h = ((u + 0x7FFF + lsb) >> 16) & 0xFFFF
        struct.pack_into("<H", out, i * 2, h)
    return bytes(out)


def _decode_lora_tensor_f32(raw: bytes, dtype: str) -> list[float]:
    if dtype == "F32":
        n = len(raw) // 4
        return list(struct.unpack(f"<{n}f", raw))
    if dtype == "BF16":
        return _bf16_bytes_to_f32_list(raw)
    if dtype == "F16":
        n = len(raw) // 2
        return list(struct.unpack(f"<{n}e", raw))
    raise ValueError(f"Unsupported LoRA dtype: {dtype!r}")


def _merge_tensor_stdlib(
    base_raw: bytes,
    base_dtype: str,
    rows: int,
    cols: int,
    a_raw: bytes,
    a_dtype: str,
    b_raw: bytes,
    b_dtype: str,
    rank: int,
    scale: float,
    need_qscale: bool,
) -> tuple[bytes, bytes | None]:
    if base_dtype != "BF16":
        raise ValueError(f"Expected BF16 dense base weight, got {base_dtype!r}")
    w = _bf16_bytes_to_f32_list(base_raw)
    a = _decode_lora_tensor_f32(a_raw, a_dtype)
    b = _decode_lora_tensor_f32(b_raw, b_dtype)

    merged = [0.0] * (rows * cols)
    for r in range(rows):
        b_off = r * rank
        w_off = r * cols
        for c in range(cols):
            acc = 0.0
            for k in range(rank):
                acc += b[b_off + k] * a[k * cols + c]
            val = w[w_off + c] + scale * acc
            if not math.isfinite(val):
                raise ValueError(f"Non-finite merged value at ({r},{c})")
            merged[w_off + c] = val

    out_bf16 = _f32_list_to_bf16_bytes(merged)
    out_qscale: bytes | None = None
    if need_qscale:
        if cols % 32 != 0:
            raise ValueError(f"qscale_weight requires cols % 32 == 0, got cols={cols}")
        blocks_per_row = cols // 32
        scales: list[float] = []
        for blk in range(rows * blocks_per_row):
            off = blk * 32
            amax = max(abs(merged[off + j]) for j in range(32))
            scales.append(fresh_ue8m0_scale_scalar(amax))
        out_qscale = struct.pack(f"<{len(scales)}f", *scales)
    return out_bf16, out_qscale


def _merge_tensor_torch(
    base_raw: bytes,
    base_dtype: str,
    rows: int,
    cols: int,
    a_raw: bytes,
    a_dtype: str,
    b_raw: bytes,
    b_dtype: str,
    rank: int,
    scale: float,
    need_qscale: bool,
) -> tuple[bytes, bytes | None]:
    import torch  # type: ignore[import-not-found]

    if base_dtype != "BF16":
        raise ValueError(f"Expected BF16 dense base weight, got {base_dtype!r}")
    dt_map = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    w = torch.frombuffer(bytearray(base_raw), dtype=torch.bfloat16).reshape(rows, cols).to(device=device, dtype=torch.float32)
    a = torch.frombuffer(bytearray(a_raw), dtype=dt_map[a_dtype]).reshape(rank, cols).to(device=device, dtype=torch.float32)
    b = torch.frombuffer(bytearray(b_raw), dtype=dt_map[b_dtype]).reshape(rows, rank).to(device=device, dtype=torch.float32)

    merged = w + (scale * (b @ a))
    if not torch.isfinite(merged).all():
        raise ValueError("Non-finite value produced during torch LoRA merge")
    out_bf16 = bytes(merged.to(dtype=torch.bfloat16).cpu().contiguous().view(torch.uint8).numpy().tobytes())

    out_qscale: bytes | None = None
    if need_qscale:
        if cols % 32 != 0:
            raise ValueError(f"qscale_weight requires cols % 32 == 0, got cols={cols}")
        amax = merged.abs().reshape(rows, cols // 32, 32).amax(dim=-1)
        ratio = torch.clamp(amax / E4M3_MAX, min=1e-30)
        bits = ratio.view(torch.int32)
        exp = torch.clamp((bits + 0x007FFFFF) >> 23, min=1, max=253)
        scales = (exp << 23).view(torch.float32)
        scales = torch.where(amax > 0.0, scales, torch.ones_like(scales))
        out_qscale = bytes(scales.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return out_bf16, out_qscale


def _load_extensa_adapter_pairs(adapter_dir: Path) -> tuple[dict[str, dict[str, Any]], float]:
    """Load an Extensa checkpoint-indexed adapter and return weight_name -> pair info."""
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r_def = int(cfg["r"])
    alpha_def = float(cfg["lora_alpha"])
    use_rslora = bool(cfg.get("use_rslora", False))
    rank_pat = cfg.get("rank_pattern") or {}
    alpha_pat = cfg.get("alpha_pattern") or {}

    raw_tensors, _ = exporter.load_safetensors_directory(adapter_dir)
    pairs: dict[str, dict[str, Any]] = {}
    for k, (sf_path, meta, data_start) in raw_tensors.items():
        if k.endswith(".lora_A.weight"):
            ab = "A"
            mod = k[: -len(".lora_A.weight")]
        elif k.endswith(".lora_B.weight"):
            ab = "B"
            mod = k[: -len(".lora_B.weight")]
        else:
            raise ValueError(f"Unexpected LoRA key: {k!r}")
        stripped = exporter.strip_module_prefixes(mod)
        if exporter.is_routed_expert_name(stripped):
            raise ValueError(f"Routed MXFP4 expert LoRA forbidden in dense overlay merge: {k!r}")
        # Map any mlp.latent_* alias to canonical checkpoint weight name
        if stripped.endswith(".mlp.latent_down_proj"):
            stripped = stripped[: -len(".mlp.latent_down_proj")] + ".routed_expert_down_proj"
        elif stripped.endswith(".mlp.latent_up_proj"):
            stripped = stripped[: -len(".mlp.latent_up_proj")] + ".routed_expert_up_proj"
        wname = f"{stripped}.weight"
        pairs.setdefault(wname, {})[ab] = (sf_path, meta, data_start)

    for wname, pair in pairs.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {wname!r}")
        r_a = int(pair["A"][1]["shape"][0])
        r_b = int(pair["B"][1]["shape"][1])
        if r_a != r_b:
            raise ValueError(f"Rank mismatch for {wname!r}: {r_a} vs {r_b}")
        mod_no_w = wname[: -len(".weight")]
        alpha = float(alpha_pat.get(mod_no_w, alpha_def))
        denom = math.sqrt(r_a) if use_rslora else float(r_a)
        pair["rank"] = r_a
        pair["scale"] = alpha / denom
        if mod_no_w in rank_pat and int(rank_pat[mod_no_w]) != r_a:
            raise ValueError(f"rank_pattern mismatch for {wname!r}")
    return pairs, alpha_def / (math.sqrt(r_def) if use_rslora else float(r_def))


def create_merged_dense_overlay(
    base_model_dir: Path,
    adapter_dir: Path,
    out_dir: Path,
    *,
    lora_scale: float = 1.0,
    force_stdlib: bool = False,
) -> dict[str, Any]:
    """Create a hardlinked checkpoint overlay with LoRA merged into dense BF16 weights only."""
    if not math.isfinite(lora_scale) or lora_scale < 0.0:
        raise ValueError(f"lora_scale must be finite and >= 0.0, got {lora_scale}")
    t0 = time.monotonic()
    pairs, _ = _load_extensa_adapter_pairs(adapter_dir)
    if not pairs:
        raise ValueError("Adapter contains 0 LoRA pairs")

    use_torch = False
    if not force_stdlib:
        try:
            import torch  # noqa: F401
            use_torch = True
        except ImportError:
            use_torch = False
    merge_fn = _merge_tensor_torch if use_torch else _merge_tensor_stdlib

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hardlink all non-safetensors metadata/tokenizer/config files cleanly.
    hardlinked_files = 0
    rewritten_shards = 0
    hardlinked_shards = 0
    merged_weights: set[str] = set()
    recomputed_qscales: list[str] = []

    safetensors_files = sorted(base_model_dir.glob("*.safetensors"))
    if not safetensors_files:
        raise FileNotFoundError(f"No .safetensors shards found in {base_model_dir}")

    shard_headers: list[tuple[Path, dict[str, Any], int]] = []
    available_base_weights: set[str] = set()
    for shard in safetensors_files:
        hdr, data_start = exporter.read_safetensors_header(shard)
        shard_headers.append((shard, hdr, data_start))
        for k in hdr:
            if k != "__metadata__":
                available_base_weights.add(k)

    gdp_sizes = _load_gdp_row_sizes(base_model_dir)
    pairs, expanded_fused_targets = _expand_fused_gdp_pairs(pairs, available_base_weights, gdp_sizes)

    for item in sorted(base_model_dir.iterdir()):
        if item.suffix == ".safetensors" or not item.is_file():
            continue
        dst = out_dir / item.name
        try:
            os.link(item, dst)
        except OSError:
            shutil.copy2(item, dst)
        hardlinked_files += 1

    # Read adapter tensor bytes on demand with cached open handles.
    adapter_handles: dict[Path, Any] = {}
    try:
        def read_adapter_bytes(
            spec: tuple[Path, dict[str, Any], int],
            *,
            row_offset: int | None = None,
            row_count: int | None = None,
        ) -> bytes:
            sf_p, meta, d_start = spec
            fh = adapter_handles.get(sf_p)
            if fh is None:
                fh = open(sf_p, "rb")
                adapter_handles[sf_p] = fh
            off0, off1 = meta["data_offsets"]
            if row_offset is not None and row_count is not None:
                dtype = meta["dtype"]
                elem_bytes = exporter.DTYPE_BYTES.get(dtype)
                if elem_bytes is None:
                    raise ValueError(f"Unsupported LoRA dtype for row slice: {dtype!r}")
                cols_b = int(meta["shape"][1])
                row_bytes = cols_b * elem_bytes
                slice_start = off0 + row_offset * row_bytes
                slice_len = row_count * row_bytes
                if slice_start + slice_len > off1:
                    raise ValueError(
                        f"Row slice [{row_offset}:{row_offset + row_count}] exceeds tensor bounds"
                    )
                fh.seek(d_start + slice_start)
                return fh.read(slice_len)
            fh.seek(d_start + off0)
            return fh.read(off1 - off0)

        for shard, hdr, data_start in shard_headers:
            tensor_keys = [k for k in hdr if k != "__metadata__"]
            shard_targets = [k for k in tensor_keys if k in pairs]

            if not shard_targets:
                # Zero-copy hardlink for untouched shards (e.g. packed MXFP4 routed experts)!
                dst = out_dir / shard.name
                try:
                    os.link(shard, dst)
                except OSError:
                    shutil.copy2(shard, dst)
                hardlinked_shards += 1
                continue

            # Rewrite only shards containing targeted dense BF16 weights.
            rewritten_shards += 1
            shard_meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else None
            new_qscales: dict[str, bytes] = {}
            out_entries: list[tuple[str, str, list[int], bytes]] = []

            with open(shard, "rb") as sf_in:
                # First merge targeted weights and capture freshly recomputed qscale_weights.
                merged_map: dict[str, bytes] = {}
                for wname in sorted(shard_targets):
                    if exporter.is_routed_expert_name(wname):
                        raise ValueError(f"Refusing to modify routed expert tensor: {wname!r}")
                    wmeta = hdr[wname]
                    rows, cols = int(wmeta["shape"][0]), int(wmeta["shape"][1])
                    off0, off1 = wmeta["data_offsets"]
                    sf_in.seek(data_start + off0)
                    base_raw = sf_in.read(off1 - off0)

                    pair = pairs[wname]
                    a_meta = pair["A"][1]
                    b_meta = pair["B"][1]
                    b_row_offset = pair.get("b_row_offset")
                    b_row_count = pair.get("b_row_count")
                    eff_b_rows = int(b_row_count) if b_row_count is not None else int(b_meta["shape"][0])
                    if int(a_meta["shape"][1]) != cols or eff_b_rows != rows:
                        raise ValueError(
                            f"Shape mismatch merging {wname!r}: base [{rows},{cols}], "
                            f"A={a_meta['shape']}, B_rows={eff_b_rows}"
                        )
                    qname = wname[: -len(".weight")] + ".qscale_weight"
                    has_qscale = qname in hdr
                    out_bf16, out_qs = merge_fn(
                        base_raw,
                        wmeta["dtype"],
                        rows,
                        cols,
                        read_adapter_bytes(pair["A"]),
                        a_meta["dtype"],
                        read_adapter_bytes(pair["B"], row_offset=b_row_offset, row_count=b_row_count),
                        b_meta["dtype"],
                        int(pair["rank"]),
                        float(pair["scale"]) * float(lora_scale),
                        has_qscale,
                    )
                    merged_map[wname] = out_bf16
                    merged_weights.add(wname)
                    if has_qscale and out_qs is not None:
                        new_qscales[qname] = out_qs
                        recomputed_qscales.append(qname)

                for k in sorted(tensor_keys):
                    tmeta = hdr[k]
                    if k in merged_map:
                        raw = merged_map[k]
                    elif k in new_qscales:
                        raw = new_qscales[k]
                    else:
                        off0, off1 = tmeta["data_offsets"]
                        sf_in.seek(data_start + off0)
                        raw = sf_in.read(off1 - off0)
                    out_entries.append((k, tmeta["dtype"], list(tmeta["shape"]), raw))

            exporter.write_safetensors_deterministic(out_dir / shard.name, out_entries, metadata=shard_meta)
    finally:
        for fh in adapter_handles.values():
            fh.close()

    unapplied = sorted(set(pairs) - merged_weights)
    if unapplied:
        raise ValueError(
            f"Overlay merge left {len(unapplied)}/{len(pairs)} adapter targets unapplied "
            f"(first 5: {unapplied[:5]})"
        )

    return {
        "backend": "torch" if use_torch else "stdlib",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "lora_scale": lora_scale,
        "merged_targets": len(merged_weights),
        "expected_targets": len(pairs),
        "expanded_fused_targets": expanded_fused_targets,
        "recomputed_qscales": len(recomputed_qscales),
        "hardlinked_shards": hardlinked_shards,
        "rewritten_shards": rewritten_shards,
        "hardlinked_metadata_files": hardlinked_files,
        "routed_experts_modified": 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build a hardlinked Mistral 5 dense-merged BF16 overlay for fast vLLM rollouts."
    )
    ap.add_argument("--base-model-dir", type=Path, required=True, help="Base Mistral 5 checkpoint directory")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Exported Extensa LoRA adapter directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output merged overlay checkpoint directory")
    ap.add_argument("--lora-scale", type=float, default=1.0, help="Additional scalar multiplier on LoRA delta (default: 1.0)")
    ap.add_argument("--force-stdlib", action="store_true", help="Force pure-stdlib merge (offline test mode)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary")
    args = ap.parse_args(argv)

    summary = create_merged_dense_overlay(
        args.base_model_dir,
        args.adapter_dir,
        args.out_dir,
        lora_scale=args.lora_scale,
        force_stdlib=args.force_stdlib,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"[OVERLAY PASS] merged={summary['merged_targets']}/{summary['expected_targets']} "
            f"qscales={summary['recomputed_qscales']} hardlinked_shards={summary['hardlinked_shards']} "
            f"rewritten_shards={summary['rewritten_shards']} routed_modified=0 "
            f"backend={summary['backend']} ({summary['elapsed_s']}s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
