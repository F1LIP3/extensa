#!/usr/bin/env python3
"""Deterministic Unsloth -> Extensa LoRA adapter exporter for Mistral 5 (NemoChonk).

Remaps Unsloth's folded block indices (model.layers.0..39 on NemoChonk Nano) to
Extensa's checkpoint layer IDs (44 distinct IDs: 0,1,2,3,4,5,7,...,71 matching
src/models/mistral5/config.cpp:build_topology) and canonicalizes Unsloth module
names (self_attn.{q,k,v,o}_proj, mlp.latent_{down,up}_proj,
mlp.shared_experts.{up,down}_proj, mlp.{up,down}_proj) for zero-overhead on-load
merging in Extensa.

Lossless BF16 dense LoRA surface on NemoChonk Nano (0 GDP, 0 routed MXFP4 experts):
  - 8 DSA attention blocks x 4 projections (wq, wk, wv, wo)          =  32 matrices
  - 28 MoE latent bottlenecks x 2 (routed_expert_{down,up}_proj)     =  56 matrices
  - 28 MoE shared experts x 2 (shared_experts.{w1,w2})               =  56 matrices
  - 4 dense FFNs x 2 (ffn.ffn.{w1,w2})                               =   8 matrices
  TOTAL = 152 target matrices (304 lora_A/lora_B tensors)
        = 58,064,896 params @ r=64 (110.75 MiB BF16)
        = 116,129,792 params @ r=128 (221.50 MiB BF16)

Pure Python stdlib (zero third-party dependencies). Byte-for-byte deterministic.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

# Canonical NemoChonk Nano (95B-A7B) defaults copied from tests/cpu/test_mistral5_config_weights.cpp.
NANO_DEFAULT_PARAMS: dict[str, Any] = {
    "dim": 3072,
    "hidden_dim": 12288,
    "n_layers": 72,
    "n_heads": 16,
    "n_kv_heads": 1,
    "head_dim": 256,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "moe": {
        "num_experts": 512,
        "expert_latent_dim": 768,
        "expert_hidden_dim": 4096,
        "shortcut_moe_pos1": True,
    },
    "mtp": {
        "n_layers": 1,
        "is_moe": True,
    },
}

DTYPE_BYTES: dict[str, int] = {
    "F32": 4,
    "BF16": 2,
    "F16": 2,
}

_STRIP_PREFIXES = (
    "base_model.model.",
    "base_model.",
    "module.",
    "model.",
)

_ATTN_MAP = {
    "self_attn.q_proj": "attention.wq",
    "self_attn.k_proj": "attention.wk",
    "self_attn.v_proj": "attention.wv",
    "self_attn.o_proj": "attention.wo",
    "self_attention.q_proj": "attention.wq",
    "self_attention.k_proj": "attention.wk",
    "self_attention.v_proj": "attention.wv",
    "self_attention.o_proj": "attention.wo",
    "self_attention.linear_proj": "attention.wo",
    "attention.q_proj": "attention.wq",
    "attention.k_proj": "attention.wk",
    "attention.v_proj": "attention.wv",
    "attention.o_proj": "attention.wo",
    "attention.linear_proj": "attention.wo",
    "attention.dense": "attention.wo",
    "attention.wq": "attention.wq",
    "attention.wk": "attention.wk",
    "attention.wv": "attention.wv",
    "attention.wo": "attention.wo",
}

_DENSE_FFN_MAP = {
    "mlp.up_proj": "ffn.ffn.w1",
    "mlp.down_proj": "ffn.ffn.w2",
    "mlp.linear_fc1": "ffn.ffn.w1",
    "mlp.linear_fc2": "ffn.ffn.w2",
    "mlp.ffn.ffn.w1": "ffn.ffn.w1",
    "mlp.ffn.ffn.w2": "ffn.ffn.w2",
    "ffn.ffn.w1": "ffn.ffn.w1",
    "ffn.ffn.w2": "ffn.ffn.w2",
}

_MOE_LATENT_MAP = {
    "mlp.latent_down_proj": "routed_expert_down_proj",
    "mlp.latent_up_proj": "routed_expert_up_proj",
    "latent_down_proj": "routed_expert_down_proj",
    "latent_up_proj": "routed_expert_up_proj",
    "mlp.routed_expert_down_proj": "routed_expert_down_proj",
    "mlp.routed_expert_up_proj": "routed_expert_up_proj",
    "mlp.routed_expert.down_proj": "routed_expert_down_proj",
    "mlp.routed_expert.up_proj": "routed_expert_up_proj",
    "mlp.routed_experts.down_proj": "routed_expert_down_proj",
    "mlp.routed_experts.up_proj": "routed_expert_up_proj",
    "routed_expert_down_proj": "routed_expert_down_proj",
    "routed_expert_up_proj": "routed_expert_up_proj",
}

_MOE_SHARED_MAP = {
    "mlp.shared_experts.up_proj": "shared_experts.w1",
    "mlp.shared_experts.down_proj": "shared_experts.w2",
    "mlp.shared_expert.up_proj": "shared_experts.w1",
    "mlp.shared_expert.down_proj": "shared_experts.w2",
    "mlp.shared_experts.linear_fc1": "shared_experts.w1",
    "mlp.shared_experts.linear_fc2": "shared_experts.w2",
    "mlp.shared_expert.linear_fc1": "shared_experts.w1",
    "mlp.shared_expert.linear_fc2": "shared_experts.w2",
    "mlp.shared_experts.w1": "shared_experts.w1",
    "mlp.shared_experts.w2": "shared_experts.w2",
    "shared_experts.w1": "shared_experts.w1",
    "shared_experts.w2": "shared_experts.w2",
}

_LORA_KEY_RE = re.compile(r"^(?P<mod>.+?)\.lora_(?P<ab>[AB])(?:\.[^.]+)?\.weight$")
_LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


@dataclasses.dataclass(frozen=True)
class BlockDescriptor:
    block_idx: int
    mixer: str  # "gdp" or "dsa"
    mixer_checkpoint_index: int
    ffn: str = "none"  # "none", "dense", or "moe"
    ffn_checkpoint_index: int | None = None
    gdp_index: int | None = None
    dsa_index: int | None = None
    dense_index: int | None = None
    moe_index: int | None = None


@dataclasses.dataclass(frozen=True)
class TargetSpec:
    canonical_module: str
    out_features: int
    in_features: int
    surface: str  # "dsa", "moe_latent", "shared_expert", "dense_ffn", "mtp"
    block_idx: int | None
    checkpoint_index: int | None


def load_params(params_path: Path | None = None, model_dir: Path | None = None) -> dict[str, Any]:
    if params_path is not None:
        return json.loads(params_path.read_text(encoding="utf-8"))
    if model_dir is not None:
        candidate = model_dir / "params.json"
        if not candidate.is_file():
            raise FileNotFoundError(f"params.json not found in model_dir: {candidate}")
        return json.loads(candidate.read_text(encoding="utf-8"))
    return json.loads(json.dumps(NANO_DEFAULT_PARAMS))


def build_topology(params: dict[str, Any]) -> list[BlockDescriptor]:
    """Mirror src/models/mistral5/config.cpp:build_topology exactly."""
    pat = str(params["hybrid_layer_pattern"])
    n_layers = int(params["n_layers"])
    if len(pat) != n_layers:
        raise ValueError(f"hybrid_layer_pattern length {len(pat)} != n_layers {n_layers}")
    if not params.get("moe", {}).get("shortcut_moe_pos1", True):
        raise ValueError("Only shortcut_moe_pos1=true Mistral 5 checkpoints are supported")

    raw_blocks: list[dict[str, Any]] = []
    n_gdp = n_dsa = n_dense = n_moe = 0
    for i, ch in enumerate(pat):
        if ch in ("M", "*"):
            b: dict[str, Any] = {
                "block_idx": len(raw_blocks),
                "mixer": "gdp" if ch == "M" else "dsa",
                "mixer_checkpoint_index": i,
                "ffn": "none",
                "ffn_checkpoint_index": None,
                "gdp_index": None,
                "dsa_index": None,
                "dense_index": None,
                "moe_index": None,
            }
            if ch == "M":
                b["gdp_index"] = n_gdp
                n_gdp += 1
            else:
                b["dsa_index"] = n_dsa
                n_dsa += 1
            raw_blocks.append(b)
        elif ch in ("-", "E"):
            if not raw_blocks or raw_blocks[-1]["ffn"] != "none":
                raise ValueError(f"hybrid_layer_pattern[{i}]={ch!r}: no preceding mixer to fold into")
            b = raw_blocks[-1]
            if ch == "-":
                b["ffn"] = "dense"
                b["ffn_checkpoint_index"] = i
                b["dense_index"] = n_dense
                n_dense += 1
            else:
                b["ffn"] = "moe"
                b["ffn_checkpoint_index"] = b["mixer_checkpoint_index"]  # shortcut_moe_pos1
                b["moe_index"] = n_moe
                n_moe += 1
        else:
            raise ValueError(f"hybrid_layer_pattern[{i}]={ch!r}: unknown sublayer kind")

    return [BlockDescriptor(**b) for b in raw_blocks]


def distinct_checkpoint_layer_ids(blocks: list[BlockDescriptor]) -> list[int]:
    ids: set[int] = set()
    for b in blocks:
        ids.add(b.mixer_checkpoint_index)
        if b.ffn_checkpoint_index is not None:
            ids.add(b.ffn_checkpoint_index)
    return sorted(ids)


def expected_lossless_dense_targets(
    params: dict[str, Any],
    blocks: list[BlockDescriptor] | None = None,
    *,
    include_mtp: bool = False,
) -> dict[str, TargetSpec]:
    """Return every lossless BF16 non-GDP dense target matrix in Extensa canonical naming."""
    if blocks is None:
        blocks = build_topology(params)
    dim = int(params["dim"])
    hidden_dim = int(params["hidden_dim"])
    q_out = int(params["n_heads"]) * int(params["head_dim"])
    kv_out = int(params["n_kv_heads"]) * int(params["head_dim"])
    moe = params["moe"]
    latent_dim = int(moe["expert_latent_dim"])
    shared_dim = int(moe["expert_hidden_dim"])

    specs: dict[str, TargetSpec] = {}
    for b in blocks:
        if b.mixer == "dsa":
            ck = b.mixer_checkpoint_index
            for suffix, out_f, in_f in (
                ("attention.wq", q_out, dim),
                ("attention.wk", kv_out, dim),
                ("attention.wv", kv_out, dim),
                ("attention.wo", dim, q_out),
            ):
                mod = f"layers.{ck}.{suffix}"
                specs[mod] = TargetSpec(mod, out_f, in_f, "dsa", b.block_idx, ck)
        if b.ffn == "dense":
            assert b.ffn_checkpoint_index is not None
            ck = b.ffn_checkpoint_index
            for suffix, out_f, in_f in (
                ("ffn.ffn.w1", hidden_dim, dim),
                ("ffn.ffn.w2", dim, hidden_dim),
            ):
                mod = f"layers.{ck}.{suffix}"
                specs[mod] = TargetSpec(mod, out_f, in_f, "dense_ffn", b.block_idx, ck)
        elif b.ffn == "moe":
            assert b.ffn_checkpoint_index is not None
            ck = b.ffn_checkpoint_index
            for suffix, out_f, in_f, surface in (
                ("routed_expert_down_proj", latent_dim, dim, "moe_latent"),
                ("routed_expert_up_proj", dim, latent_dim, "moe_latent"),
                ("shared_experts.w1", shared_dim, dim, "shared_expert"),
                ("shared_experts.w2", dim, shared_dim, "shared_expert"),
            ):
                mod = f"layers.{ck}.{suffix}"
                specs[mod] = TargetSpec(mod, out_f, in_f, surface, b.block_idx, ck)

    if include_mtp:
        n_mtp = int(params.get("mtp", {}).get("n_layers", 0))
        for i in range(n_mtp):
            for suffix, out_f, in_f in (
                ("attention.wq", q_out, dim),
                ("attention.wk", kv_out, dim),
                ("attention.wv", kv_out, dim),
                ("attention.wo", dim, q_out),
                ("routed_expert_down_proj", latent_dim, dim),
                ("routed_expert_up_proj", dim, latent_dim),
                ("shared_experts.w1", shared_dim, dim),
                ("shared_experts.w2", dim, shared_dim),
            ):
                mod = f"mtp_layers.{i}.{suffix}"
                specs[mod] = TargetSpec(mod, out_f, in_f, "mtp", None, i)
        if n_mtp > 0:
            specs["mtp_linear"] = TargetSpec("mtp_linear", dim, 2 * dim, "mtp", None, None)

    return specs


def expected_unsloth_module_names(
    params: dict[str, Any],
    blocks: list[BlockDescriptor] | None = None,
) -> list[tuple[str, TargetSpec]]:
    """Return (unsloth_module_name, canonical_TargetSpec) for every lossless BF16 dense matrix."""
    if blocks is None:
        blocks = build_topology(params)
    targets = expected_lossless_dense_targets(params, blocks, include_mtp=False)
    out: list[tuple[str, TargetSpec]] = []
    for b in blocks:
        if b.mixer == "dsa":
            ck = b.mixer_checkpoint_index
            for u_suf, e_suf in (
                ("self_attn.q_proj", "attention.wq"),
                ("self_attn.k_proj", "attention.wk"),
                ("self_attn.v_proj", "attention.wv"),
                ("self_attn.o_proj", "attention.wo"),
            ):
                out.append((f"model.layers.{b.block_idx}.{u_suf}", targets[f"layers.{ck}.{e_suf}"]))
        if b.ffn == "dense":
            assert b.ffn_checkpoint_index is not None
            ck = b.ffn_checkpoint_index
            for u_suf, e_suf in (
                ("mlp.up_proj", "ffn.ffn.w1"),
                ("mlp.down_proj", "ffn.ffn.w2"),
            ):
                out.append((f"model.layers.{b.block_idx}.{u_suf}", targets[f"layers.{ck}.{e_suf}"]))
        elif b.ffn == "moe":
            assert b.ffn_checkpoint_index is not None
            ck = b.ffn_checkpoint_index
            for u_suf, e_suf in (
                ("mlp.latent_down_proj", "routed_expert_down_proj"),
                ("mlp.latent_up_proj", "routed_expert_up_proj"),
                ("mlp.shared_experts.up_proj", "shared_experts.w1"),
                ("mlp.shared_experts.down_proj", "shared_experts.w2"),
            ):
                out.append((f"model.layers.{b.block_idx}.{u_suf}", targets[f"layers.{ck}.{e_suf}"]))
    return out


def build_unsloth_target_regex(
    params: dict[str, Any] | None = None,
    blocks: list[BlockDescriptor] | None = None,
) -> str:
    """Build the exact PEFT target_modules regex selecting ONLY lossless BF16 dense linears.

    Selects the 8 DSA blocks' self_attn.{q,k,v,o}_proj + all MoE latent/shared + dense FFN
    projections; excludes all 32 GDP recurrent layers and all 14,336 routed MXFP4 experts.
    """
    if blocks is None:
        blocks = build_topology(params if params is not None else NANO_DEFAULT_PARAMS)
    dsa_ids = "|".join(str(b.block_idx) for b in blocks if b.mixer == "dsa")
    moe_ids = "|".join(str(b.block_idx) for b in blocks if b.ffn == "moe")
    dense_ids = "|".join(str(b.block_idx) for b in blocks if b.ffn == "dense")
    parts: list[str] = []
    if dsa_ids:
        parts.append(rf"^(?:model\.)?layers\.({dsa_ids})\.self_attn\.(q|k|v|o)_proj$")
    if moe_ids:
        parts.append(
            rf"^(?:model\.)?layers\.({moe_ids})\.mlp\.(latent_down_proj|latent_up_proj|shared_experts\.(up|down)_proj)$"
        )
    if dense_ids:
        parts.append(rf"^(?:model\.)?layers\.({dense_ids})\.mlp\.(up|down)_proj$")
    return "(" + "|".join(parts) + ")"


def strip_module_prefixes(name: str) -> str:
    if name.endswith(".weight"):
        name = name[: -len(".weight")]
    changed = True
    while changed:
        changed = False
        for p in _STRIP_PREFIXES:
            if name.startswith(p):
                name = name[len(p) :]
                changed = True
    for p in ("language_model.", "decoder."):
        if name.startswith(p):
            name = name[len(p) :]
    return name


def is_routed_expert_name(name: str) -> bool:
    return ".experts." in name or ".mlp.experts" in name or name.endswith(".experts")


def remap_module_name(
    raw_module: str,
    blocks: list[BlockDescriptor],
    *,
    keep_latent_alias: bool = False,
    allow_gdp: bool = False,
    allow_mtp: bool = False,
    already_checkpoint_indexed: bool = False,
) -> tuple[str, str, str]:
    """Remap a raw Unsloth/PEFT module name to Extensa naming.

    Returns (emitted_module, canonical_module, surface).
    emitted_module equals canonical_module unless keep_latent_alias=True (in which case
    MoE latent projections emit layers.<ckpt>.mlp.latent_{down,up}_proj to exercise
    src/models/mistral5/lora.cpp's alias mapping).
    """
    mod = strip_module_prefixes(raw_module)
    if not mod:
        raise ValueError(f"Empty module name after stripping prefixes: {raw_module!r}")
    if is_routed_expert_name(mod):
        raise ValueError(
            f"Routed MXFP4 expert LoRA is forbidden (0 skipped experts policy): {raw_module!r}"
        )

    if mod == "mtp_linear":
        if not allow_mtp:
            raise ValueError(f"MTP target {raw_module!r} requires --allow-mtp")
        return "mtp_linear", "mtp_linear", "mtp"

    m_mtp = _MTP_LAYER_RE.match(mod)
    if m_mtp:
        if not allow_mtp:
            raise ValueError(f"MTP target {raw_module!r} requires --allow-mtp")
        mtp_idx = int(m_mtp.group(1))
        rest = m_mtp.group(2)
        if rest in _ATTN_MAP:
            canon = f"mtp_layers.{mtp_idx}.{_ATTN_MAP[rest]}"
            return canon, canon, "mtp"
        if rest in _MOE_LATENT_MAP:
            canon_leaf = _MOE_LATENT_MAP[rest]
            emit_leaf = (
                "mlp.latent_down_proj" if canon_leaf == "routed_expert_down_proj" else "mlp.latent_up_proj"
            ) if keep_latent_alias else canon_leaf
            return f"mtp_layers.{mtp_idx}.{emit_leaf}", f"mtp_layers.{mtp_idx}.{canon_leaf}", "mtp"
        if rest in _MOE_SHARED_MAP:
            canon = f"mtp_layers.{mtp_idx}.{_MOE_SHARED_MAP[rest]}"
            return canon, canon, "mtp"
        raise ValueError(f"Unsupported MTP LoRA target submodule: {raw_module!r}")

    m = _LAYER_RE.match(mod)
    if not m:
        raise ValueError(f"Unrecognized Mistral 5 LoRA module path: {raw_module!r}")

    src_idx = int(m.group(1))
    rest = m.group(2)

    if already_checkpoint_indexed:
        # Resolve block owning src_idx as either mixer_checkpoint_index or ffn_checkpoint_index.
        block_match: BlockDescriptor | None = None
        for b in blocks:
            if b.mixer_checkpoint_index == src_idx or b.ffn_checkpoint_index == src_idx:
                block_match = b
                break
        if block_match is None:
            raise ValueError(f"Invalid Extensa checkpoint layer index {src_idx} in {raw_module!r}")
        b = block_match
    else:
        if src_idx < 0 or src_idx >= len(blocks):
            raise ValueError(
                f"Folded block index {src_idx} out of range [0, {len(blocks) - 1}] in {raw_module!r} "
                f"(pass --already-checkpoint-indexed if input already uses checkpoint IDs 0..71)"
            )
        b = blocks[src_idx]

    if rest in _ATTN_MAP:
        if b.mixer == "gdp":
            if not allow_gdp:
                raise ValueError(
                    f"GDP attention target forbidden (0 GDP policy): {raw_module!r} "
                    f"(block {b.block_idx} -> layers.{b.mixer_checkpoint_index})"
                )
            surface = "gdp"
        else:
            surface = "dsa"
        ck = b.mixer_checkpoint_index
        if already_checkpoint_indexed and src_idx != ck:
            raise ValueError(
                f"Attention target {raw_module!r} uses layer {src_idx}, expected mixer layer {ck}"
            )
        canon = f"layers.{ck}.{_ATTN_MAP[rest]}"
        return canon, canon, surface

    if rest in _MOE_LATENT_MAP:
        if b.ffn != "moe" or b.ffn_checkpoint_index is None:
            raise ValueError(
                f"MoE latent target {raw_module!r} on non-MoE block {b.block_idx} (ffn={b.ffn})"
            )
        ck = b.ffn_checkpoint_index
        if already_checkpoint_indexed and src_idx != ck:
            raise ValueError(f"MoE latent target {raw_module!r} uses layer {src_idx}, expected {ck}")
        canon_leaf = _MOE_LATENT_MAP[rest]
        emit_leaf = (
            "mlp.latent_down_proj" if canon_leaf == "routed_expert_down_proj" else "mlp.latent_up_proj"
        ) if keep_latent_alias else canon_leaf
        return f"layers.{ck}.{emit_leaf}", f"layers.{ck}.{canon_leaf}", "moe_latent"

    if rest in _MOE_SHARED_MAP:
        if b.ffn != "moe" or b.ffn_checkpoint_index is None:
            raise ValueError(
                f"MoE shared expert target {raw_module!r} on non-MoE block {b.block_idx} (ffn={b.ffn})"
            )
        ck = b.ffn_checkpoint_index
        if already_checkpoint_indexed and src_idx != ck:
            raise ValueError(f"MoE shared target {raw_module!r} uses layer {src_idx}, expected {ck}")
        canon = f"layers.{ck}.{_MOE_SHARED_MAP[rest]}"
        return canon, canon, "shared_expert"

    if rest in _DENSE_FFN_MAP:
        if b.ffn != "dense" or b.ffn_checkpoint_index is None:
            raise ValueError(
                f"Dense FFN target {raw_module!r} on non-dense block {b.block_idx} (ffn={b.ffn})"
            )
        ck = b.ffn_checkpoint_index
        if already_checkpoint_indexed and src_idx != ck:
            raise ValueError(f"Dense FFN target {raw_module!r} uses layer {src_idx}, expected {ck}")
        canon = f"layers.{ck}.{_DENSE_FFN_MAP[rest]}"
        return canon, canon, "dense_ffn"

    raise ValueError(f"Unsupported Mistral 5 LoRA submodule {rest!r} in {raw_module!r}")


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with open(path, "rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    header = json.loads(hdr_raw.decode("utf-8"))
    return header, 8 + hdr_len


def load_safetensors_directory(in_dir: Path) -> tuple[dict[str, tuple[Path, dict[str, Any], int]], dict[str, str]]:
    """Load single or sharded safetensors headers from a PEFT adapter directory."""
    single = in_dir / "adapter_model.safetensors"
    index = in_dir / "adapter_model.safetensors.index.json"
    if single.is_file():
        files = [single]
    elif index.is_file():
        idx_obj = json.loads(index.read_text(encoding="utf-8"))
        weight_map = idx_obj.get("weight_map", {})
        files = sorted({in_dir / fname for fname in weight_map.values()})
    else:
        files = sorted(in_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {in_dir}")

    tensors: dict[str, tuple[Path, dict[str, Any], int]] = {}
    metadata: dict[str, str] = {}
    for sf in files:
        header, data_start = read_safetensors_header(sf)
        for k, v in header.items():
            if k == "__metadata__":
                if isinstance(v, dict):
                    metadata.update({str(mk): str(mv) for mk, mv in v.items()})
                continue
            if k in tensors:
                raise ValueError(f"Duplicate tensor key across input shards: {k}")
            tensors[k] = (sf, v, data_start)
    return tensors, metadata


def write_safetensors_deterministic(
    out_path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> str:
    """Write tensors sorted by name and return SHA256 hex digest of the output file."""
    entries_sorted = sorted(entries, key=lambda x: x[0])
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {k: metadata[k] for k in sorted(metadata)}
    offset = 0
    for name, dtype, shape, raw in entries_sorted:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hasher = hashlib.sha256()
    len_prefix = struct.pack("<Q", len(hdr_bytes))
    with open(out_path, "wb") as f:
        f.write(len_prefix)
        hasher.update(len_prefix)
        f.write(hdr_bytes)
        hasher.update(hdr_bytes)
        for _, _, _, raw in entries_sorted:
            f.write(raw)
            hasher.update(raw)
    return hasher.hexdigest()


def _validate_adapter_config(cfg: dict[str, Any]) -> tuple[int, float]:
    if not isinstance(cfg, dict):
        raise ValueError("adapter_config.json root must be a JSON object")
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported peft_type={cfg.get('peft_type')!r} (expected 'LORA')")
    r = cfg.get("r")
    if not isinstance(r, int) or isinstance(r, bool) or r <= 0:
        raise ValueError(f"adapter_config.json requires positive integer 'r', got {r!r}")
    alpha = cfg.get("lora_alpha")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(float(alpha)):
        raise ValueError(f"adapter_config.json requires finite numeric 'lora_alpha', got {alpha!r}")
    for flag in ("use_dora", "fan_in_fan_out", "lora_bias", "use_qalora", "use_bdlora"):
        if cfg.get(flag) is True:
            raise ValueError(f"Unsupported LoRA option {flag}=true in Extensa")
    bias = cfg.get("bias", "none")
    if bias is not None and bias != "none":
        raise ValueError(f"Unsupported bias={bias!r} (only 'none' is supported)")
    mts = cfg.get("modules_to_save")
    if mts:
        raise ValueError(f"Unsupported non-empty modules_to_save={mts!r}")
    return r, float(alpha)


def _remap_pattern_dict(
    pattern: dict[str, Any] | None,
    blocks: list[BlockDescriptor],
    *,
    keep_latent_alias: bool,
    allow_gdp: bool,
    allow_mtp: bool,
    already_checkpoint_indexed: bool,
) -> dict[str, Any]:
    if not pattern:
        return {}
    remapped: dict[str, Any] = {}
    for k, v in sorted(pattern.items()):
        new_k = k
        if _LAYER_RE.match(strip_module_prefixes(k)) or _MTP_LAYER_RE.match(strip_module_prefixes(k)):
            emitted, _, _ = remap_module_name(
                k,
                blocks,
                keep_latent_alias=keep_latent_alias,
                allow_gdp=allow_gdp,
                allow_mtp=allow_mtp,
                already_checkpoint_indexed=already_checkpoint_indexed,
            )
            new_k = emitted
        elif k in _ATTN_MAP:
            new_k = _ATTN_MAP[k]
        elif k in _MOE_LATENT_MAP:
            new_k = k if keep_latent_alias and "latent_" in k else _MOE_LATENT_MAP[k]
        elif k in _MOE_SHARED_MAP:
            new_k = _MOE_SHARED_MAP[k]
        elif k in _DENSE_FFN_MAP:
            new_k = _DENSE_FFN_MAP[k]
        if new_k in remapped and remapped[new_k] != v:
            raise ValueError(f"Conflicting pattern entries mapped to {new_k!r}")
        remapped[new_k] = v
    return remapped


def export_adapter(
    in_dir: Path,
    out_dir: Path | None,
    *,
    params: dict[str, Any] | None = None,
    keep_latent_alias: bool = False,
    allow_subset: bool = False,
    allow_gdp: bool = False,
    allow_mtp: bool = False,
    already_checkpoint_indexed: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Export (or verify) an Unsloth Mistral 5 LoRA adapter for Extensa."""
    cfg_path = in_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {in_dir}")
    in_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    default_r, default_alpha = _validate_adapter_config(in_cfg)

    resolved_params = params if params is not None else load_params()
    blocks = build_topology(resolved_params)
    expected_targets = expected_lossless_dense_targets(resolved_params, blocks, include_mtp=allow_mtp)
    trunk_targets = expected_lossless_dense_targets(resolved_params, blocks, include_mtp=False)

    raw_tensors, in_meta = load_safetensors_directory(in_dir)

    # First pass: parse, remap, detect collisions and routed experts.
    mapped_pairs: dict[str, dict[str, tuple[Path, dict[str, Any], int, str]]] = {}
    emitted_for_canonical: dict[str, str] = {}
    surface_for_canonical: dict[str, str] = {}
    collisions = 0

    for tensor_name in sorted(raw_tensors):
        m = _LORA_KEY_RE.match(tensor_name)
        if not m:
            raise ValueError(
                f"Unexpected LoRA tensor key {tensor_name!r} "
                "(expected <module>.lora_{A,B}[.<adapter>].weight)"
            )
        raw_mod = m.group("mod")
        ab = m.group("ab")

        emitted_mod, canonical_mod, surface = remap_module_name(
            raw_mod,
            blocks,
            keep_latent_alias=keep_latent_alias,
            allow_gdp=allow_gdp,
            allow_mtp=allow_mtp,
            already_checkpoint_indexed=already_checkpoint_indexed,
        )
        slot = mapped_pairs.setdefault(canonical_mod, {})
        if ab in slot:
            collisions += 1
            raise ValueError(
                f"Collision on target {canonical_mod!r} lora_{ab}: "
                f"{slot[ab][3]!r} vs {tensor_name!r}"
            )
        sf_path, meta, data_start = raw_tensors[tensor_name]
        slot[ab] = (sf_path, meta, data_start, tensor_name)
        emitted_for_canonical[canonical_mod] = emitted_mod
        surface_for_canonical[canonical_mod] = surface

    if not mapped_pairs:
        raise ValueError(f"Adapter in {in_dir} contains 0 LoRA pairs")

    # Second pass: verify completeness, shapes, dtypes, and compute exact param totals.
    surface_counts: dict[str, int] = {}
    total_params = 0
    out_entries: list[tuple[str, str, list[int], bytes]] = []
    file_handles: dict[Path, Any] = {}

    try:
        for canonical_mod in sorted(mapped_pairs):
            pair = mapped_pairs[canonical_mod]
            if "A" not in pair or "B" not in pair:
                missing = "lora_A" if "A" not in pair else "lora_B"
                raise ValueError(f"Incomplete LoRA pair for {canonical_mod!r}: missing {missing}")

            sf_a, meta_a, start_a, orig_a = pair["A"]
            sf_b, meta_b, start_b, orig_b = pair["B"]

            for orig_name, meta in ((orig_a, meta_a), (orig_b, meta_b)):
                dt = meta.get("dtype")
                if dt not in DTYPE_BYTES:
                    raise ValueError(f"Unsupported dtype {dt!r} for {orig_name!r} (expected F32/BF16/F16)")
                shape = meta.get("shape")
                if not isinstance(shape, list) or len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
                    raise ValueError(f"Invalid 2D shape {shape!r} for {orig_name!r}")

            r_a, in_f = int(meta_a["shape"][0]), int(meta_a["shape"][1])
            out_f, r_b = int(meta_b["shape"][0]), int(meta_b["shape"][1])
            if r_a != r_b:
                raise ValueError(f"Rank mismatch for {canonical_mod!r}: A={meta_a['shape']}, B={meta_b['shape']}")

            if canonical_mod in expected_targets:
                spec = expected_targets[canonical_mod]
                if (out_f, in_f) != (spec.out_features, spec.in_features):
                    raise ValueError(
                        f"Shape mismatch for {canonical_mod!r}: got [{out_f}, {in_f}], "
                        f"expected [{spec.out_features}, {spec.in_features}]"
                    )
            elif surface_for_canonical[canonical_mod] != "gdp":
                raise ValueError(f"Target {canonical_mod!r} is not in expected dense tensor specs")

            surface = surface_for_canonical[canonical_mod]
            surface_counts[surface] = surface_counts.get(surface, 0) + 1
            total_params += r_a * (in_f + out_f)

            if not verify_only:
                emitted_mod = emitted_for_canonical[canonical_mod]
                for ab, sf_path, meta, data_start in (
                    ("A", sf_a, meta_a, start_a),
                    ("B", sf_b, meta_b, start_b),
                ):
                    fh = file_handles.get(sf_path)
                    if fh is None:
                        fh = open(sf_path, "rb")
                        file_handles[sf_path] = fh
                    off0, off1 = meta["data_offsets"]
                    expected_nbytes = int(meta["shape"][0]) * int(meta["shape"][1]) * DTYPE_BYTES[meta["dtype"]]
                    if (off1 - off0) != expected_nbytes:
                        raise ValueError(
                            f"Byte length mismatch for {canonical_mod}.lora_{ab}: "
                            f"header says {off1 - off0}, shape expects {expected_nbytes}"
                        )
                    fh.seek(data_start + off0)
                    raw = fh.read(off1 - off0)
                    if len(raw) != expected_nbytes:
                        raise ValueError(f"Short read for {canonical_mod}.lora_{ab} in {sf_path}")
                    out_key = f"base_model.model.{emitted_mod}.lora_{ab}.weight"
                    out_entries.append((out_key, meta["dtype"], list(meta["shape"]), raw))
    finally:
        for fh in file_handles.values():
            fh.close()

    present_trunk = {k for k in mapped_pairs if k in trunk_targets}
    missing_trunk = sorted(set(trunk_targets) - present_trunk)
    if not allow_subset and missing_trunk:
        raise ValueError(
            f"Adapter missing {len(missing_trunk)}/{len(trunk_targets)} lossless BF16 dense targets "
            f"(first 5: {missing_trunk[:5]}). Pass --allow-subset for partial adapters."
        )

    out_sha256 = ""
    if not verify_only:
        if out_dir is None:
            raise ValueError("out_dir is required unless verify_only=True")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_meta = dict(in_meta)
        out_meta["extensa_exporter"] = "export_unsloth_lora_to_extensa.py"
        out_meta["extensa_num_targets"] = str(len(mapped_pairs))
        out_meta["extensa_total_params"] = str(total_params)
        out_sha256 = write_safetensors_deterministic(
            out_dir / "adapter_model.safetensors",
            out_entries,
            metadata=out_meta,
        )

        out_cfg = dict(in_cfg)
        out_cfg["peft_type"] = "LORA"
        out_cfg["r"] = default_r
        out_cfg["lora_alpha"] = default_alpha
        out_cfg["target_modules"] = sorted(
            {emitted_for_canonical[c].split(".")[-1] for c in mapped_pairs}
        )
        if "rank_pattern" in in_cfg and in_cfg["rank_pattern"]:
            out_cfg["rank_pattern"] = _remap_pattern_dict(
                in_cfg["rank_pattern"],
                blocks,
                keep_latent_alias=keep_latent_alias,
                allow_gdp=allow_gdp,
                allow_mtp=allow_mtp,
                already_checkpoint_indexed=already_checkpoint_indexed,
            )
        if "alpha_pattern" in in_cfg and in_cfg["alpha_pattern"]:
            out_cfg["alpha_pattern"] = _remap_pattern_dict(
                in_cfg["alpha_pattern"],
                blocks,
                keep_latent_alias=keep_latent_alias,
                allow_gdp=allow_gdp,
                allow_mtp=allow_mtp,
                already_checkpoint_indexed=already_checkpoint_indexed,
            )
        (out_dir / "adapter_config.json").write_text(
            json.dumps(out_cfg, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return {
        "num_blocks": len(blocks),
        "num_checkpoint_layers": len(distinct_checkpoint_layer_ids(blocks)),
        "num_targets": len(mapped_pairs),
        "expected_trunk_targets": len(trunk_targets),
        "missing_trunk_targets": len(missing_trunk),
        "surface_counts": dict(sorted(surface_counts.items())),
        "total_params": total_params,
        "r": default_r,
        "lora_alpha": default_alpha,
        "collisions": collisions,
        "skipped_experts": 0,
        "gdp_targets": surface_counts.get("gdp", 0),
        "keep_latent_alias": keep_latent_alias,
        "sha256": out_sha256,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Deterministically remap an Unsloth Mistral 5 LoRA adapter to Extensa checkpoint layer IDs."
    )
    ap.add_argument("--in-dir", type=Path, required=True, help="Input Unsloth/PEFT adapter directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output Extensa adapter directory")
    ap.add_argument("--params", type=Path, default=None, help="Optional Mistral 5 params.json path")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional Mistral 5 model dir containing params.json")
    ap.add_argument(
        "--keep-latent-alias",
        action="store_true",
        help="Emit layers.<ckpt>.mlp.latent_{down,up}_proj instead of canonical routed_expert_{down,up}_proj",
    )
    ap.add_argument("--allow-subset", action="store_true", help="Allow partial adapters (< full 152 dense targets)")
    ap.add_argument("--allow-gdp", action="store_true", help="Allow GDP recurrent attention LoRA targets")
    ap.add_argument("--allow-mtp", action="store_true", help="Allow mtp_layers.* and mtp_linear LoRA targets")
    ap.add_argument(
        "--already-checkpoint-indexed",
        action="store_true",
        help="Treat input layer numbers as Extensa checkpoint layer IDs (0..71) instead of Unsloth folded blocks (0..39)",
    )
    ap.add_argument("--verify-only", action="store_true", help="Validate without writing output files")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")
    args = ap.parse_args(argv)

    if not args.verify_only and args.out_dir is None:
        ap.error("--out-dir is required unless --verify-only is set")

    params = load_params(params_path=args.params, model_dir=args.model_dir)
    summary = export_adapter(
        args.in_dir,
        args.out_dir,
        params=params,
        keep_latent_alias=args.keep_latent_alias,
        allow_subset=args.allow_subset,
        allow_gdp=args.allow_gdp,
        allow_mtp=args.allow_mtp,
        already_checkpoint_indexed=args.already_checkpoint_indexed,
        verify_only=args.verify_only,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        mode = "VERIFY" if args.verify_only else "EXPORT"
        print(
            f"[{mode} PASS] targets={summary['num_targets']}/{summary['expected_trunk_targets']} "
            f"params={summary['total_params']:,} r={summary['r']} alpha={summary['lora_alpha']:g} "
            f"collisions={summary['collisions']} gdp={summary['gdp_targets']} "
            f"skipped_experts={summary['skipped_experts']} surfaces={summary['surface_counts']}"
        )
        if summary["sha256"]:
            print(f"  adapter_model.safetensors sha256={summary['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
