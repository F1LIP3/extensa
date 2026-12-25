#!/usr/bin/env python3
"""Shared locked LoRA geometry, adaptive KL controller, and safetensors I/O.

Locked v05 target geometry (verified by track2-lora-v05.md forensic audit):
  - Strictly 40 full-attention pairs ONLY:
      model.language_model.layers.{3,7,11,15,19,23,27,31,35,39}.self_attn.{q,k,v,o}_proj
  - r = 32, alpha = 64, dropout = 0.0, use_rslora = False (~6.88M params, ~13.1 MiB BF16)
  - ZERO GDN (linear_attn) and ZERO shared_expert / routed MLP modules.
  - Exact full-vocab forward-KL target KL* = 0.006 nats/tok, hard ceiling <= 0.010.

Compute acknowledgment: Prepared for Leiden University ALICE HPC (2x A100 80GB).
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
FULL_ATTN_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
ATTN_PROJ_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.0
USE_RSLORA = False
EXPECTED_PAIR_COUNT = 40
TARGET_KL = 0.006
KL_CEILING = 0.010
EFFORTS = ("off", "low", "high", "xhigh")

# Explicit regex matching exactly the 40 full-attention projections.
TARGET_MODULES_REGEX = (
    r"model\.language_model\.layers\."
    r"(3|7|11|15|19|23|27|31|35|39)\."
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)"
)

_ALLOWED_MODULE_RE = re.compile(
    r"^(?:base_model\.model\.)?"
    r"model\.language_model\.layers\.(3|7|11|15|19|23|27|31|35|39)\."
    r"self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
)
_FORBIDDEN_SUBSTRINGS = ("linear_attn", "shared_expert", "mlp.experts", "mlp.gate", "in_proj_", "mtp.")


def expected_target_module_names() -> list[str]:
    return [
        f"model.language_model.layers.{layer}.self_attn.{proj}"
        for layer in FULL_ATTN_LAYERS
        for proj in ATTN_PROJ_MODULES
    ]


_LORA_PARAM_RE = re.compile(
    r"^(?P<mod>.+?)\.lora_(?P<ab>[AB])(?:\.(?P<adapter>[A-Za-z0-9_\-]+))?\.weight$"
)


def _split_lora_name(name: str) -> tuple[str, str | None]:
    """Return (module, 'A'|'B'|None) for a bare module, PEFT parameter or export tensor name."""
    n = re.sub(r"^base_model\.model\.", "", name)
    m = _LORA_PARAM_RE.match(n)
    if m:
        return m.group("mod"), m.group("ab")
    return n, None


def assert_attention_only_40_pairs(module_names: list[str] | set[str], require_ab: bool = False) -> list[str]:
    """Enforce strictly 40 full-attention pairs and reject any GDN/shared-expert module.

    Accepts bare module names, live PEFT parameter names (``...q_proj.lora_A.default.weight``)
    and exported tensor names (``...q_proj.lora_A.weight``). When LoRA parameter names are given
    (or ``require_ab``), every target must have exactly one A and exactly one B tensor.
    """
    parsed = [_split_lora_name(n) for n in module_names]
    has_ab = any(ab is not None for _, ab in parsed)
    if has_ab and any(ab is None for _, ab in parsed):
        bare = [mod for mod, ab in parsed if ab is None]
        raise ValueError(f"non-LoRA parameter(s) mixed with LoRA tensors: {bare[:5]}")
    if require_ab and not has_ab:
        raise ValueError("expected LoRA A/B tensor names, got bare module names")
    unique = sorted({mod for mod, _ in parsed})
    bad_forbidden = [n for n in unique if any(s in n for s in _FORBIDDEN_SUBSTRINGS)]
    if bad_forbidden:
        raise ValueError(f"forbidden non-attention LoRA module(s): {bad_forbidden[:5]}")
    bad_pattern = [n for n in unique if not _ALLOWED_MODULE_RE.match(n)]
    if bad_pattern:
        raise ValueError(f"unexpected LoRA module(s) outside 40-pair attention spec: {bad_pattern[:5]}")
    if len(unique) != EXPECTED_PAIR_COUNT:
        raise ValueError(f"expected exactly {EXPECTED_PAIR_COUNT} attention LoRA pairs, got {len(unique)}")
    if has_ab:
        counts: dict[tuple[str, str], int] = {}
        for mod, ab in parsed:
            counts[(mod, ab)] = counts.get((mod, ab), 0) + 1
        for mod in unique:
            for ab in ("A", "B"):
                c = counts.get((mod, ab), 0)
                if c != 1:
                    raise ValueError(f"{mod}: expected exactly one lora_{ab} tensor, found {c}")
    return unique


def validate_lora_export(adapter_dir: Path, rank: int = LORA_R) -> dict[str, Any]:
    """Validate an exported adapter: exact 40 A/B pairs and rank-consistent shapes."""
    st = adapter_dir / "adapter_model.safetensors"
    if not st.is_file():
        raise ValueError(f"adapter export is missing {st.name}")
    hdr, _ = read_safetensors_header(st)
    hdr = {k: v for k, v in hdr.items() if k != "__metadata__"}
    if not hdr:
        raise ValueError(f"{st.name} holds no tensors")
    assert_attention_only_40_pairs(list(hdr.keys()), require_ab=True)
    for name, meta in hdr.items():
        _, ab = _split_lora_name(name)
        shape = list(meta.get("shape") or [])
        if len(shape) != 2:
            raise ValueError(f"{name}: expected a 2-D LoRA tensor, got shape {shape}")
        if ab == "A" and shape[0] != rank:
            raise ValueError(f"{name}: lora_A shape {shape} must be [r={rank}, in_features]")
        if ab == "B" and shape[1] != rank:
            raise ValueError(f"{name}: lora_B shape {shape} must be [out_features, r={rank}]")
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise ValueError("adapter export is missing adapter_config.json")
    validate_adapter_config(json.loads(cfg_path.read_text(encoding="utf-8")))
    return {"tensors": len(hdr), "pairs": len(hdr) // 2, "rank": rank}


def validate_adapter_config(cfg: dict[str, Any]) -> None:
    """Validate PEFT adapter_config.json matches locked v05 40-pair attention-only spec."""
    if cfg.get("r") != LORA_R:
        raise ValueError(f"expected r={LORA_R}, got {cfg.get('r')!r}")
    if cfg.get("lora_alpha") != LORA_ALPHA:
        raise ValueError(f"expected lora_alpha={LORA_ALPHA}, got {cfg.get('lora_alpha')!r}")
    if bool(cfg.get("use_rslora", False)):
        raise ValueError("use_rslora must be False")
    tm = cfg.get("target_modules")
    if isinstance(tm, str):
        if any(s in tm for s in _FORBIDDEN_SUBSTRINGS):
            raise ValueError(f"forbidden module pattern in target_modules: {tm!r}")
        if "self_attn" not in tm:
            raise ValueError(f"target_modules regex must select self_attn only: {tm!r}")
    elif isinstance(tm, list):
        for s in tm:
            if any(bad in str(s) for bad in _FORBIDDEN_SUBSTRINGS):
                raise ValueError(f"forbidden module in target_modules: {s!r}")
        if set(tm) != set(ATTN_PROJ_MODULES) and len(tm) != EXPECTED_PAIR_COUNT:
            raise ValueError(f"unexpected target_modules list: {tm!r}")
    else:
        raise ValueError(f"target_modules must be regex str or list, got {type(tm).__name__}")


def build_peft_config_dict() -> dict[str, Any]:
    """Return clean, path-free PEFT adapter_config.json matching Extensa lora.cpp."""
    return {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": BASE_MODEL_ID,
        "r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "use_rslora": USE_RSLORA,
        "bias": "none",
        "target_modules": TARGET_MODULES_REGEX,
        "inference_mode": False,
    }


class BetaController:
    """Proportional-multiplicative adaptive KL controller targeting KL* = 0.006 nats/tok."""

    def __init__(
        self,
        target_kl: float = TARGET_KL,
        beta_init: float = 0.15,
        beta_min: float = 0.05,
        beta_max: float = 2.50,
        gain: float = 0.5,
    ):
        self.target_kl = target_kl
        self.beta = beta_init
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.gain = gain

    def update(self, observed_kl: float) -> float:
        if not math.isfinite(observed_kl) or observed_kl < 0.0:
            return self.beta
        ratio = observed_kl / max(self.target_kl, 1e-8)
        factor = math.exp(self.gain * max(-0.5, min(0.5, math.log(max(ratio, 1e-4)))))
        self.beta = max(self.beta_min, min(self.beta_max, self.beta * factor))
        return self.beta

    def state_dict(self) -> dict[str, float]:
        return {"beta": self.beta, "target_kl": self.target_kl}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.beta = float(state["beta"])
        self.target_kl = float(state.get("target_kl", self.target_kl))


def compute_equal_effort_weights(efforts: list[str], max_weight: float = 3.0) -> list[float]:
    """Return per-sample weights so off/low/high/xhigh contribute equally (capped at max_weight)."""
    if not efforts:
        return []
    counts: dict[str, int] = {}
    for e in efforts:
        counts[e] = counts.get(e, 0) + 1
    n_present = len(counts)
    total = len(efforts)
    raw = [min(max_weight, (total / float(n_present * counts[e]))) for e in efforts]
    mean_w = sum(raw) / len(raw)
    return [w / mean_w for w in raw]


# ------------------------- Minimal stdlib+NumPy safetensors I/O (F32 / BF16)

def _bf16_bytes_to_f32(raw: bytes, shape: list[int]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape).copy()


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16
    rounding = 0x00007FFF + ((u32 >> 16) & 1)
    u16 = ((u32 + rounding) >> 16).astype("<u2")
    return u16.tobytes()


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Parse only the JSON header of a .safetensors file (zero dependency)."""
    with path.open("rb") as fh:
        size_bytes = fh.read(8)
        if len(size_bytes) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        header_len = struct.unpack("<Q", size_bytes)[0]
        if header_len > 128 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {header_len}")
        header_raw = fh.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError(f"{path}: truncated safetensors header JSON")
    return json.loads(header_raw.decode("utf-8")), 8 + header_len


def load_safetensors_f32(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load F32/BF16/F16 tensors as float32 NumPy arrays plus string metadata."""
    header, data_offset = read_safetensors_header(path)
    meta = dict(header.pop("__metadata__", {}) or {})
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for name, info in header.items():
            dtype = info["dtype"]
            shape = list(info["shape"])
            start, end = info["data_offsets"]
            fh.seek(data_offset + start)
            raw = fh.read(end - start)
            if dtype == "F32":
                tensors[name] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dtype == "BF16":
                tensors[name] = _bf16_bytes_to_f32(raw, shape)
            elif dtype == "F16":
                tensors[name] = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"{path}: unsupported dtype {dtype!r} for {name}")
    return tensors, meta


def save_safetensors(
    path: Path,
    tensors: dict[str, np.ndarray],
    dtype: str = "BF16",
    metadata: dict[str, str] | None = None,
) -> None:
    """Write tensors as BF16 or F32 safetensors with clean metadata."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors):
        arr = np.asarray(tensors[name], dtype=np.float32)
        if dtype == "BF16":
            raw = _f32_to_bf16_bytes(arr)
            st_dtype = "BF16"
        elif dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
            st_dtype = "F32"
        else:
            raise ValueError(f"unsupported output dtype: {dtype!r}")
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)
