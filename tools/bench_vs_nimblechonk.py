#!/usr/bin/env python3
"""Reproducible apples-to-apples benchmark & quality receipt suite: Extensa vs NimbleChonk.

Zero external dependencies (Python 3 standard library only). Runs identically against
`extensa serve` and/or `nimblechonk serve` on the same machine, checkpoint, OS state, and
fresh cold starts, measuring client-side SSE wall-clock TTFT, TPOT, and tok/s alongside
server `/metrics` (`/api/stats`), NVML peak VRAM, host `MemAvailable`/swap, and
`/proc/<pid>/io` disk bytes written.

Suites (phase0-master-plan.md Section 5):
  1. Exact bench_api.py parity (T=0, Math/Code/Text, 256 tok, Cold Pass-1 & Warm Median 4-8).
  2. Live unseen multi-prompt (T=1.0 min_p=0.005 & T=0, 12 unseen prompts, interleaved A/B/B/A).
  3. 50-turn agentic coding & code-edit replay (unified diffs, write_file JSON, stripped
     [THINK], reordered JSON tool args, 5 last-turn tool rewrites, prefix hit %, SSD writes).
  4. Long-context scaling (1K, 8K, 32K, 109K, 128K unseen code, prefill/decode/repeat, NVML/RAM).
  5. Multimodal screenshot turn (560x560 & 1008x1008 stdlib PNG, cold + repeat LRU/Radix hit).
  6. Mandatory quality & lossless receipts (eval_kld.py <= 0.025, 160/160 exact greedy parity
     spec vs --spec-draft-k 0 --no-mtp, T=1.0 min_p=0.005 sanity check).
  7. Zero-repack onboarding & SSD wear receipt (cold raw-safetensors TTFT + disk bytes written).
"""

from __future__ import annotations

import argparse
import atexit
import base64
from collections import deque
import ctypes
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request
import zlib


SCHEMA_VERSION = "1.0"
DEFAULT_SUITES = (1, 2, 3, 4, 5, 6, 7)
DEFAULT_LONG_SIZES = (1000, 8000, 32000, 109000, 128000)
QUICK_LONG_SIZES = (1000, 4000)
DEFAULT_KLD_LIMIT = 0.025
DEFAULT_MIN_P = 0.005

# Exact bench_api.py parity prompts (Suite 1)
SUITE1_WORKLOADS: Dict[str, str] = {
    "math": (
        "Prove by induction that the sum of the first n odd positive integers equals n squared, "
        "then compute the sum of the first 50 odd integers step by step."
    ),
    "code": (
        "Write a clean C++20 lock-free SPSC ring buffer with cache-line padding and "
        "acquire/release atomics."
    ),
    "text": (
        "Explain how the invention of the printing press changed European society, "
        "in several detailed paragraphs."
    ),
}

# 12 genuinely unseen multi-domain prompts (Suite 2: 4 prose, 4 C++20/Python coding, 4 math/GSM8K)
SUITE2_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "prose_1",
        "category": "prose",
        "prompt": (
            "Explain how nineteenth-century submarine telegraph cables reshaped maritime commodity "
            "pricing, insurance underwriting, and diplomatic dispatches between London and Mumbai."
        ),
    },
    {
        "id": "prose_2",
        "category": "prose",
        "prompt": (
            "Compare Raft and Multi-Paxos from the standpoint of an on-call storage engineer "
            "handling asymmetric network partitions, log compaction, and leader leases."
        ),
    },
    {
        "id": "prose_3",
        "category": "prose",
        "prompt": (
            "Describe how modern out-of-order CPU branch predictors (TAGE and indirect branch "
            "predictors) behave on virtual dispatch tables, and explain two concrete layout "
            "techniques that reduce mispredictions."
        ),
    },
    {
        "id": "prose_4",
        "category": "prose",
        "prompt": (
            "Write a vivid, technically grounded field log from an oceanographer descending in a "
            "deep-submergence vehicle to sample mineral chimneys around a basaltic hydrothermal vent."
        ),
    },
    {
        "id": "coding_1",
        "category": "coding",
        "prompt": (
            "Write a self-contained C++20 bounded work-stealing thread pool using std::jthread, "
            "chase-lev style per-worker deques or mutex-guarded deques, clean shutdown semantics, "
            "and a small test harness verifying all submitted futures complete."
        ),
    },
    {
        "id": "coding_2",
        "category": "coding",
        "prompt": (
            "Implement a pure Python 3 persistent (immutable) radix trie supporting insert, lookup, "
            "longest-prefix match, and lexicographic prefix iteration without mutating prior roots. "
            "Include type annotations and unit assertions."
        ),
    },
    {
        "id": "coding_3",
        "category": "coding",
        "prompt": (
            "Write a C++20 table-driven UTF-8 validator that rejects overlong encodings, UTF-16 "
            "surrogates, and code points above U+10FFFF in a single pass over std::span<const std::byte>, "
            "plus edge-case test vectors."
        ),
    },
    {
        "id": "coding_4",
        "category": "coding",
        "prompt": (
            "Implement an asyncio-compatible Python 3 adaptive token-bucket plus sliding-window "
            "rate limiter supporting burst weights, monotonic clock injection for deterministic "
            "tests, and clean cancellation handling."
        ),
    },
    {
        "id": "math_1",
        "category": "math",
        "prompt": (
            "A freight depot loads 38 crates per hour onto railcars using two cranes that work at "
            "constant rates. After 3 hours, the slower crane stops for 45 minutes of maintenance while "
            "the faster crane continues at 22 crates per hour. Once both resume, how many total "
            "minutes from the start does it take to load 231 crates? Show every arithmetic step."
        ),
    },
    {
        "id": "math_2",
        "category": "math",
        "prompt": (
            "Find the smallest positive integer N such that N == 3 (mod 7), N == 5 (mod 11), and "
            "N == 9 (mod 13). Verify your answer by checking all three congruences explicitly."
        ),
    },
    {
        "id": "math_3",
        "category": "math",
        "prompt": (
            "How many monotonic lattice paths from (0, 0) to (6, 6) moving only right or up never "
            "rise strictly above the diagonal y = x and pass through the point (3, 2)? Derive the "
            "exact integer count step by step."
        ),
    },
    {
        "id": "math_4",
        "category": "math",
        "prompt": (
            "A particle starts at position 1 on the line {0, 1, 2, 3, 4} with absorbing barriers at "
            "0 and 4. At each step it moves right with probability 2/3 and left with probability 1/3. "
            "Compute both the probability of absorbing at 4 and the expected number of steps until "
            "absorption, showing the linear system and exact fractions."
        ),
    },
]

# Suite 6 deterministic prompts
SUITE6_KLD_PROMPT = (
    "Explain why memory-bandwidth-bound MoE decoding benefits from quantized dense projections "
    "and sparse expert caching."
)
SUITE6_PARITY_PROMPT = (
    "Write a thorough, step-by-step C++20 implementation of a fixed-capacity open-addressing "
    "hash table using Robin Hood probing, backward-shift deletion, power-of-two masking, and "
    "a full complexity analysis of lookup, insertion, and tombstone-free erasure."
)
SUITE6_STOCHASTIC_PROMPT = (
    "Propose three distinct, non-obvious systems optimizations for streaming large sparse expert "
    "weights from NVMe storage to a consumer GPU over PCIe Gen5, explaining each tradeoff clearly."
)

# Suite 3 coding tool definitions (OpenAI function-calling schema, valid on both Extensa & NimbleChonk)
AGENTIC_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write or replace a repository source file atomically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "mode": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a unified diff or targeted hunk edit to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search symbols or patterns across the codebase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "directory": {"type": "string"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a targeted unit test filter and return exit status and output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filter": {"type": "string"},
                    "cpu_only": {"type": "boolean"},
                },
                "required": ["filter"],
            },
        },
    },
]

# Track active managed server processes so atexit/signal never leaves GPU orphans.
_ACTIVE_PROCS_LOCK = threading.Lock()
_ACTIVE_PROCS: List[subprocess.Popen[Any]] = []


def _terminate_proc(proc: subprocess.Popen[Any], grace_s: float = 8.0) -> None:
    """Terminate a child server process cleanly (SIGTERM -> wait -> SIGKILL)."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def _cleanup_all_active_procs() -> None:
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
        _ACTIVE_PROCS.clear()
    for p in procs:
        _terminate_proc(p, grace_s=3.0)


atexit.register(_cleanup_all_active_procs)


# ---------------------------------------------------------------------------
# System telemetry: /proc/<pid>/io, /proc/meminfo, /proc/<pid>/status, NVML
# ---------------------------------------------------------------------------


@dataclass
class ProcIoSnapshot:
    rchar: int = 0
    wchar: int = 0
    syscr: int = 0
    syscw: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    cancelled_write_bytes: int = 0


def parse_proc_io_text(text: str) -> ProcIoSnapshot:
    vals: Dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        try:
            vals[k] = int(v.strip())
        except ValueError:
            continue
    return ProcIoSnapshot(
        rchar=vals.get("rchar", 0),
        wchar=vals.get("wchar", 0),
        syscr=vals.get("syscr", 0),
        syscw=vals.get("syscw", 0),
        read_bytes=vals.get("read_bytes", 0),
        write_bytes=vals.get("write_bytes", 0),
        cancelled_write_bytes=vals.get("cancelled_write_bytes", 0),
    )


def read_proc_io(pid: int, proc_root: str = "/proc") -> Optional[ProcIoSnapshot]:
    path = Path(proc_root) / str(pid) / "io"
    try:
        return parse_proc_io_text(path.read_text(encoding="utf-8"))
    except OSError:
        return None


def diff_proc_io(
    before: Optional[ProcIoSnapshot],
    after: Optional[ProcIoSnapshot],
) -> Optional[Dict[str, int]]:
    if before is None or after is None:
        return None
    return {
        "rchar": max(0, after.rchar - before.rchar),
        "wchar": max(0, after.wchar - before.wchar),
        "syscr": max(0, after.syscr - before.syscr),
        "syscw": max(0, after.syscw - before.syscw),
        "read_bytes": max(0, after.read_bytes - before.read_bytes),
        "write_bytes": max(0, after.write_bytes - before.write_bytes),
        "cancelled_write_bytes": max(0, after.cancelled_write_bytes - before.cancelled_write_bytes),
    }


@dataclass
class MemInfoSnapshot:
    mem_total_mib: float
    mem_available_mib: float
    swap_total_mib: float
    swap_free_mib: float
    swap_used_mib: float


def parse_proc_meminfo_text(text: str) -> Optional[MemInfoSnapshot]:
    kv_kb: Dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            kv_kb[k.strip()] = int(parts[0])
        except ValueError:
            continue
    if "MemTotal" not in kv_kb:
        return None
    mem_total = kv_kb["MemTotal"] / 1024.0
    mem_avail = kv_kb.get("MemAvailable", kv_kb.get("MemFree", 0)) / 1024.0
    swap_total = kv_kb.get("SwapTotal", 0) / 1024.0
    swap_free = kv_kb.get("SwapFree", 0) / 1024.0
    swap_used = max(0.0, swap_total - swap_free)
    return MemInfoSnapshot(
        mem_total_mib=round(mem_total, 2),
        mem_available_mib=round(mem_avail, 2),
        swap_total_mib=round(swap_total, 2),
        swap_free_mib=round(swap_free, 2),
        swap_used_mib=round(swap_used, 2),
    )


def read_proc_meminfo(path: str = "/proc/meminfo") -> Optional[MemInfoSnapshot]:
    try:
        return parse_proc_meminfo_text(Path(path).read_text(encoding="utf-8"))
    except OSError:
        return None


def parse_proc_status_rss_text(text: str) -> Tuple[Optional[float], Optional[float]]:
    vm_rss_mib: Optional[float] = None
    vm_hwm_mib: Optional[float] = None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    vm_rss_mib = round(int(parts[1]) / 1024.0, 2)
                except ValueError:
                    pass
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    vm_hwm_mib = round(int(parts[1]) / 1024.0, 2)
                except ValueError:
                    pass
    return vm_rss_mib, vm_hwm_mib


def read_proc_status_rss(pid: int, proc_root: str = "/proc") -> Tuple[Optional[float], Optional[float]]:
    path = Path(proc_root) / str(pid) / "status"
    try:
        return parse_proc_status_rss_text(path.read_text(encoding="utf-8"))
    except OSError:
        return None, None


def dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if fpath.is_file() and not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                continue
    return total


@dataclass
class GpuSample:
    vram_used_mib: Optional[float] = None
    vram_total_mib: Optional[float] = None
    temp_c: Optional[float] = None
    power_w: Optional[float] = None
    sm_clock_mhz: Optional[int] = None
    mem_clock_mhz: Optional[int] = None
    source: str = "none"


def _opt_float(token: str) -> Optional[float]:
    s = token.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "ERR", "NOT SUPPORTED"):
        return None
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _opt_int(token: str) -> Optional[int]:
    val = _opt_float(token)
    return int(round(val)) if val is not None else None


def parse_nvidia_smi_csv_line(line: str) -> Optional[GpuSample]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None
    return GpuSample(
        vram_used_mib=_opt_float(parts[0]),
        vram_total_mib=_opt_float(parts[1]),
        temp_c=_opt_float(parts[2]) if len(parts) > 2 else None,
        power_w=_opt_float(parts[3]) if len(parts) > 3 else None,
        sm_clock_mhz=_opt_int(parts[4]) if len(parts) > 4 else None,
        mem_clock_mhz=_opt_int(parts[5]) if len(parts) > 5 else None,
        source="nvidia-smi",
    )


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NvmlProbe:
    """Zero-dependency GPU telemetry probe via ctypes libnvidia-ml.so.1 with nvidia-smi fallback."""

    def __init__(self, gpu_index: int = 0, allow_nvml: bool = True, allow_smi: bool = True) -> None:
        self.gpu_index = gpu_index
        self._lib: Any = None
        self._handle: Any = None
        self._allow_smi = allow_smi
        self._gpu_name: Optional[str] = None
        if allow_nvml:
            self._init_ctypes_nvml()

    def _init_ctypes_nvml(self) -> None:
        for libname in ("libnvidia-ml.so.1", "libnvidia-ml.so", "nvml.dll"):
            try:
                lib = ctypes.CDLL(libname)
            except OSError:
                continue
            try:
                init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
                get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                    lib, "nvmlDeviceGetHandleByIndex", None
                )
                if init_fn is None or get_handle is None:
                    continue
                if init_fn() != 0:
                    continue
                handle = ctypes.c_void_p()
                if get_handle(ctypes.c_uint(self.gpu_index), ctypes.byref(handle)) != 0:
                    try:
                        lib.nvmlShutdown()
                    except Exception:
                        pass
                    continue
                self._lib = lib
                self._handle = handle
                # Optional device name
                name_fn = getattr(lib, "nvmlDeviceGetName", None)
                if name_fn is not None:
                    buf = ctypes.create_string_buffer(128)
                    if name_fn(handle, buf, ctypes.c_uint(128)) == 0:
                        self._gpu_name = buf.value.decode("utf-8", errors="replace").strip()
                return
            except Exception:
                continue

    def close(self) -> None:
        if self._lib is not None:
            try:
                self._lib.nvmlShutdown()
            except Exception:
                pass
            self._lib = None
            self._handle = None

    def gpu_name(self) -> Optional[str]:
        if self._gpu_name:
            return self._gpu_name
        if self._allow_smi:
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.gpu_index}",
                        "--query-gpu=name",
                        "--format=csv,noheader",
                    ],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=3.0,
                ).strip()
                if out:
                    self._gpu_name = out.splitlines()[0].strip()
                    return self._gpu_name
            except Exception:
                pass
        return None

    def sample(self) -> Optional[GpuSample]:
        if self._lib is not None and self._handle is not None:
            try:
                mem = _NvmlMemory()
                if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
                    temp_c: Optional[float] = None
                    power_w: Optional[float] = None
                    sm_clk: Optional[int] = None
                    mem_clk: Optional[int] = None
                    tval = ctypes.c_uint(0)
                    if hasattr(self._lib, "nvmlDeviceGetTemperature"):
                        if self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tval)) == 0:
                            temp_c = float(tval.value)
                    pval = ctypes.c_uint(0)
                    if hasattr(self._lib, "nvmlDeviceGetPowerUsage"):
                        if self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pval)) == 0:
                            power_w = round(pval.value / 1000.0, 2)
                    cval = ctypes.c_uint(0)
                    if hasattr(self._lib, "nvmlDeviceGetClockInfo"):
                        if self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(1), ctypes.byref(cval)) == 0:
                            sm_clk = int(cval.value)
                        if self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(2), ctypes.byref(cval)) == 0:
                            mem_clk = int(cval.value)
                    return GpuSample(
                        vram_used_mib=round(mem.used / (1024.0 * 1024.0), 2),
                        vram_total_mib=round(mem.total / (1024.0 * 1024.0), 2),
                        temp_c=temp_c,
                        power_w=power_w,
                        sm_clock_mhz=sm_clk,
                        mem_clock_mhz=mem_clk,
                        source="nvml",
                    )
            except Exception:
                pass
        if not self._allow_smi:
            return None
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3.0,
            ).strip()
            if out:
                return parse_nvidia_smi_csv_line(out.splitlines()[0])
        except Exception:
            pass
        return None


@dataclass
class ResourceWindowSummary:
    samples: int = 0
    peak_vram_used_mib: Optional[float] = None
    vram_total_mib: Optional[float] = None
    peak_gpu_temp_c: Optional[float] = None
    peak_gpu_power_w: Optional[float] = None
    mem_available_start_mib: Optional[float] = None
    mem_available_end_mib: Optional[float] = None
    min_mem_available_mib: Optional[float] = None
    ram_delta_mib: Optional[float] = None
    peak_swap_used_mib: Optional[float] = None
    swap_delta_mib: Optional[float] = None
    rss_start_mib: Optional[float] = None
    rss_end_mib: Optional[float] = None
    peak_rss_mib: Optional[float] = None
    proc_io_delta: Optional[Dict[str, int]] = None
    nvml_source: str = "none"


class ResourceWindow:
    """Context manager polling NVML VRAM, /proc/meminfo, /proc/<pid>/status, and /proc/<pid>/io."""

    def __init__(
        self,
        pid: Optional[int],
        nvml: Optional[NvmlProbe] = None,
        interval_s: float = 0.25,
        meminfo_reader: Callable[[], Optional[MemInfoSnapshot]] = read_proc_meminfo,
        io_reader: Callable[[int], Optional[ProcIoSnapshot]] = read_proc_io,
        rss_reader: Callable[[int], Tuple[Optional[float], Optional[float]]] = read_proc_status_rss,
    ) -> None:
        self.pid = pid
        self.nvml = nvml
        self.interval_s = max(0.02, interval_s)
        self._meminfo_reader = meminfo_reader
        self._io_reader = io_reader
        self._rss_reader = rss_reader
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._io_start: Optional[ProcIoSnapshot] = None
        self._mem_start: Optional[MemInfoSnapshot] = None
        self._rss_start: Optional[float] = None
        self.summary = ResourceWindowSummary()

    def _poll_once(self) -> None:
        gpu = self.nvml.sample() if self.nvml is not None else None
        mem = self._meminfo_reader()
        rss, hwm = self._rss_reader(self.pid) if self.pid is not None else (None, None)
        with self._lock:
            self.summary.samples += 1
            if gpu is not None:
                self.summary.nvml_source = gpu.source
                if gpu.vram_used_mib is not None:
                    cur = self.summary.peak_vram_used_mib
                    self.summary.peak_vram_used_mib = (
                        gpu.vram_used_mib if cur is None else max(cur, gpu.vram_used_mib)
                    )
                if gpu.vram_total_mib is not None:
                    self.summary.vram_total_mib = gpu.vram_total_mib
                if gpu.temp_c is not None:
                    cur_t = self.summary.peak_gpu_temp_c
                    self.summary.peak_gpu_temp_c = gpu.temp_c if cur_t is None else max(cur_t, gpu.temp_c)
                if gpu.power_w is not None:
                    cur_p = self.summary.peak_gpu_power_w
                    self.summary.peak_gpu_power_w = gpu.power_w if cur_p is None else max(cur_p, gpu.power_w)
            if mem is not None:
                cur_m = self.summary.min_mem_available_mib
                self.summary.min_mem_available_mib = (
                    mem.mem_available_mib if cur_m is None else min(cur_m, mem.mem_available_mib)
                )
                cur_sw = self.summary.peak_swap_used_mib
                self.summary.peak_swap_used_mib = (
                    mem.swap_used_mib if cur_sw is None else max(cur_sw, mem.swap_used_mib)
                )
            for val in (rss, hwm):
                if val is not None:
                    cur_r = self.summary.peak_rss_mib
                    self.summary.peak_rss_mib = val if cur_r is None else max(cur_r, val)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._poll_once()

    def __enter__(self) -> "ResourceWindow":
        self._mem_start = self._meminfo_reader()
        if self._mem_start is not None:
            self.summary.mem_available_start_mib = self._mem_start.mem_available_mib
        if self.pid is not None:
            self._io_start = self._io_reader(self.pid)
            rss, _ = self._rss_reader(self.pid)
            self._rss_start = rss
            self.summary.rss_start_mib = rss
        self._poll_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._poll_once()
        mem_end = self._meminfo_reader()
        if mem_end is not None:
            self.summary.mem_available_end_mib = mem_end.mem_available_mib
            if self._mem_start is not None:
                # Positive ram_delta_mib means more host RAM consumed during the window.
                self.summary.ram_delta_mib = round(
                    self._mem_start.mem_available_mib - mem_end.mem_available_mib, 2
                )
                self.summary.swap_delta_mib = round(
                    mem_end.swap_used_mib - self._mem_start.swap_used_mib, 2
                )
        if self.pid is not None:
            io_end = self._io_reader(self.pid)
            self.summary.proc_io_delta = diff_proc_io(self._io_start, io_end)
            rss_end, _ = self._rss_reader(self.pid)
            self.summary.rss_end_mib = rss_end


def collect_host_info(nvml: Optional[NvmlProbe]) -> Dict[str, Any]:
    mem = read_proc_meminfo()
    gpu = nvml.sample() if nvml is not None else None
    git_sha: Optional[str] = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
    except Exception:
        pass
    cpu_model = platform.processor() or None
    if not cpu_model and Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "mem_total_mib": mem.mem_total_mib if mem else None,
        "mem_available_mib": mem.mem_available_mib if mem else None,
        "swap_total_mib": mem.swap_total_mib if mem else None,
        "gpu_name": nvml.gpu_name() if nvml else None,
        "vram_total_mib": gpu.vram_total_mib if gpu else None,
        "vram_used_start_mib": gpu.vram_used_mib if gpu else None,
        "repo_git_sha": git_sha,
    }


# ---------------------------------------------------------------------------
# Pure-stdlib PNG screenshot generator (zero PIL dependency, zlib + struct)
# ---------------------------------------------------------------------------


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def generate_screenshot_png(width: int, height: int, variant: int = 0) -> bytes:
    """Generate a deterministic, realistic synthetic IDE/code-editor RGB PNG using stdlib only.

    Uses prebuilt row templates + bytearray slice writes so 1008x1008 renders in ~20-40 ms
    in pure Python with rich visual texture across every ViT patch.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid PNG dimensions {width}x{height}")

    # Palette (RGB triples) evoking a dark IDE with sidebar, syntax tokens, and terminal pane.
    bg_header = bytes((30, 34, 42))
    bg_sidebar = bytes((24, 28, 36))
    bg_gutter = bytes((28, 32, 40))
    bg_editor = bytes((18, 21, 28))
    bg_term = bytes((14, 17, 22))
    border = bytes((58, 66, 82))
    accent = bytes((97, 175, 239)) if variant % 2 == 0 else bytes((152, 195, 121))
    tokens = (
        bytes((198, 120, 221)),  # keyword purple
        bytes((97, 175, 239)),   # identifier blue
        bytes((152, 195, 121)),  # string green
        bytes((229, 192, 123)),  # type amber
        bytes((224, 108, 117)),  # operator coral
        bytes((205, 214, 228)),  # foreground light
        bytes((86, 182, 194)),   # constant cyan
    )

    header_h = max(16, height // 18)
    term_y = height - max(40, height // 5)
    sidebar_w = max(24, width // 5)
    gutter_w = max(16, width // 14)
    editor_x = sidebar_w + gutter_w
    row_stride = 1 + width * 3  # leading PNG filter byte 0 + RGB pixels

    def make_solid_row(rgb: bytes) -> bytearray:
        return bytearray(b"\x00" + rgb * width)

    header_row = make_solid_row(bg_header)
    # Three window dots + accent tab bar on header
    dot_colors = (bytes((224, 108, 117)), bytes((229, 192, 123)), bytes((152, 195, 121)))
    for di, dc in enumerate(dot_colors):
        x0 = 10 + di * 14
        if x0 + 6 < width:
            header_row[1 + x0 * 3 : 1 + (x0 + 6) * 3] = dc * 6
    tab_x0 = min(sidebar_w, width - 1)
    tab_x1 = min(tab_x0 + max(32, width // 5), width)
    header_row[1 + tab_x0 * 3 : 1 + tab_x1 * 3] = accent * (tab_x1 - tab_x0)

    border_row = make_solid_row(border)

    # Prebuild base editor row (sidebar | border | gutter | editor)
    base_editor_row = bytearray(row_stride)
    base_editor_row[0] = 0
    base_editor_row[1 : 1 + sidebar_w * 3] = bg_sidebar * sidebar_w
    if sidebar_w < width:
        base_editor_row[1 + sidebar_w * 3 : 1 + (sidebar_w + 1) * 3] = border
    if editor_x <= width and sidebar_w + 1 < editor_x:
        base_editor_row[1 + (sidebar_w + 1) * 3 : 1 + editor_x * 3] = bg_gutter * (editor_x - sidebar_w - 1)
    if editor_x < width:
        base_editor_row[1 + editor_x * 3 : row_stride] = bg_editor * (width - editor_x)

    base_term_row = make_solid_row(bg_term)

    raw = bytearray(row_stride * height)
    line_pitch = 14
    for y in range(height):
        dst = y * row_stride
        if y < header_h - 1:
            if 4 <= y <= header_h - 5:
                raw[dst : dst + row_stride] = header_row
            else:
                raw[dst : dst + row_stride] = make_solid_row(bg_header)
        elif y == header_h - 1 or y == term_y:
            raw[dst : dst + row_stride] = border_row
        elif y > term_y:
            row = bytearray(base_term_row)
            rel_y = y - term_y - 1
            if (rel_y % 12) in (3, 4, 5, 6):
                line_idx = rel_y // 12
                prompt_len = min(22, max(4, width // 20))
                row[1 + 12 * 3 : 1 + (12 + prompt_len) * 3] = accent * prompt_len
                bar_x0 = 12 + prompt_len + 8
                bar_len = ((line_idx * 73 + variant * 31 + 41) % max(16, width // 2)) + 16
                bar_x1 = min(width - 12, bar_x0 + bar_len)
                if bar_x1 > bar_x0:
                    col = tokens[(line_idx + variant) % len(tokens)]
                    row[1 + bar_x0 * 3 : 1 + bar_x1 * 3] = col * (bar_x1 - bar_x0)
            raw[dst : dst + row_stride] = row
        else:
            row = bytearray(base_editor_row)
            rel_y = y - header_h
            band = rel_y % line_pitch
            line_idx = rel_y // line_pitch
            if 3 <= band <= 8:
                # Sidebar file tree entry
                if line_idx % 2 == 0 or band in (4, 5, 6):
                    sb_indent = 8 + ((line_idx * 3 + variant) % 3) * 10
                    sb_len = 20 + ((line_idx * 29 + variant * 13) % max(12, sidebar_w - sb_indent - 8))
                    sb_x1 = min(sidebar_w - 4, sb_indent + sb_len)
                    if sb_x1 > sb_indent:
                        sb_col = accent if (line_idx % 7 == (variant % 7)) else bytes((140, 150, 168))
                        row[1 + sb_indent * 3 : 1 + sb_x1 * 3] = sb_col * (sb_x1 - sb_indent)
                # Line number tick in gutter
                gx0 = sidebar_w + 5
                gx1 = min(editor_x - 5, gx0 + max(6, gutter_w // 3))
                if gx1 > gx0:
                    row[1 + gx0 * 3 : 1 + gx1 * 3] = bytes((92, 99, 112)) * (gx1 - gx0)
                # Syntax-highlighted code tokens across the editor line
                indent = ((line_idx * 5 + variant * 2) % 4) * 16
                x = editor_x + 10 + indent
                n_toks = 3 + ((line_idx * 7 + variant) % 5)
                for ti in range(n_toks):
                    tlen = 12 + ((line_idx * 19 + ti * 37 + variant * 11) % 44)
                    x1 = min(width - 10, x + tlen)
                    if x1 <= x:
                        break
                    col = tokens[(line_idx + ti * 2 + variant) % len(tokens)]
                    row[1 + x * 3 : 1 + x1 * 3] = col * (x1 - x)
                    x = x1 + 6 + ((line_idx + ti) % 3) * 3
            raw[dst : dst + row_stride] = row

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Model architecture detection & offline repack artifact audit
# ---------------------------------------------------------------------------


def detect_model_arch_and_vocab(model_dir: Optional[str]) -> Tuple[str, int]:
    """Return (arch, vocab_size) matching src/cli_args.cpp detect_model_arch."""
    if not model_dir:
        return "unknown", 262144
    base = Path(model_dir)
    cfg_path = base / "config.json"
    params_path = base / "params.json"
    target = cfg_path if cfg_path.is_file() else (params_path if params_path.is_file() else None)
    if target is None:
        return "unknown", 262144
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unknown", 262144
    if not isinstance(data, dict):
        return "unknown", 262144
    vocab = int(
        data.get("vocab_size")
        or (data.get("text_config") or {}).get("vocab_size", 0)
        or 0
    )
    if target == params_path and any(k in data for k in ("gdp", "hybrid_layer_pattern", "dsa", "wide_residual")):
        return "mistral5", vocab or 262144
    raw_type = str(data.get("model_type") or (data.get("text_config") or {}).get("model_type") or "")
    if raw_type in ("mistral5", "nemochonk"):
        return "mistral5", vocab or 262144
    if raw_type in ("qwen4_moe", "qwen4_moe_text", "qwen3_5_moe"):
        return "qwen4_moe", vocab or 248320
    archs = data.get("architectures")
    if isinstance(archs, list):
        for a in archs:
            s = str(a)
            if "Mistral5" in s or "NemoChonk" in s:
                return "mistral5", vocab or 262144
            if "Qwen4" in s:
                return "qwen4_moe", vocab or 248320
    return "unknown", vocab or 262144


def inspect_repack_artifacts(model_dir: Optional[str]) -> Dict[str, Any]:
    """Inspect a checkpoint directory for offline repacked artifacts (e.g., experts2.ncx, .ncxmodel)."""
    if not model_dir:
        return {"repack_bytes": 0, "repack_files": [], "safetensors_bytes": 0, "safetensors_files": 0}
    base = Path(model_dir)
    if not base.is_dir():
        return {"repack_bytes": 0, "repack_files": [], "safetensors_bytes": 0, "safetensors_files": 0}
    repack_files: List[Dict[str, Any]] = []
    repack_bytes = 0
    st_bytes = 0
    st_count = 0
    for entry in sorted(base.iterdir()):
        try:
            if not entry.is_file() or entry.is_symlink():
                continue
            sz = entry.stat().st_size
        except OSError:
            continue
        name = entry.name
        if name.endswith(".safetensors"):
            st_bytes += sz
            st_count += 1
        elif (
            name.endswith(".ncx")
            or name.endswith(".ncxmodel")
            or name == ".extensa-expert-store.bin"
            or name.startswith("experts") and name.endswith(".bin")
        ):
            repack_bytes += sz
            repack_files.append({"name": name, "bytes": sz})
    return {
        "repack_bytes": repack_bytes,
        "repack_files": repack_files,
        "safetensors_bytes": st_bytes,
        "safetensors_files": st_count,
    }


# ---------------------------------------------------------------------------
# Client-side SSE streaming & server /metrics (/api/stats) normalization
# ---------------------------------------------------------------------------


@dataclass
class SseRequestResult:
    ttft_ms: float
    total_wall_s: float
    decode_wall_s: float
    tpot_ms: Optional[float]
    client_decode_tps: Optional[float]
    end_to_end_tps: float
    client_prefill_tps: Optional[float]
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    prefix_hit_pct: float
    output_chunks: int
    role_chunk_ms: Optional[float]
    finish_reason: str
    content: str
    reasoning_content: str
    tool_calls: List[Dict[str, Any]]
    server_metrics: Optional[Dict[str, Any]] = None


def parse_sse_data_line(raw_line: bytes) -> Optional[str]:
    """Extract payload from an SSE line, returning None for comments/blank/non-data lines."""
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line or line.startswith(":"):
        return None
    if line.startswith("data:"):
        payload = line[5:]
        if payload.startswith(" "):
            payload = payload[1:]
        return payload
    return None


def _delta_has_output(delta: Dict[str, Any]) -> bool:
    if delta.get("content"):
        return True
    if delta.get("reasoning_content"):
        return True
    if delta.get("reasoning"):
        return True
    tcs = delta.get("tool_calls")
    if isinstance(tcs, list) and len(tcs) > 0:
        return True
    return False


def _merge_streamed_tool_calls(
    acc: Dict[int, Dict[str, Any]],
    tc_deltas: List[Dict[str, Any]],
) -> None:
    for item in tc_deltas:
        if not isinstance(item, dict):
            continue
        idx = int(item.get("index", 0))
        entry = acc.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if item.get("id"):
            entry["id"] = str(item["id"])
        if item.get("type"):
            entry["type"] = str(item["type"])
        fn = item.get("function")
        if isinstance(fn, dict):
            if fn.get("name"):
                entry["function"]["name"] += str(fn["name"])
            if fn.get("arguments"):
                entry["function"]["arguments"] += str(fn["arguments"])


def stream_chat_completion(
    base_url: str,
    payload: Dict[str, Any],
    timeout_s: float = 900.0,
) -> SseRequestResult:
    """Send streaming POST /v1/chat/completions and measure exact client-side SSE TTFT/TPOT.

    Ignores SSE comment keepalives (`: keepalive`, `: prefilling ...`) AND role-only opening
    chunks (`delta: {"role": "assistant"}` with no generated text/reasoning/tool_calls) so
    NimbleChonk's pre-prefill role chunk and Extensa's post-prefill role chunk are timed
    identically at the first actual generated output token.
    """
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path_prefix = parsed.path.rstrip("/")
    path = f"{path_prefix}/v1/chat/completions"

    req_body = dict(payload)
    req_body["stream"] = True
    so = dict(req_body.get("stream_options") or {})
    so["include_usage"] = True
    req_body["stream_options"] = so
    body_bytes = json.dumps(req_body, ensure_ascii=False).encode("utf-8")

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        t_start = time.perf_counter()
        conn.request(
            "POST",
            path,
            body=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status} from {path}: {err_body[:500]}")

        t_role: Optional[float] = None
        t_first: Optional[float] = None
        t_last: Optional[float] = None
        output_chunks = 0
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_acc: Dict[int, Dict[str, Any]] = {}
        finish_reason = ""
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            data_str = parse_sse_data_line(raw_line)
            if data_str is None:
                continue
            now = time.perf_counter()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            if "error" in obj and obj["error"]:
                raise RuntimeError(f"in-stream server error: {obj['error']}")

            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                    cached_tokens = int(ptd["cached_tokens"])
                ctd = usage.get("completion_tokens_details")
                if isinstance(ctd, dict) and ctd.get("reasoning_tokens") is not None:
                    reasoning_tokens = int(ctd["reasoning_tokens"])

            choices = obj.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            c0 = choices[0]
            if not isinstance(c0, dict):
                continue
            fr = c0.get("finish_reason")
            if isinstance(fr, str) and fr:
                finish_reason = fr
            delta = c0.get("delta")
            if not isinstance(delta, dict):
                continue
            if _delta_has_output(delta):
                if t_first is None:
                    t_first = now
                t_last = now
                output_chunks += 1
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                if delta.get("reasoning_content"):
                    reasoning_parts.append(str(delta["reasoning_content"]))
                elif delta.get("reasoning"):
                    reasoning_parts.append(str(delta["reasoning"]))
                if isinstance(delta.get("tool_calls"), list):
                    _merge_streamed_tool_calls(tool_acc, delta["tool_calls"])
            elif delta.get("role") and t_role is None:
                t_role = now

        t_done = time.perf_counter()
    finally:
        conn.close()

    total_wall_s = max(t_done - t_start, 1e-9)
    ttft_s = (t_first - t_start) if t_first is not None else total_wall_s
    ttft_ms = ttft_s * 1000.0
    role_chunk_ms = ((t_role - t_start) * 1000.0) if t_role is not None else None
    eff_completion = completion_tokens if completion_tokens > 0 else output_chunks
    decode_wall_s = max((t_last - t_first), 0.0) if (t_first is not None and t_last is not None) else 0.0

    tpot_ms: Optional[float] = None
    client_decode_tps: Optional[float] = None
    if eff_completion >= 2 and decode_wall_s > 0.0:
        tpot_ms = (decode_wall_s * 1000.0) / float(eff_completion - 1)
        client_decode_tps = float(eff_completion - 1) / decode_wall_s

    end_to_end_tps = float(eff_completion) / total_wall_s
    uncached_prompt = max(0, prompt_tokens - cached_tokens)
    client_prefill_tps = (float(uncached_prompt) / ttft_s) if (uncached_prompt > 0 and ttft_s > 0.0) else None
    prefix_hit_pct = (100.0 * float(cached_tokens) / float(prompt_tokens)) if prompt_tokens > 0 else 0.0
    tool_calls = [tool_acc[k] for k in sorted(tool_acc.keys())]

    return SseRequestResult(
        ttft_ms=round(ttft_ms, 3),
        total_wall_s=round(total_wall_s, 6),
        decode_wall_s=round(decode_wall_s, 6),
        tpot_ms=round(tpot_ms, 4) if tpot_ms is not None else None,
        client_decode_tps=round(client_decode_tps, 3) if client_decode_tps is not None else None,
        end_to_end_tps=round(end_to_end_tps, 3),
        client_prefill_tps=round(client_prefill_tps, 2) if client_prefill_tps is not None else None,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=eff_completion,
        reasoning_tokens=reasoning_tokens,
        prefix_hit_pct=round(prefix_hit_pct, 2),
        output_chunks=output_chunks,
        role_chunk_ms=round(role_chunk_ms, 3) if role_chunk_ms is not None else None,
        finish_reason=finish_reason or "unknown",
        content="".join(content_parts),
        reasoning_content="".join(reasoning_parts),
        tool_calls=tool_calls,
    )


def http_json_request(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 15.0,
) -> Tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except ValueError:
            return exc.code, {"raw": body}


def fetch_server_metrics(engine: str, base_url: str, timeout_s: float = 10.0) -> Dict[str, Any]:
    """Fetch and normalize server metrics from Extensa `/metrics` or NimbleChonk `/api/stats`."""
    endpoints = ["/metrics"] if engine == "extensa" else ["/api/stats", "/api/metrics", "/metrics"]
    raw: Optional[Dict[str, Any]] = None
    for ep in endpoints:
        try:
            status, body = http_json_request(base_url.rstrip("/") + ep, timeout_s=timeout_s)
            if status == 200 and isinstance(body, dict):
                raw = body
                break
        except Exception:
            continue
    if raw is None:
        return {"available": False}
    return normalize_server_metrics(engine, raw)


def normalize_server_metrics(engine: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    """Map Extensa `/metrics` or NimbleChonk `/api/stats` into a common receipt schema."""
    out: Dict[str, Any] = {"available": True, "engine": engine}
    if engine == "extensa":
        recent = raw.get("recent_requests")
        last_req = recent[-1] if isinstance(recent, list) and recent else {}
        spec = raw.get("speculative") if isinstance(raw.get("speculative"), dict) else {}
        radix = raw.get("radix_prefix_cache") if isinstance(raw.get("radix_prefix_cache"), dict) else {}
        kv = raw.get("kv_pager") if isinstance(raw.get("kv_pager"), dict) else {}
        vis = raw.get("vision") if isinstance(raw.get("vision"), dict) else {}
        ec = raw.get("expert_cache") if isinstance(raw.get("expert_cache"), dict) else {}
        gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
        pt = int(last_req.get("prompt_toks", 0) or 0)
        ct = int(last_req.get("cached_toks", 0) or 0)
        ttft_ms = float(last_req.get("ttft_ms", 0.0) or 0.0)
        uncached = max(0, pt - ct)
        pf_tps = (uncached / (ttft_ms / 1000.0)) if (uncached > 0 and ttft_ms > 0.0) else None
        out.update(
            status=raw.get("status"),
            cuda_healthy=raw.get("cuda_healthy"),
            server_decode_tps=last_req.get("decode_tps"),
            server_prefill_tps=round(pf_tps, 2) if pf_tps is not None else None,
            server_ttft_ms=last_req.get("ttft_ms"),
            server_prompt_tokens=pt,
            server_cached_tokens=ct,
            server_gen_tokens=int(last_req.get("gen_toks", 0) or 0),
            server_cache_mode=last_req.get("cache_mode"),
            active_expert_slots=raw.get("active_expert_slots"),
            expert_decode_hit_pct=ec.get("decode_hit_rate_pct"),
            spec_enabled=spec.get("enabled"),
            spec_rounds=spec.get("rounds"),
            spec_drafted=spec.get("drafted"),
            spec_accepted=spec.get("accepted"),
            spec_avg_tokens_per_round=spec.get("avg_tokens_per_round"),
            radix_hits=radix.get("hits"),
            radix_misses=radix.get("misses"),
            radix_tokens_saved=radix.get("tokens_saved"),
            radix_disk_mib=radix.get("disk_mib"),
            kv_vram_pages=kv.get("vram_kv_pages"),
            kv_host_pages=kv.get("host_kv_pages"),
            kv_nvme_pages=kv.get("nvme_kv_pages"),
            kv_idx_pages=kv.get("vram_idx_pages"),
            vision_enabled=vis.get("enabled"),
            vision_device_mode=vis.get("device_mode"),
            vision_last_device=vis.get("last_device"),
            vision_images_encoded=vis.get("images_encoded"),
            vision_cache_hits=vis.get("cache_hits"),
            vision_lru_entries=vis.get("lru_entries"),
            vision_encode_ms=vis.get("last_encode_ms"),
            gpu_vram_used_mib=gpu.get("vram_phys_used_mib"),
        )
    else:
        last_req = raw.get("last") if isinstance(raw.get("last"), dict) else {}
        tiers = raw.get("tiers") if isinstance(raw.get("tiers"), dict) else {}
        cache = raw.get("cache") if isinstance(raw.get("cache"), dict) else {}
        vis = raw.get("vision") if isinstance(raw.get("vision"), dict) else {}
        out.update(
            status=raw.get("state"),
            cuda_healthy=(raw.get("state") != "error"),
            server_decode_tps=last_req.get("decode_tps"),
            server_prefill_tps=last_req.get("prefill_tps"),
            server_ttft_ms=(float(last_req["prefill_s"]) * 1000.0)
            if last_req.get("prefill_s") is not None
            else None,
            server_prompt_tokens=int(last_req.get("prompt_tokens", 0) or 0),
            server_cached_tokens=int(last_req.get("cached_tokens", 0) or 0),
            server_gen_tokens=int(last_req.get("gen_tokens", 0) or 0),
            server_cache_mode=last_req.get("cache_mode"),
            active_expert_slots=tiers.get("vram_slots"),
            ram_expert_slots=tiers.get("ram_slots"),
            expert_decode_hit_pct=tiers.get("vram_hit_pct"),
            radix_hits=None,
            radix_misses=None,
            radix_tokens_saved=(raw.get("totals") or {}).get("cached_tokens")
            if isinstance(raw.get("totals"), dict)
            else None,
            radix_disk_mib=cache.get("disk_used_mb"),
            vision_enabled=vis.get("enabled"),
            vision_device_mode=vis.get("kernel"),
            vision_last_device=vis.get("kernel"),
            vision_images_encoded=vis.get("encoded_total"),
            vision_cache_hits=None,
            vision_lru_entries=vis.get("cache_entries"),
            vision_encode_ms=vis.get("last_ms"),
            gpu_vram_used_mib=(float(tiers["vram_used_gb"]) * 1024.0)
            if tiers.get("vram_used_gb") is not None
            else None,
        )
    return out


def clear_server_prefix_cache(engine: str, base_url: str, timeout_s: float = 10.0) -> bool:
    """Best-effort clear of server RAM prefix/KV cache between independent regimes."""
    if engine == "extensa":
        endpoint, payload = "/v1/cache/clear", {"disk": False}
    else:
        endpoint, payload = "/api/cache/clear", {}
    try:
        status, _ = http_json_request(base_url.rstrip("/") + endpoint, payload=payload, timeout_s=timeout_s)
        return status == 200
    except Exception:
        return False


def tokenize_via_api(base_url: str, text: str, timeout_s: float = 30.0) -> Optional[Dict[str, Any]]:
    """Call POST /v1/tokenize if supported (Extensa uses `prompt`/`count`; NimbleChonk uses `text`/`token_count`)."""
    try:
        status, body = http_json_request(
            base_url.rstrip("/") + "/v1/tokenize",
            payload={"prompt": text, "text": text, "return_tokens": True},
            timeout_s=timeout_s,
        )
        if status == 200 and isinstance(body, dict):
            tokens = body.get("tokens")
            count = body.get("token_count")
            if count is None:
                count = body.get("count")
            if count is None and isinstance(tokens, list):
                count = len(tokens)
            return {
                "token_count": int(count) if count is not None else None,
                "tokens": [int(t) for t in tokens] if isinstance(tokens, list) else None,
            }
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Managed cold-start server lifecycle (Extensa & NimbleChonk)
# ---------------------------------------------------------------------------


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def parse_env_pairs(items: Sequence[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid env override {item!r} (expected KEY=VAL)")
        k, v = item.split("=", 1)
        if not k.strip():
            raise ValueError(f"empty env key in {item!r}")
        out[k.strip()] = v
    return out


@dataclass
class BenchConfig:
    engine: str = "extensa"
    extensa_bin: str = "./build/extensa"
    nimblechonk_bin: str = "nimblechonk"
    model: str = ""
    nimblechonk_model: Optional[str] = None
    dflash: Optional[str] = None
    dfly2: Optional[str] = None
    suites: Tuple[int, ...] = DEFAULT_SUITES
    quick: bool = False
    json_out: Optional[Path] = None
    md_out: Optional[Path] = None
    host: str = "127.0.0.1"
    port: int = 0
    ctx: int = 131072
    effort: str = "off"
    min_p: float = DEFAULT_MIN_P
    extensa_extra_args: str = ""
    nimblechonk_extra_args: str = ""
    extensa_env: Dict[str, str] = field(default_factory=dict)
    nimblechonk_env: Dict[str, str] = field(default_factory=dict)
    gold_26: Optional[Path] = None
    gold_2k: Optional[Path] = None
    ids_26: Optional[Path] = None
    ids_2k: Optional[Path] = None
    kld_vocab: Optional[int] = None
    kld_limit: float = DEFAULT_KLD_LIMIT
    kld_2k_limit: float = DEFAULT_KLD_LIMIT
    self_gold: bool = True
    self_gold_dense_mode: str = "hybrid"
    long_sizes: Tuple[int, ...] = DEFAULT_LONG_SIZES
    cooldown_sec: float = 2.0
    no_gpu_wait: bool = False
    request_timeout_s: float = 900.0
    startup_timeout_s: float = 300.0
    poll_interval_s: float = 0.25
    gpu_index: int = 0
    extensa_url: Optional[str] = None
    nimblechonk_url: Optional[str] = None
    suite3_disk_cache: bool = True

    def model_for(self, engine: str) -> str:
        if engine == "nimblechonk" and self.nimblechonk_model:
            return self.nimblechonk_model
        return self.model

    def engines_list(self) -> List[str]:
        if self.engine == "both":
            return ["extensa", "nimblechonk"]
        return [self.engine]


def build_serve_command(
    engine: str,
    cfg: BenchConfig,
    port: int,
    tmp_dir: Path,
    *,
    ctx: int,
    dflash_override: Optional[str] = None,
    disable_spec: bool = False,
    enable_disk_prefix_cache: bool = False,
    min_p_override: Optional[float] = None,
    extra_env: Optional[Dict[str, str]] = None,
    vram_headroom_mib: Optional[int] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Build exact cold-start serve argv and isolated environment for Extensa or NimbleChonk."""
    model_path = cfg.model_for(engine)
    if engine == "extensa":
        arch, _ = detect_model_arch_and_vocab(model_path)
        warm_profile = str(tmp_dir / "cold_warm_profile.bin")
        prefix_dir = str(tmp_dir / "prefix_cache")
        cmd = [
            cfg.extensa_bin,
            "serve",
            model_path,
            "--host",
            cfg.host,
            "--port",
            str(port),
            "--ctx",
            str(ctx),
            "--effort",
            cfg.effort,
            "--expert-profile",
            warm_profile,
            "--prefix-cache-dir",
            prefix_dir,
            "--prefix-cache-disk-mib",
            "2048" if enable_disk_prefix_cache else "0",
        ]
        eff_min_p = cfg.min_p if min_p_override is None else min_p_override
        if arch != "qwen4_moe" and eff_min_p > 0.0:
            cmd += ["--min-p", str(eff_min_p)]
        if disable_spec:
            if arch != "qwen4_moe":
                cmd += ["--spec-draft-k", "0", "--no-mtp"]
        else:
            drafter = dflash_override if dflash_override is not None else cfg.dflash
            if drafter:
                cmd += ["--dflash", drafter]
        if vram_headroom_mib is not None and "--vram-headroom" not in cfg.extensa_extra_args:
            cmd += ["--vram-headroom", str(vram_headroom_mib)]
        if cfg.extensa_extra_args:
            cmd += shlex.split(cfg.extensa_extra_args)
        env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
        if extra_env:
            env.update(extra_env)
        env.update(cfg.extensa_env)
        return cmd, env

    if engine == "nimblechonk":
        usage_path = str(tmp_dir / "cold_usage.bin")
        cmd = [
            cfg.nimblechonk_bin,
            "serve",
            "--ckpt",
            model_path,
            "--host",
            cfg.host,
            "--port",
            str(port),
            "--ctx",
            str(ctx),
            "--usage",
            usage_path,
            "--offline",
            "--no-auto-update",
            "--no-update-check",
        ]
        if enable_disk_prefix_cache:
            cmd += ["--disk-cache-dir", str(tmp_dir / "nc_disk_cache")]
        else:
            cmd += ["--no-disk-spillover"]
        if disable_spec:
            cmd += ["--dflash", "off", "--mtp-spec", "off"]
        else:
            drafter = dflash_override if dflash_override is not None else cfg.dflash
            if drafter:
                cmd += ["--dflash", drafter]
        if cfg.nimblechonk_extra_args:
            cmd += shlex.split(cfg.nimblechonk_extra_args)
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        env.update(cfg.nimblechonk_env)
        return cmd, env

    raise ValueError(f"unknown engine: {engine!r}")


class ManagedServer:
    """Context manager for an isolated cold-start inference server (or attached URL)."""

    def __init__(
        self,
        engine: str,
        cfg: BenchConfig,
        *,
        ctx: Optional[int] = None,
        dflash_override: Optional[str] = None,
        disable_spec: bool = False,
        enable_disk_prefix_cache: bool = False,
        min_p_override: Optional[float] = None,
        extra_env: Optional[Dict[str, str]] = None,
        vram_headroom_mib: Optional[int] = None,
    ) -> None:
        self.engine = engine
        self.cfg = cfg
        self.ctx = ctx if ctx is not None else cfg.ctx
        self.dflash_override = dflash_override
        self.disable_spec = disable_spec
        self.enable_disk_prefix_cache = enable_disk_prefix_cache
        self.min_p_override = min_p_override
        self.extra_env = extra_env
        self.vram_headroom_mib = vram_headroom_mib
        self.tmp_dir_obj: Optional[tempfile.TemporaryDirectory[str]] = None
        self.tmp_dir: Optional[Path] = None
        self.proc: Optional[subprocess.Popen[Any]] = None
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._stderr_lock = threading.Lock()
        self._stderr_thread: Optional[threading.Thread] = None
        self.cmd: List[str] = []
        self.url: str = ""
        self.pid: Optional[int] = None
        self.spawn_t: float = 0.0
        self.ready_t: float = 0.0
        self.launch_to_ready_s: float = 0.0
        self.io_at_spawn: Optional[ProcIoSnapshot] = None
        self.attached_external: bool = False

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                with self._stderr_lock:
                    self._stderr_lines.append(line)
        except OSError:
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def _attached_url(self) -> Optional[str]:
        if self.engine == "extensa" and self.cfg.extensa_url:
            return self.cfg.extensa_url.rstrip("/")
        if self.engine == "nimblechonk" and self.cfg.nimblechonk_url:
            return self.cfg.nimblechonk_url.rstrip("/")
        return None

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.cfg.startup_timeout_s
        last_err = ""
        health_url = self.url + "/health"
        while time.monotonic() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                tail = self.read_stderr_tail()
                raise RuntimeError(
                    f"{self.engine} exited during startup (rc={self.proc.returncode}):\n{tail}"
                )
            try:
                status, body = http_json_request(health_url, timeout_s=2.0)
                if status == 200:
                    if isinstance(body, dict):
                        st = str(body.get("status", "ok")).lower()
                        state = str(body.get("state", "ready")).lower()
                        if st != "error" and state != "loading":
                            return
                    else:
                        return
                last_err = f"HTTP {status} {body}"
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.15)
        tail = self.read_stderr_tail()
        raise RuntimeError(
            f"{self.engine} failed to become ready within {self.cfg.startup_timeout_s:.1f}s "
            f"(last={last_err}):\n{tail}"
        )

    def read_stderr_tail(self, max_lines: int = 30) -> str:
        with self._stderr_lock:
            return "\n".join(list(self._stderr_lines)[-max_lines:])

    def __enter__(self) -> "ManagedServer":
        ext_url = self._attached_url()
        if ext_url:
            self.attached_external = True
            self.url = ext_url
            self.spawn_t = time.perf_counter()
            self._wait_ready()
            self.ready_t = time.perf_counter()
            self.launch_to_ready_s = round(self.ready_t - self.spawn_t, 4)
            return self

        self.tmp_dir_obj = tempfile.TemporaryDirectory(prefix=f"bench-vs-nc-{self.engine}-")
        self.tmp_dir = Path(self.tmp_dir_obj.name)
        port = self.cfg.port if self.cfg.port > 0 else pick_free_port(self.cfg.host)
        self.url = f"http://{self.cfg.host}:{port}"
        self.cmd, env = build_serve_command(
            self.engine,
            self.cfg,
            port,
            self.tmp_dir,
            ctx=self.ctx,
            dflash_override=self.dflash_override,
            disable_spec=self.disable_spec,
            enable_disk_prefix_cache=self.enable_disk_prefix_cache,
            min_p_override=self.min_p_override,
            extra_env=self.extra_env,
            vram_headroom_mib=self.vram_headroom_mib,
        )
        self.spawn_t = time.perf_counter()
        try:
            # Drain stderr via an in-memory pipe so harness logging never inflates /proc/<pid>/io write_bytes.
            self.proc = subprocess.Popen(
                self.cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )
            with _ACTIVE_PROCS_LOCK:
                _ACTIVE_PROCS.append(self.proc)
            self.pid = self.proc.pid
            self.io_at_spawn = read_proc_io(self.pid)
            if self.proc.stderr is not None:
                self._stderr_thread = threading.Thread(
                    target=self._drain_stderr, args=(self.proc.stderr,), daemon=True
                )
                self._stderr_thread.start()
        except BaseException:
            self.cleanup()
            raise

        try:
            self._wait_ready()
        except BaseException:
            self.cleanup()
            raise
        self.ready_t = time.perf_counter()
        self.launch_to_ready_s = round(self.ready_t - self.spawn_t, 4)
        return self

    def cleanup(self) -> None:
        if self.proc is not None:
            _terminate_proc(self.proc, grace_s=8.0)
            with _ACTIVE_PROCS_LOCK:
                if self.proc in _ACTIVE_PROCS:
                    _ACTIVE_PROCS.remove(self.proc)
            self.proc = None
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
            self._stderr_thread = None
        if self.tmp_dir_obj is not None:
            self.tmp_dir_obj.cleanup()
            self.tmp_dir_obj = None
            self.tmp_dir = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


def cooldown_between_runs(cfg: BenchConfig, nvml: Optional[NvmlProbe]) -> None:
    if cfg.cooldown_sec > 0.0:
        time.sleep(cfg.cooldown_sec)
    if cfg.no_gpu_wait or nvml is None:
        return
    # Brief settle loop for GPU memory release after server teardown.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        sample = nvml.sample()
        if sample is None or sample.vram_used_mib is None:
            return
        if sample.vram_used_mib < 2500.0:
            return
        time.sleep(0.5)


# ---------------------------------------------------------------------------
# Pure-Python KLD fallback + eval_kld.py runner (Suite 6)
# ---------------------------------------------------------------------------


def _percentile_linear(sorted_vals: Sequence[float], pct: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_kld_f32_pure_python(
    gold_path: Path,
    cand_path: Path,
    vocab: int,
    *,
    gold_stride: int = 1,
    gold_offset: int = 0,
    limit: float = DEFAULT_KLD_LIMIT,
) -> Dict[str, Any]:
    """Zero-dependency pure-Python KLD evaluator matching tools/eval_kld.py math."""
    row_bytes = 4 * vocab
    g_sz = gold_path.stat().st_size
    c_sz = cand_path.stat().st_size
    g_rows, g_rem = divmod(g_sz, row_bytes)
    c_rows, c_rem = divmod(c_sz, row_bytes)
    if g_rem or c_rem:
        raise ValueError("incomplete float32 row in logits file")
    first = gold_offset + gold_stride - 1
    selected = list(range(first, g_rows, gold_stride))
    if len(selected) != c_rows or c_rows == 0:
        raise ValueError(f"row count mismatch: selected gold={len(selected)}, candidate={c_rows}")

    fmt = f"={vocab}f"
    kls: List[float] = []
    top1 = 0
    top5 = 0
    with gold_path.open("rb") as gf, cand_path.open("rb") as cf:
        for row_idx, g_idx in enumerate(selected):
            gf.seek(g_idx * row_bytes)
            p_raw = struct.unpack(fmt, gf.read(row_bytes))
            q_raw = struct.unpack(fmt, cf.read(row_bytes))
            p_max = p_raw[0]
            winner = 0
            q_max = q_raw[0]
            for i, pv in enumerate(p_raw):
                if not math.isfinite(pv):
                    raise ValueError(f"nonfinite gold logit at row {row_idx}")
                if pv > p_max:
                    p_max = pv
                    winner = i
            for qv in q_raw:
                if not math.isfinite(qv):
                    raise ValueError(f"nonfinite candidate logit at row {row_idx}")
                if qv > q_max:
                    q_max = qv
            q_win = q_raw[winner]
            rank = 0
            for i, qv in enumerate(q_raw):
                if qv > q_win or (qv == q_win and i < winner):
                    rank += 1
            if rank == 0:
                top1 += 1
            if rank < 5:
                top5 += 1

            z_p = 0.0
            z_q = 0.0
            weighted_diff = 0.0
            for pv, qv in zip(p_raw, q_raw):
                ps = pv - p_max
                qs = qv - q_max
                ep = math.exp(ps)
                z_p += ep
                z_q += math.exp(qs)
                weighted_diff += ep * (ps - qs)
            kl = weighted_diff / z_p + (math.log(z_q) - math.log(z_p))
            if not math.isfinite(kl):
                raise ValueError(f"nonfinite KL at row {row_idx}")
            kls.append(max(0.0, kl))

    s_kls = sorted(kls)
    mean_kl = sum(kls) / len(kls)
    return {
        "rows": len(kls),
        "vocab": vocab,
        "kld": mean_kl,
        "p95": _percentile_linear(s_kls, 95.0),
        "max": s_kls[-1],
        "top1_pct": 100.0 * top1 / len(kls),
        "top5_pct": 100.0 * top5 / len(kls),
        "limit": limit,
        "evaluator": "pure_python",
    }


def evaluate_kld(
    gold_path: Path,
    cand_path: Path,
    vocab: int,
    *,
    limit: float = DEFAULT_KLD_LIMIT,
    gold_stride: int = 1,
    gold_offset: int = 0,
    eval_script: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run tools/eval_kld.py when numpy is available, falling back to pure-Python evaluator."""
    script = eval_script or (Path(__file__).resolve().parent / "eval_kld.py")
    if script.is_file():
        cmd = [
            sys.executable,
            str(script),
            str(gold_path),
            str(cand_path),
            "--vocab",
            str(vocab),
            "--limit",
            str(limit),
            "--gold-stride",
            str(gold_stride),
            "--gold-offset",
            str(gold_offset),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode in (0, 1) and proc.stdout.strip():
            try:
                res = json.loads(proc.stdout)
                res["evaluator"] = "eval_kld.py"
                res["passed"] = bool(res["kld"] <= limit)
                return res
            except ValueError:
                pass
    res = compute_kld_f32_pure_python(
        gold_path,
        cand_path,
        vocab,
        gold_stride=gold_stride,
        gold_offset=gold_offset,
        limit=limit,
    )
    res["passed"] = bool(res["kld"] <= limit)
    return res


# ---------------------------------------------------------------------------
# Suite 3 agentic transcript builder & Suite 4 unseen code corpus generator
# ---------------------------------------------------------------------------


def reorder_json_object_keys(raw_json: str, rotate_by: int = 1) -> str:
    """Deterministically rotate top-level keys of a JSON object string (semantic no-op)."""
    try:
        obj = json.loads(raw_json)
    except ValueError:
        return raw_json
    if not isinstance(obj, dict) or len(obj) < 2:
        return raw_json
    keys = list(obj.keys())
    shift = rotate_by % len(keys)
    if shift == 0:
        shift = 1
    rotated = keys[shift:] + keys[:shift]
    return json.dumps({k: obj[k] for k in rotated}, separators=(",", ":"))


def sanitize_streamed_tool_calls(tool_calls: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Filter streamed tool_calls to valid OpenAI entries with valid JSON-object arguments.

    Prevents truncated tool calls (cut off by max_tokens) from causing HTTP 400 on subsequent
    multi-turn replay requests.
    """
    valid: List[Dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        raw_args = str(fn.get("arguments") or "")
        if not name:
            continue
        try:
            parsed = json.loads(raw_args)
        except ValueError:
            continue
        if not isinstance(parsed, dict):
            continue
        valid.append(
            {
                "id": str(tc.get("id") or f"call_sanitized_{idx}"),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(parsed, separators=(",", ":"))},
            }
        )
    return valid


def build_agentic_turn_plan(num_turns: int = 50, quick: bool = False) -> List[Dict[str, Any]]:
    """Construct a deterministic agentic coding replay plan covering all 5 required turn patterns.

    Patterns included:
      - unified_diff: multi-hunk unified diffs + code review/application
      - write_file_edit: full `write_file` JSON tool call & file rewrite edits
      - stripped_think: strips historical `reasoning_content` from earlier assistant turns
      - reordered_tool_args: permutes JSON argument keys of prior assistant `tool_calls`
      - last_turn_tool_rewrite: rewrites the immediately preceding tool call to an unknown/renamed
        tool (5 times in 50-turn full mode, 1 time in quick mode)
    """
    n = 8 if quick else max(10, num_turns)
    if quick:
        kinds = [
            "normal",
            "write_file_edit",
            "stripped_think",
            "reordered_tool_args",
            "unified_diff",
            "last_turn_tool_rewrite",
            "stripped_think",
            "unified_diff",
        ][:n]
    else:
        # Place exactly 5 last_turn_tool_rewrite turns spread through the 50-turn session.
        rewrite_turns = {11, 21, 31, 41, 47}
        kinds = []
        for idx in range(n):
            if idx == 0:
                kinds.append("normal")
            elif idx in rewrite_turns:
                kinds.append("last_turn_tool_rewrite")
            elif idx % 5 == 1:
                kinds.append("write_file_edit")
            elif idx % 5 == 2:
                kinds.append("stripped_think")
            elif idx % 5 == 3:
                kinds.append("reordered_tool_args")
            elif idx % 5 == 4:
                kinds.append("unified_diff")
            else:
                kinds.append("normal")

    plan: List[Dict[str, Any]] = []
    for t_idx, kind in enumerate(kinds):
        mod_id = f"kv_ring_{t_idx:02d}"
        file_path = f"src/core/{mod_id}.hpp"
        diff_block = (
            f"```diff\n"
            f"--- a/{file_path}\n"
            f"+++ b/{file_path}\n"
            f"@@ -18,7 +18,12 @@ struct PageRingBuffer_{t_idx:02d} {{\n"
            f"     uint32_t head = 0;\n"
            f"     uint32_t tail = 0;\n"
            f"-    uint32_t capacity = 64;\n"
            f"+    uint32_t capacity = {64 + (t_idx % 4) * 32};\n"
            f"+    uint64_t generation = {100 + t_idx}ull;\n"
            f"     bool push_slot(uint32_t page_id) noexcept {{\n"
            f"-        if ((head + 1) % capacity == tail) return false;\n"
            f"+        const uint32_t next = (head + 1u) & (capacity - 1u);\n"
            f"+        if (next == tail) return false;\n"
            f"         slots[head] = page_id;\n"
            f"-        head = (head + 1) % capacity;\n"
            f"+        head = next;\n"
            f"         return true;\n"
            f"     }}\n"
            f" }};\n"
            f"```"
        )
        file_body = (
            f"#pragma once\n#include <cstdint>\n\n"
            f"struct SlotWindow_{t_idx:02d} {{\n"
            f"    uint32_t cap = {128 + t_idx * 4}u;\n"
            f"    uint32_t count = 0u;\n"
            f"    uint64_t checksum(uint64_t seed) const noexcept {{\n"
            f"        return (seed ^ (uint64_t(cap) << 16)) + uint64_t(count) * 1315423911ull;\n"
            f"    }}\n"
            f"}};\n"
        )
        if kind == "write_file_edit":
            prompt = (
                f"Turn {t_idx + 1}: Prepare an updated version of `{file_path}` using `write_file` "
                f"with power-of-two masking and overflow guard for window {t_idx}, then briefly explain "
                f"the invariant."
            )
        elif kind == "unified_diff":
            prompt = (
                f"Turn {t_idx + 1}: Review this unified diff for `{file_path}` and emit a minimal "
                f"follow-up diff adding a wrap-around unit test:\n{diff_block}"
            )
        elif kind == "stripped_think":
            prompt = (
                f"Turn {t_idx + 1}: Continuing from the prior edit (client compacted earlier reasoning), "
                f"list the exact boundary conditions when `head == capacity - 1` and `tail == 0`."
            )
        elif kind == "reordered_tool_args":
            prompt = (
                f"Turn {t_idx + 1}: Verify the tool call arguments written in the prior step are "
                f"semantically complete and suggest one assertion to catch unaligned capacities."
            )
        elif kind == "last_turn_tool_rewrite":
            prompt = (
                f"Turn {t_idx + 1}: The previous tool call failed because the rewritten tool name "
                f"was unrecognized; recover by describing the exact `edit_file` replacement for `{file_path}`."
            )
        else:
            prompt = (
                f"Turn {t_idx + 1}: Summarize the current invariants across the ring buffer modules "
                f"edited so far and identify the next file to harden."
            )
        plan.append(
            {
                "turn": t_idx + 1,
                "kind": kind,
                "file_path": file_path,
                "file_body": file_body,
                "prompt": prompt,
            }
        )
    return plan


def generate_unseen_code_corpus(min_chars: int, seed: int = 20261231) -> str:
    """Generate a deterministic, non-repetitive synthetic C++20/Python code corpus for Suite 4.

    Every module has unique identifiers, distinct algorithms, constants, and comments so
    tokenizer ratios are realistic and suffix/prefix caches never see repeated slices.
    """
    chunks: List[str] = []
    total = 0
    mod_idx = 0
    state = seed & 0xFFFFFFFFFFFFFFFF

    def nxt_u32() -> int:
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (state >> 32) & 0xFFFFFFFF

    domains = (
        "scheduler",
        "kv_pager",
        "radix_index",
        "ring_transport",
        "bitmap_alloc",
        "crc_journal",
        "tensor_arena",
        "io_batcher",
    )
    while total < min_chars:
        dom = domains[mod_idx % len(domains)]
        a, b, c = nxt_u32() % 997 + 17, nxt_u32() % 4096 + 64, nxt_u32() % 65521 + 3
        if mod_idx % 2 == 0:
            block = (
                f"// Module {mod_idx:05d}: {dom}_unit_{mod_idx:05d}.hpp (seed={a:#x})\n"
                f"namespace bench_{dom}_{mod_idx:05d} {{\n"
                f"struct MetricFrame_{mod_idx:05d} {{\n"
                f"    uint64_t epoch = {a}ull;\n"
                f"    uint32_t stride = {b}u;\n"
                f"    uint32_t salt = {c}u;\n"
                f"    float weight_scale = {((a % 100) + 1) / 100.0:.4f}f;\n"
                f"}};\n"
                f"inline uint64_t fold_window_{mod_idx:05d}(const uint32_t* data, size_t n, uint64_t acc) noexcept {{\n"
                f"    for (size_t i = 0; i < n; ++i) {{\n"
                f"        const uint64_t mixed = (uint64_t(data[i]) ^ {c}ull) * {a * 2 + 1}ull;\n"
                f"        acc = ((acc << 7) | (acc >> 57)) ^ mixed ^ (i * {b}ull);\n"
                f"    }}\n"
                f"    return acc;\n"
                f"}}\n"
                f"inline bool validate_quota_{mod_idx:05d}(uint32_t used, uint32_t limit, uint32_t headroom) noexcept {{\n"
                f"    if (limit <= headroom) return used == 0u;\n"
                f"    return used + headroom <= limit && (used % {(a % 15) + 1}u) <= {(b % 15) + 1}u;\n"
                f"}}\n"
                f"}} // namespace bench_{dom}_{mod_idx:05d}\n\n"
            )
        else:
            block = (
                f"# Module {mod_idx:05d}: {dom}_pipeline_{mod_idx:05d}.py (salt={c})\n"
                f"class WindowTracker_{mod_idx:05d}:\n"
                f'    """Track sliding latencies and watermark budgets for {dom} segment {mod_idx}."""\n'
                f"    def __init__(self, cap: int = {b}, bias: int = {a}) -> None:\n"
                f"        self.cap = max(8, cap)\n"
                f"        self.bias = bias\n"
                f"        self.samples: list[int] = []\n"
                f"    def record_{mod_idx:05d}(self, value: int, weight: int = {(c % 7) + 1}) -> int:\n"
                f"        adjusted = ((value ^ {c}) + self.bias * weight) & 0x7FFFFFFF\n"
                f"        self.samples.append(adjusted)\n"
                f"        if len(self.samples) > self.cap:\n"
                f"            del self.samples[0]\n"
                f"        return sum(self.samples) // len(self.samples)\n\n"
            )
        chunks.append(block)
        total += len(block)
        mod_idx += 1
    return "".join(chunks)


# ---------------------------------------------------------------------------
# Statistical helpers (ratio-of-sums + ABBA drift-canceled pairing)
# ---------------------------------------------------------------------------


def ratio_of_sums_tps(results: Sequence[SseRequestResult]) -> Dict[str, Optional[float]]:
    """Compute exact ratio-of-sums client & end-to-end throughput (never mean of ratios)."""
    dec_toks = 0
    dec_s = 0.0
    e2e_toks = 0
    e2e_s = 0.0
    ttfts: List[float] = []
    tpots: List[float] = []
    for r in results:
        e2e_toks += r.completion_tokens
        e2e_s += r.total_wall_s
        ttfts.append(r.ttft_ms)
        if r.completion_tokens >= 2 and r.decode_wall_s > 0.0:
            dec_toks += r.completion_tokens - 1
            dec_s += r.decode_wall_s
        if r.tpot_ms is not None:
            tpots.append(r.tpot_ms)
    return {
        "n_requests": len(results),
        "total_completion_tokens": e2e_toks,
        "client_decode_tps": round(dec_toks / dec_s, 3) if (dec_toks > 0 and dec_s > 0.0) else None,
        "end_to_end_tps": round(e2e_toks / e2e_s, 3) if (e2e_toks > 0 and e2e_s > 0.0) else None,
        "median_ttft_ms": round(statistics.median(ttfts), 3) if ttfts else None,
        "median_tpot_ms": round(statistics.median(tpots), 4) if tpots else None,
    }


def summarize_abba_quad(
    quad_values: Sequence[Tuple[str, Optional[float]]],
) -> Optional[Dict[str, float]]:
    """Pair [A1, B1, B2, A2] arms into (A1, B1) and (A2, B2) to cancel linear thermal drift.

    Returns B - A (and A - B speedup ratio) so positive delta_a_vs_b means A (Extensa) is higher.
    """
    if len(quad_values) != 4:
        raise ValueError(f"expected 4 ABBA arms, got {len(quad_values)}")
    (la1, a1), (lb1, b1), (lb2, b2), (la2, a2) = quad_values
    if (la1, lb1, lb2, la2) != ("A", "B", "B", "A"):
        raise ValueError(f"expected ABBA label sequence, got {[la1, lb1, lb2, la2]}")
    pairs = [(a1, b1), (a2, b2)]
    valid = [(av, bv) for av, bv in pairs if av is not None and bv is not None]
    if not valid:
        return None
    a_vals = [av for av, _ in valid]
    b_vals = [bv for _, bv in valid]
    deltas_a_minus_b = [av - bv for av, bv in valid]
    pct_a_vs_b = [100.0 * (av - bv) / bv for av, bv in valid if bv != 0.0]
    ratios_a_over_b = [av / bv for av, bv in valid if bv > 0.0]
    return {
        "n_pairs": len(valid),
        "a_median": round(statistics.median(a_vals), 3),
        "b_median": round(statistics.median(b_vals), 3),
        "delta_a_minus_b_median": round(statistics.median(deltas_a_minus_b), 3),
        "delta_a_minus_b_min": round(min(deltas_a_minus_b), 3),
        "delta_a_minus_b_max": round(max(deltas_a_minus_b), 3),
        "pct_a_vs_b_median": round(statistics.median(pct_a_vs_b), 2) if pct_a_vs_b else 0.0,
        "speedup_a_over_b": round(statistics.median(ratios_a_over_b), 3) if ratios_a_over_b else 0.0,
    }


# ---------------------------------------------------------------------------
# Suite 1: Exact bench_api.py Parity
# ---------------------------------------------------------------------------


def run_suite_1_parity(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    max_tokens = 64 if cfg.quick else 256
    warmup_passes = 1 if cfg.quick else 3
    measured_passes = 2 if cfg.quick else 5
    total_passes = warmup_passes + measured_passes
    ctx = min(cfg.ctx, 16384) if cfg.quick else min(cfg.ctx, 32768)

    workloads_out: Dict[str, Any] = {}
    with ManagedServer(engine, cfg, ctx=ctx, enable_disk_prefix_cache=False) as srv:
        with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin:
            for name, prompt in SUITE1_WORKLOADS.items():
                passes_data: List[Dict[str, Any]] = []
                for p_idx in range(total_passes):
                    payload = {
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        "seed": 42,
                    }
                    res = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                    smet = fetch_server_metrics(engine, srv.url)
                    res.server_metrics = smet
                    passes_data.append(
                        {
                            "pass": p_idx + 1,
                            "ttft_ms": res.ttft_ms,
                            "tpot_ms": res.tpot_ms,
                            "client_decode_tps": res.client_decode_tps,
                            "end_to_end_tps": res.end_to_end_tps,
                            "server_decode_tps": smet.get("server_decode_tps"),
                            "prompt_tokens": res.prompt_tokens,
                            "cached_tokens": res.cached_tokens,
                            "completion_tokens": res.completion_tokens,
                            "finish_reason": res.finish_reason,
                        }
                    )
                cold = passes_data[0]
                warm_slice = passes_data[warmup_passes:]
                warm_client = [x["client_decode_tps"] for x in warm_slice if x["client_decode_tps"] is not None]
                warm_server = [
                    float(x["server_decode_tps"])
                    for x in warm_slice
                    if x["server_decode_tps"] is not None and float(x["server_decode_tps"]) > 0.0
                ]
                warm_ttft = [x["ttft_ms"] for x in warm_slice]
                workloads_out[name] = {
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
                    "cold_pass_1": cold,
                    "warm_passes_range": f"{warmup_passes + 1}-{total_passes}",
                    "warm_client_decode_tps_median": round(statistics.median(warm_client), 3) if warm_client else None,
                    "warm_client_decode_tps_min": round(min(warm_client), 3) if warm_client else None,
                    "warm_client_decode_tps_max": round(max(warm_client), 3) if warm_client else None,
                    "warm_server_decode_tps_median": round(statistics.median(warm_server), 3) if warm_server else None,
                    "warm_server_decode_tps_min": round(min(warm_server), 3) if warm_server else None,
                    "warm_server_decode_tps_max": round(max(warm_server), 3) if warm_server else None,
                    "warm_ttft_ms_median": round(statistics.median(warm_ttft), 3) if warm_ttft else None,
                    "passes": passes_data,
                }
        final_metrics = fetch_server_metrics(engine, srv.url)
        launch_s = srv.launch_to_ready_s

    return {
        "suite": 1,
        "name": "bench_api_parity",
        "engine": engine,
        "mode": "quick" if cfg.quick else "full",
        "max_tokens": max_tokens,
        "warmup_passes": warmup_passes,
        "measured_passes": measured_passes,
        "launch_to_ready_s": launch_s,
        "workloads": workloads_out,
        "resources": asdict(rwin.summary),
        "server_metrics_end": final_metrics,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite 2: Live Unseen Multi-Prompt (T=1.0 min_p=0.005 & T=0, interleaved A/B/B/A)
# ---------------------------------------------------------------------------


def _select_suite2_prompts(quick: bool) -> List[Dict[str, str]]:
    if not quick:
        return list(SUITE2_PROMPTS)
    # 1 prompt from each category (prose, coding, math)
    by_cat: Dict[str, Dict[str, str]] = {}
    for p in SUITE2_PROMPTS:
        by_cat.setdefault(p["category"], p)
    return [by_cat["prose"], by_cat["coding"], by_cat["math"]]


def _run_suite2_arm(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
    prompts: Sequence[Dict[str, str]],
    max_tokens: int,
) -> Dict[str, Any]:
    regimes = (
        ("t1_minp", 1.0, cfg.min_p),
        ("t0_greedy", 0.0, 0.0),
    )
    ctx = min(cfg.ctx, 16384) if cfg.quick else min(cfg.ctx, 32768)
    regimes_out: Dict[str, Any] = {}
    with ManagedServer(engine, cfg, ctx=ctx, enable_disk_prefix_cache=False, min_p_override=cfg.min_p) as srv:
        with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin:
            for reg_idx, (reg_name, temp, min_p) in enumerate(regimes):
                if reg_idx > 0:
                    clear_server_prefix_cache(engine, srv.url)
                req_results: List[SseRequestResult] = []
                rows: List[Dict[str, Any]] = []
                cat_buckets: Dict[str, List[SseRequestResult]] = {}
                for idx, item in enumerate(prompts):
                    payload: Dict[str, Any] = {
                        "messages": [{"role": "user", "content": item["prompt"]}],
                        "temperature": temp,
                        "top_p": 1.0,
                        "max_tokens": max_tokens,
                        "seed": 42 + idx,
                    }
                    if min_p > 0.0:
                        payload["min_p"] = min_p
                    res = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                    smet = fetch_server_metrics(engine, srv.url)
                    req_results.append(res)
                    cat_buckets.setdefault(item["category"], []).append(res)
                    rows.append(
                        {
                            "id": item["id"],
                            "category": item["category"],
                            "ttft_ms": res.ttft_ms,
                            "tpot_ms": res.tpot_ms,
                            "client_decode_tps": res.client_decode_tps,
                            "end_to_end_tps": res.end_to_end_tps,
                            "server_decode_tps": smet.get("server_decode_tps"),
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "finish_reason": res.finish_reason,
                        }
                    )
                by_category = {cat: ratio_of_sums_tps(bucket) for cat, bucket in sorted(cat_buckets.items())}
                regimes_out[reg_name] = {
                    "temperature": temp,
                    "min_p": min_p,
                    "overall": ratio_of_sums_tps(req_results),
                    "by_category": by_category,
                    "prompts": rows,
                }
        launch_s = srv.launch_to_ready_s
    return {
        "engine": engine,
        "launch_to_ready_s": launch_s,
        "regimes": regimes_out,
        "resources": asdict(rwin.summary),
    }


def run_suite_2_unseen_multiprompt(
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    prompts = _select_suite2_prompts(cfg.quick)
    max_tokens = 64 if cfg.quick else 512

    if cfg.engine == "both":
        # Interleaved A/B/B/A cold-start schedule to cancel linear thermal drift.
        schedule = [("A", "extensa"), ("B", "nimblechonk"), ("B", "nimblechonk"), ("A", "extensa")]
        arms: List[Dict[str, Any]] = []
        for idx, (label, eng) in enumerate(schedule):
            if idx > 0:
                cooldown_between_runs(cfg, nvml)
            arm_res = _run_suite2_arm(eng, cfg, nvml, prompts, max_tokens)
            arm_res["abba_label"] = label
            arm_res["arm_index"] = idx
            arms.append(arm_res)

        paired: Dict[str, Any] = {}
        for reg_name in ("t1_minp", "t0_greedy"):
            overall_quad = [
                (a["abba_label"], a["regimes"][reg_name]["overall"]["client_decode_tps"])
                for a in arms
            ]
            cats = sorted({p["category"] for p in prompts})
            by_cat_paired: Dict[str, Any] = {}
            for cat in cats:
                cat_quad = [
                    (a["abba_label"], a["regimes"][reg_name]["by_category"][cat]["client_decode_tps"])
                    for a in arms
                ]
                by_cat_paired[cat] = summarize_abba_quad(cat_quad)
            paired[reg_name] = {
                "overall_client_decode_tps": summarize_abba_quad(overall_quad),
                "by_category_client_decode_tps": by_cat_paired,
            }

        return {
            "suite": 2,
            "name": "live_unseen_multiprompt",
            "mode": "quick" if cfg.quick else "full",
            "interleaved": "ABBA",
            "prompt_count": len(prompts),
            "max_tokens": max_tokens,
            "arms": arms,
            "paired_abba": paired,
            "passed": True,
        }

    single = _run_suite2_arm(cfg.engine, cfg, nvml, prompts, max_tokens)
    return {
        "suite": 2,
        "name": "live_unseen_multiprompt",
        "mode": "quick" if cfg.quick else "full",
        "interleaved": "single",
        "prompt_count": len(prompts),
        "max_tokens": max_tokens,
        "engines": {cfg.engine: single},
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite 3: 50-Turn Agentic Coding & Code-Edit Replay
# ---------------------------------------------------------------------------


def run_suite_3_agentic_replay(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    plan = build_agentic_turn_plan(num_turns=50, quick=cfg.quick)
    max_tokens = 32 if cfg.quick else 128
    ctx = min(cfg.ctx, 16384) if cfg.quick else max(cfg.ctx, 32768)

    system_msg = (
        "You are an autonomous C++20/Python systems coding agent. Keep replies concise, "
        "emit exact unified diffs or tool calls when requested, and preserve strict invariants."
    )
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_msg}]
    turns_out: List[Dict[str, Any]] = []
    # Track indices of assistant messages with tool calls so later turns can reorder args or rewrite.
    tool_call_msg_indices: List[int] = []
    reordered_count = 0
    stripped_think_count = 0
    rewrite_count = 0

    with ManagedServer(
        engine,
        cfg,
        ctx=ctx,
        enable_disk_prefix_cache=cfg.suite3_disk_cache,
    ) as srv:
        cache_dir = (srv.tmp_dir / ("prefix_cache" if engine == "extensa" else "nc_disk_cache")) if srv.tmp_dir else None
        with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin:
            for item in plan:
                turn_no = item["turn"]
                kind = item["kind"]

                # Apply client-side history mutations before sending the turn.
                if kind == "stripped_think":
                    # Simulate Pi / Claude-Code / OpenCode stripping prior [THINK] / reasoning_content.
                    for m in messages:
                        if m.get("role") == "assistant" and "reasoning_content" in m:
                            del m["reasoning_content"]
                    stripped_think_count += 1
                elif kind == "reordered_tool_args" and tool_call_msg_indices:
                    target_idx = tool_call_msg_indices[-1]
                    tcs = messages[target_idx].get("tool_calls") or []
                    for tc in tcs:
                        fn = tc.get("function")
                        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                            fn["arguments"] = reorder_json_object_keys(fn["arguments"], rotate_by=1)
                    reordered_count += 1
                elif kind == "last_turn_tool_rewrite":
                    # Rewrite the most recent tool exchange into an unknown-tool rewrite before this turn.
                    if tool_call_msg_indices:
                        target_idx = tool_call_msg_indices[-1]
                        tcs = messages[target_idx].get("tool_calls") or []
                        if tcs:
                            tcs[0]["function"]["name"] = f"unknown_rewrite_tool_{rewrite_count + 1}"
                        if target_idx + 1 < len(messages) and messages[target_idx + 1].get("role") == "tool":
                            messages[target_idx + 1]["content"] = (
                                f"error: unknown tool '{tcs[0]['function']['name']}' after client rewrite"
                            )
                    else:
                        call_id = f"call_rewrite_{turn_no}"
                        messages.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": call_id,
                                        "type": "function",
                                        "function": {
                                            "name": f"unknown_rewrite_tool_{rewrite_count + 1}",
                                            "arguments": json.dumps(
                                                {"path": item["file_path"], "mode": "patch"},
                                                separators=(",", ":"),
                                            ),
                                        },
                                    }
                                ],
                            }
                        )
                        tool_call_msg_indices.append(len(messages) - 1)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": "error: tool not found",
                            }
                        )
                    rewrite_count += 1

                messages.append({"role": "user", "content": item["prompt"]})
                payload = {
                    "messages": messages,
                    "tools": AGENTIC_TOOLS,
                    "tool_choice": "auto",
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "seed": 42,
                }
                res = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                smet = fetch_server_metrics(engine, srv.url)

                # Append actual model reply to keep KV/Radix prefix chain authentic.
                valid_tcs = sanitize_streamed_tool_calls(res.tool_calls)
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": res.content if (res.content or valid_tcs) else "(acknowledged)",
                }
                if res.reasoning_content:
                    assistant_msg["reasoning_content"] = res.reasoning_content
                if valid_tcs:
                    assistant_msg["tool_calls"] = valid_tcs
                    messages.append(assistant_msg)
                    tool_call_msg_indices.append(len(messages) - 1)
                    for tc in valid_tcs:
                        tc_id = tc.get("id") or f"call_live_{turn_no}"
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": f"ok: applied {tc.get('function', {}).get('name', 'tool')}",
                            }
                        )
                elif kind == "write_file_edit":
                    # Follow up with a realistic deterministic write_file JSON tool call + result
                    # so subsequent turns always have multi-key JSON args to reorder & test.
                    messages.append(assistant_msg)
                    call_id = f"call_wf_{turn_no}"
                    wf_args = json.dumps(
                        {
                            "path": item["file_path"],
                            "content": item["file_body"],
                            "mode": "atomic",
                        },
                        separators=(",", ":"),
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Apply the `write_file` update to `{item['file_path']}` now.",
                        }
                    )
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": f"Writing verified buffer update to {item['file_path']}.",
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": "write_file", "arguments": wf_args},
                                }
                            ],
                        }
                    )
                    tool_call_msg_indices.append(len(messages) - 1)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": f"wrote {len(item['file_body'])} bytes to {item['file_path']}",
                        }
                    )
                else:
                    messages.append(assistant_msg)

                turns_out.append(
                    {
                        "turn": turn_no,
                        "kind": kind,
                        "ttft_ms": res.ttft_ms,
                        "total_wall_ms": round(res.total_wall_s * 1000.0, 2),
                        "tpot_ms": res.tpot_ms,
                        "client_decode_tps": res.client_decode_tps,
                        "server_decode_tps": smet.get("server_decode_tps"),
                        "prompt_tokens": res.prompt_tokens,
                        "cached_tokens": res.cached_tokens,
                        "prefix_hit_pct": res.prefix_hit_pct,
                        "completion_tokens": res.completion_tokens,
                        "cache_mode": smet.get("server_cache_mode"),
                    }
                )

        final_metrics = fetch_server_metrics(engine, srv.url)
        disk_cache_bytes = dir_bytes(cache_dir) if cache_dir is not None else 0
        launch_s = srv.launch_to_ready_s

    # Aggregate prefix hit % (excluding turn 1 which is always cold) and per-kind breakdowns.
    warm_turns = turns_out[1:] if len(turns_out) > 1 else turns_out
    tot_prompt_warm = sum(t["prompt_tokens"] for t in warm_turns)
    tot_cached_warm = sum(t["cached_tokens"] for t in warm_turns)
    agg_prefix_hit_pct = round(100.0 * tot_cached_warm / tot_prompt_warm, 2) if tot_prompt_warm > 0 else 0.0
    latencies_ms = [t["total_wall_ms"] for t in turns_out]
    by_kind: Dict[str, Dict[str, Any]] = {}
    for k in sorted({t["kind"] for t in turns_out}):
        sub = [t for t in turns_out if t["kind"] == k]
        sp = sum(t["prompt_tokens"] for t in sub)
        sc = sum(t["cached_tokens"] for t in sub)
        by_kind[k] = {
            "turns": len(sub),
            "prefix_hit_pct": round(100.0 * sc / sp, 2) if sp > 0 else 0.0,
            "median_ttft_ms": round(statistics.median(t["ttft_ms"] for t in sub), 2),
            "median_turn_wall_ms": round(statistics.median(t["total_wall_ms"] for t in sub), 2),
        }

    proc_write_bytes = (rwin.summary.proc_io_delta or {}).get("write_bytes")
    return {
        "suite": 3,
        "name": "agentic_coding_replay",
        "engine": engine,
        "mode": "quick" if cfg.quick else "full",
        "total_turns": len(turns_out),
        "max_tokens_per_turn": max_tokens,
        "launch_to_ready_s": launch_s,
        "edge_cases_exercised": {
            "stripped_think_turns": stripped_think_count,
            "reordered_tool_arg_turns": reordered_count,
            "last_turn_tool_rewrites": rewrite_count,
        },
        "aggregate": {
            "warm_prefix_hit_pct": agg_prefix_hit_pct,
            "total_prompt_tokens_warm": tot_prompt_warm,
            "total_cached_tokens_warm": tot_cached_warm,
            "median_turn_wall_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else None,
            "p95_turn_wall_ms": round(_percentile_linear(sorted(latencies_ms), 95.0), 2) if latencies_ms else None,
            "active_turn_ssd_write_bytes": proc_write_bytes,
            "temp_disk_cache_dir_bytes": disk_cache_bytes,
        },
        "by_kind": by_kind,
        "turns": turns_out,
        "resources": asdict(rwin.summary),
        "server_metrics_end": final_metrics,
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite 4: Long-Context Scaling (1K, 8K, 32K, 109K, 128K)
# ---------------------------------------------------------------------------


def _calibrate_chars_per_token(
    base_url: str,
    sample_text: str,
    timeout_s: float,
) -> float:
    tok_info = tokenize_via_api(base_url, sample_text, timeout_s=min(30.0, timeout_s))
    if tok_info and tok_info.get("token_count") and int(tok_info["token_count"]) > 0:
        return len(sample_text) / float(tok_info["token_count"])
    # Fallback identical to bench_api.py: 1-token chat request to read prompt_tokens.
    probe = stream_chat_completion(
        base_url,
        {
            "messages": [{"role": "user", "content": sample_text}],
            "temperature": 0.0,
            "max_tokens": 1,
            "seed": 42,
        },
        timeout_s=timeout_s,
    )
    if probe.prompt_tokens > 0:
        return len(sample_text) / float(probe.prompt_tokens)
    return 3.5


def run_suite_4_long_context(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    sizes = list(QUICK_LONG_SIZES if cfg.quick else cfg.long_sizes)
    max_tokens = 32 if cfg.quick else 256
    target_ctx = min(cfg.ctx, max(16384, max(sizes) + max_tokens + 512)) if cfg.quick else cfg.ctx
    # Use DFly2 for Extensa Suite 4 when provided (unified --dflash CLI contract).
    dflash_for_s4 = cfg.dfly2 if (engine == "extensa" and cfg.dfly2) else cfg.dflash
    drafter_label = "dfly2" if (engine == "extensa" and cfg.dfly2) else ("dflash" if dflash_for_s4 else "default")

    # Estimate generous corpus size (~5 chars/tok * sum of all slices + 12000 calibration tail)
    est_chars_needed = int(sum(sizes) * 5.2) + 20000
    corpus = generate_unseen_code_corpus(est_chars_needed)
    task = (
        "\n\nAnalyze the repository modules above, identify potential concurrency, overflow, "
        "or boundary bugs, and propose concrete fixes."
    )

    rows: List[Dict[str, Any]] = []
    with ManagedServer(
        engine,
        cfg,
        ctx=target_ctx,
        dflash_override=dflash_for_s4,
        enable_disk_prefix_cache=False,
    ) as srv:
        calib_sample = corpus[-6000:] + task
        chars_per_tok = _calibrate_chars_per_token(srv.url, calib_sample, cfg.request_timeout_s)
        cursor = 0
        for sz in sizes:
            max_prompt_budget = target_ctx - max_tokens - 64
            if sz > max_prompt_budget:
                rows.append({"target_tokens": sz, "status": "skipped_exceeds_ctx"})
                continue
            need_chars = max(256, int(sz * chars_per_tok))
            if cursor + need_chars > len(corpus) - 6000:
                corpus = generate_unseen_code_corpus(cursor + need_chars + 16000)
            prompt = corpus[cursor : cursor + need_chars] + task
            # Guard near-ctx points (e.g. 128K in 131072) via /v1/tokenize so estimation drift never trips HTTP 400.
            if sz >= int(max_prompt_budget * 0.85):
                tok_check = tokenize_via_api(srv.url, prompt, timeout_s=min(60.0, cfg.request_timeout_s))
                if tok_check and tok_check.get("token_count") and int(tok_check["token_count"]) > max_prompt_budget:
                    scale = (max_prompt_budget - 128) / float(tok_check["token_count"])
                    need_chars = max(256, int(need_chars * scale))
                    prompt = corpus[cursor : cursor + need_chars] + task
            cursor += need_chars

            with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin:
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "seed": 42,
                }
                cold = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                cold_met = fetch_server_metrics(engine, srv.url)
                repeat = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                rep_met = fetch_server_metrics(engine, srv.url)

            rows.append(
                {
                    "target_tokens": sz,
                    "status": "ok",
                    "prompt_tokens": cold.prompt_tokens,
                    "cold_cached_tokens": cold.cached_tokens,
                    "cold_ttft_ms": cold.ttft_ms,
                    "client_prefill_tps": cold.client_prefill_tps,
                    "server_prefill_tps": cold_met.get("server_prefill_tps"),
                    "cold_decode_client_tps": cold.client_decode_tps,
                    "cold_decode_server_tps": cold_met.get("server_decode_tps"),
                    "cold_tpot_ms": cold.tpot_ms,
                    "repeat_cached_tokens": repeat.cached_tokens,
                    "repeat_prefix_hit_pct": repeat.prefix_hit_pct,
                    "repeat_ttft_ms": repeat.ttft_ms,
                    "repeat_decode_client_tps": repeat.client_decode_tps,
                    "repeat_decode_server_tps": rep_met.get("server_decode_tps"),
                    "repeat_tpot_ms": repeat.tpot_ms,
                    "kv_pager": {
                        "vram_kv_pages": rep_met.get("kv_vram_pages"),
                        "host_kv_pages": rep_met.get("kv_host_pages"),
                        "nvme_kv_pages": rep_met.get("kv_nvme_pages"),
                        "vram_idx_pages": rep_met.get("kv_idx_pages"),
                    },
                    "resources": asdict(rwin.summary),
                }
            )
        launch_s = srv.launch_to_ready_s

    return {
        "suite": 4,
        "name": "long_context_scaling",
        "engine": engine,
        "mode": "quick" if cfg.quick else "full",
        "drafter": drafter_label,
        "ctx": target_ctx,
        "max_tokens": max_tokens,
        "chars_per_token_calibrated": round(chars_per_tok, 3),
        "launch_to_ready_s": launch_s,
        "points": rows,
        "passed": all(r.get("status") in ("ok", "skipped_exceeds_ctx") for r in rows),
    }


# ---------------------------------------------------------------------------
# Suite 5: Multimodal Screenshot Turn (560x560 & 1008x1008 stdlib PNG)
# ---------------------------------------------------------------------------


def run_suite_5_multimodal(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    resolutions = [(560, 560), (1008, 1008)]
    max_tokens = 32 if cfg.quick else 128
    ctx = min(cfg.ctx, 16384) if cfg.quick else min(cfg.ctx, 32768)
    prompt_text = (
        "Inspect this IDE code-editor screenshot and describe the layout regions, "
        "header bar, sidebar, editor pane, and bottom terminal panel."
    )

    cases: List[Dict[str, Any]] = []
    with ManagedServer(engine, cfg, ctx=ctx, enable_disk_prefix_cache=False) as srv:
        for idx, (w, h) in enumerate(resolutions):
            t_png0 = time.perf_counter()
            png_bytes = generate_screenshot_png(w, h, variant=idx)
            png_gen_ms = round((time.perf_counter() - t_png0) * 1000.0, 2)
            png_sha = hashlib.sha256(png_bytes).hexdigest()[:16]
            data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

            pre_metrics = fetch_server_metrics(engine, srv.url)
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "seed": 42,
            }

            try:
                with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin_cold:
                    cold = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                    cold_met = fetch_server_metrics(engine, srv.url)
                with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin_rep:
                    repeat = stream_chat_completion(srv.url, payload, timeout_s=cfg.request_timeout_s)
                    rep_met = fetch_server_metrics(engine, srv.url)
            except RuntimeError as exc:
                cases.append(
                    {
                        "resolution": f"{w}x{h}",
                        "png_bytes": len(png_bytes),
                        "png_gen_ms": png_gen_ms,
                        "png_sha256": png_sha,
                        "status": "unsupported_or_error",
                        "error": str(exc),
                    }
                )
                continue

            hits_before = pre_metrics.get("vision_cache_hits")
            hits_after_cold = cold_met.get("vision_cache_hits")
            hits_after_rep = rep_met.get("vision_cache_hits")
            lru_hit_delta = (
                int(hits_after_rep) - int(hits_after_cold)
                if (hits_after_rep is not None and hits_after_cold is not None)
                else None
            )
            enc_after_cold = cold_met.get("vision_images_encoded")
            enc_after_rep = rep_met.get("vision_images_encoded")
            encoded_delta = (
                int(enc_after_rep) - int(enc_after_cold)
                if (enc_after_rep is not None and enc_after_cold is not None)
                else None
            )
            # Detect repeat vision cache hit across both Extensa (explicit hit counter) and NimbleChonk (encoded_delta == 0).
            vision_cache_hit_observed = (
                (lru_hit_delta is not None and lru_hit_delta > 0)
                or (encoded_delta is not None and encoded_delta == 0)
                or repeat.cached_tokens > 0
            )
            slots_before = pre_metrics.get("active_expert_slots")
            slots_after = rep_met.get("active_expert_slots")
            slots_lost = (
                max(0, int(slots_before) - int(slots_after))
                if (slots_before is not None and slots_after is not None)
                else None
            )
            cases.append(
                {
                    "resolution": f"{w}x{h}",
                    "status": "ok",
                    "png_bytes": len(png_bytes),
                    "png_gen_ms": png_gen_ms,
                    "png_sha256": png_sha,
                    "cold_turn_1": {
                        "ttft_ms": cold.ttft_ms,
                        "tpot_ms": cold.tpot_ms,
                        "post_vision_decode_tps": cold.client_decode_tps,
                        "server_decode_tps": cold_met.get("server_decode_tps"),
                        "vision_encode_ms": cold_met.get("vision_encode_ms"),
                        "vision_device": cold_met.get("vision_last_device"),
                        "prompt_tokens": cold.prompt_tokens,
                        "completion_tokens": cold.completion_tokens,
                        "resources": asdict(rwin_cold.summary),
                    },
                    "repeat_turn_2": {
                        "ttft_ms": repeat.ttft_ms,
                        "tpot_ms": repeat.tpot_ms,
                        "post_vision_decode_tps": repeat.client_decode_tps,
                        "server_decode_tps": rep_met.get("server_decode_tps"),
                        "vision_encode_ms": rep_met.get("vision_encode_ms"),
                        "vision_cache_hits_before": hits_before,
                        "vision_cache_hits_after_cold": hits_after_cold,
                        "vision_cache_hits_after_repeat": hits_after_rep,
                        "vision_lru_hit_delta": lru_hit_delta,
                        "vision_encoded_delta": encoded_delta,
                        "vision_cache_hit_observed": vision_cache_hit_observed,
                        "cached_tokens": repeat.cached_tokens,
                        "prefix_hit_pct": repeat.prefix_hit_pct,
                        "resources": asdict(rwin_rep.summary),
                    },
                    "active_expert_slots_before": slots_before,
                    "active_expert_slots_after": slots_after,
                    "permanent_vram_slots_lost": slots_lost,
                }
            )
        launch_s = srv.launch_to_ready_s

    all_ok = all(c.get("status") == "ok" for c in cases)
    return {
        "suite": 5,
        "name": "multimodal_screenshot_turn",
        "engine": engine,
        "mode": "quick" if cfg.quick else "full",
        "max_tokens": max_tokens,
        "launch_to_ready_s": launch_s,
        "cases": cases,
        "passed": all_ok,
    }


# ---------------------------------------------------------------------------
# Suite 6: Mandatory Quality & Lossless Receipts
# ---------------------------------------------------------------------------


def _run_extensa_dump_logits(
    cfg: BenchConfig,
    out_path: Path,
    *,
    prompt: Optional[str] = None,
    prompt_ids_file: Optional[Path] = None,
    dense_mode: Optional[str] = None,
    kv_mode: Optional[str] = None,
    rows_from: int = 0,
    ctx: int = 4096,
) -> Dict[str, Any]:
    arch, _ = detect_model_arch_and_vocab(cfg.model)
    cmd = [cfg.extensa_bin, "dump-logits", cfg.model, "--ctx", str(ctx), "--out", str(out_path)]
    if prompt_ids_file is not None:
        cmd += ["--prompt-ids-file", str(prompt_ids_file)]
    elif prompt is not None:
        cmd += ["--prompt", prompt]
    else:
        raise ValueError("dump-logits requires prompt or prompt_ids_file")
    if rows_from > 0:
        cmd += ["--rows-from", str(rows_from)]
    if arch != "qwen4_moe":
        cmd.append("--no-mtp")
        if dense_mode:
            cmd += ["--dense-mode", dense_mode]
        if kv_mode:
            cmd += ["--kv-mode", kv_mode]
    elif kv_mode:
        cmd += ["--kv-mode", kv_mode]

    env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
    env.update(cfg.extensa_env)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=cfg.request_timeout_s)
    wall = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        tail = "\n".join(proc.stderr.splitlines()[-20:])
        raise RuntimeError(f"dump-logits failed (rc={proc.returncode}, wall={wall}s):\n{tail}")
    return {"cmd": cmd, "wall_s": wall, "bytes": out_path.stat().st_size}


def _check_stochastic_sanity(outputs: Sequence[Tuple[int, SseRequestResult]]) -> Dict[str, Any]:
    """Validate T=1.0, min_p=0.005 generations for coherence, valid UTF-8, and diversity."""
    issues: List[str] = []
    texts: List[str] = []
    details: List[Dict[str, Any]] = []
    for seed, res in outputs:
        full_text = (res.reasoning_content + "\n" + res.content).strip() if res.reasoning_content else res.content.strip()
        texts.append(full_text)
        has_replacement = "\ufffd" in full_text
        bad_ctrl = any((ord(ch) < 0x20 and ch not in ("\n", "\r", "\t")) for ch in full_text)
        words = re.findall(r"\S+", full_text)
        # Detect catastrophic collapse: e.g. 12+ identical consecutive words or tiny unique ratio.
        max_run = 1
        cur_run = 1
        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        unique_ratio = (len(set(words)) / len(words)) if words else 0.0
        collapsed = (len(words) >= 16 and (max_run >= 10 or unique_ratio < 0.15))
        empty = (res.completion_tokens == 0 or len(full_text) == 0)
        if empty:
            issues.append(f"seed {seed}: empty output")
        if has_replacement:
            issues.append(f"seed {seed}: contains U+FFFD replacement char")
        if bad_ctrl:
            issues.append(f"seed {seed}: contains unexpected control byte")
        if collapsed:
            issues.append(f"seed {seed}: repetitive collapse (max_run={max_run}, uniq={unique_ratio:.2f})")
        details.append(
            {
                "seed": seed,
                "completion_tokens": res.completion_tokens,
                "chars": len(full_text),
                "words": len(words),
                "unique_word_ratio": round(unique_ratio, 3),
                "max_consecutive_repeat": max_run,
                "client_decode_tps": res.client_decode_tps,
                "finish_reason": res.finish_reason,
                "preview": full_text[:120],
            }
        )
    distinct_outputs = len(set(texts))
    if len(outputs) >= 2 and distinct_outputs < 2:
        issues.append(f"all {len(outputs)} distinct seeds produced identical output (stuck greedy?)")
    return {
        "passed": len(issues) == 0,
        "distinct_outputs": distinct_outputs,
        "total_seeds": len(outputs),
        "issues": issues,
        "runs": details,
    }


def _compare_greedy_parity(
    base_res: SseRequestResult,
    spec_res: SseRequestResult,
    base_tokens: Optional[List[int]],
    spec_tokens: Optional[List[int]],
    target_tokens: int,
) -> Dict[str, Any]:
    base_full = base_res.reasoning_content + base_res.content
    spec_full = spec_res.reasoning_content + spec_res.content
    text_exact = base_full == spec_full
    first_char_diff: Optional[int] = None
    if not text_exact:
        for i, (a, b) in enumerate(zip(base_full, spec_full)):
            if a != b:
                first_char_diff = i
                break
        if first_char_diff is None:
            first_char_diff = min(len(base_full), len(spec_full))

    matched_tokens: Optional[int] = None
    total_compared_tokens: Optional[int] = None
    first_token_diff: Optional[int] = None
    if base_tokens is not None and spec_tokens is not None:
        total_compared_tokens = max(len(base_tokens), len(spec_tokens))
        matched = 0
        for i, (ta, tb) in enumerate(zip(base_tokens, spec_tokens)):
            if ta == tb:
                matched += 1
            else:
                first_token_diff = i
                break
        if first_token_diff is None and len(base_tokens) != len(spec_tokens):
            first_token_diff = min(len(base_tokens), len(spec_tokens))
        matched_tokens = matched
        tokens_exact = (first_token_diff is None and len(base_tokens) == len(spec_tokens))
    else:
        tokens_exact = text_exact
        total_compared_tokens = max(base_res.completion_tokens, spec_res.completion_tokens)
        matched_tokens = total_compared_tokens if text_exact else None

    enough_tokens = (
        base_res.completion_tokens >= target_tokens and spec_res.completion_tokens >= target_tokens
    )
    return {
        "passed": bool(text_exact and tokens_exact and base_res.completion_tokens > 0),
        "text_exact": text_exact,
        "tokens_exact": tokens_exact,
        "reached_target_tokens": enough_tokens,
        "target_tokens": target_tokens,
        "baseline_completion_tokens": base_res.completion_tokens,
        "spec_completion_tokens": spec_res.completion_tokens,
        "matched_tokens": matched_tokens,
        "compared_tokens": total_compared_tokens,
        "first_token_diff": first_token_diff,
        "first_char_diff": first_char_diff,
    }


def run_suite_6_quality_receipts(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    parity_tokens = 32 if cfg.quick else 160
    stoch_tokens = 32 if cfg.quick else 128
    stoch_seeds = [42, 43] if cfg.quick else [42, 43, 44, 45]
    ctx = min(cfg.ctx, 16384) if cfg.quick else min(cfg.ctx, 32768)

    # 6a. KLD gate (Extensa dump-logits -> eval_kld.py <= 0.025)
    kld_receipt: Dict[str, Any] = {}
    if engine == "extensa" and not cfg.extensa_url:
        _, detected_vocab = detect_model_arch_and_vocab(cfg.model)
        vocab = cfg.kld_vocab or detected_vocab
        with tempfile.TemporaryDirectory(prefix="bench-vs-nc-kld-") as ktmp:
            ktmp_p = Path(ktmp)
            if cfg.gold_26 is not None:
                cand26 = ktmp_p / "cand_26.f32"
                dump_info = _run_extensa_dump_logits(
                    cfg,
                    cand26,
                    prompt=None if cfg.ids_26 else SUITE6_KLD_PROMPT,
                    prompt_ids_file=cfg.ids_26,
                    ctx=4096,
                )
                ev = evaluate_kld(cfg.gold_26, cand26, vocab, limit=cfg.kld_limit)
                kld_receipt["gate_26"] = {
                    "status": "ok",
                    "gold_source": str(cfg.gold_26),
                    "dump": dump_info,
                    **ev,
                }
            elif cfg.self_gold:
                # Self-contained 8 GB-safe reference: --dense-mode hybrid --kv-mode bf16 vs default.
                gold26 = ktmp_p / "self_gold_26.f32"
                cand26 = ktmp_p / "cand_26.f32"
                g_info = _run_extensa_dump_logits(
                    cfg,
                    gold26,
                    prompt=None if cfg.ids_26 else SUITE6_KLD_PROMPT,
                    prompt_ids_file=cfg.ids_26,
                    dense_mode=cfg.self_gold_dense_mode,
                    kv_mode="bf16",
                    ctx=4096,
                )
                c_info = _run_extensa_dump_logits(
                    cfg,
                    cand26,
                    prompt=None if cfg.ids_26 else SUITE6_KLD_PROMPT,
                    prompt_ids_file=cfg.ids_26,
                    ctx=4096,
                )
                ev = evaluate_kld(gold26, cand26, vocab, limit=cfg.kld_limit)
                kld_receipt["gate_26"] = {
                    "status": "ok",
                    "gold_source": f"self_reference({cfg.self_gold_dense_mode}+bf16kv)",
                    "gold_dump": g_info,
                    "cand_dump": c_info,
                    **ev,
                }
            else:
                kld_receipt["gate_26"] = {"status": "skipped_no_gold", "passed": True}

            if cfg.gold_2k is not None and cfg.ids_2k is not None:
                cand2k = ktmp_p / "cand_2k.f32"
                d2k = _run_extensa_dump_logits(
                    cfg,
                    cand2k,
                    prompt_ids_file=cfg.ids_2k,
                    rows_from=1950,
                    ctx=4096,
                )
                ev2k = evaluate_kld(cfg.gold_2k, cand2k, vocab, limit=cfg.kld_2k_limit)
                kld_receipt["gate_2k"] = {
                    "status": "ok",
                    "gold_source": str(cfg.gold_2k),
                    "dump": d2k,
                    **ev2k,
                }
    else:
        kld_receipt["gate_26"] = {
            "status": "not_applicable" if engine != "extensa" else "skipped_external_url",
            "passed": True,
        }

    # 6b. Exact greedy parity (spec ON vs --spec-draft-k 0 --no-mtp, NEVER logprobs:true)
    # 6c. T=1.0, min_p=0.005 stochastic sanity check
    parity_payload = {
        "messages": [{"role": "user", "content": SUITE6_PARITY_PROMPT}],
        "temperature": 0.0,
        "max_tokens": parity_tokens,
        "seed": 42,
    }
    # Use deterministic prefill on Extensa parity arms so float-atomicAdd prefill order never flips token 0,
    # and match VRAM headroom (~320 MiB vs 64 MiB default) on the non-spec baseline when --dflash is set
    # so 8 GB 3-tier hybrid VRAM expert slot placement stays comparable between baseline and spec.
    parity_env = {"EXTENSA_DETERMINISTIC_PREFILL": "1"} if engine == "extensa" else None
    base_headroom = 320 if (engine == "extensa" and cfg.dflash) else None
    with ManagedServer(
        engine,
        cfg,
        ctx=ctx,
        disable_spec=True,
        enable_disk_prefix_cache=False,
        extra_env=parity_env,
        vram_headroom_mib=base_headroom,
    ) as base_srv:
        base_res = stream_chat_completion(base_srv.url, parity_payload, timeout_s=cfg.request_timeout_s)
        base_met = fetch_server_metrics(engine, base_srv.url)
        base_tok_info = tokenize_via_api(base_srv.url, base_res.reasoning_content + base_res.content)
        base_tokens = base_tok_info.get("tokens") if base_tok_info else None

    cooldown_between_runs(cfg, nvml)

    stoch_outputs: List[Tuple[int, SseRequestResult]] = []
    with ManagedServer(
        engine,
        cfg,
        ctx=ctx,
        disable_spec=False,
        enable_disk_prefix_cache=False,
        min_p_override=cfg.min_p,
        extra_env=parity_env,
    ) as spec_srv:
        spec_res = stream_chat_completion(spec_srv.url, parity_payload, timeout_s=cfg.request_timeout_s)
        spec_met = fetch_server_metrics(engine, spec_srv.url)
        spec_tok_info = tokenize_via_api(spec_srv.url, spec_res.reasoning_content + spec_res.content)
        spec_tokens = spec_tok_info.get("tokens") if spec_tok_info else None

        for seed in stoch_seeds:
            sp_payload: Dict[str, Any] = {
                "messages": [{"role": "user", "content": SUITE6_STOCHASTIC_PROMPT}],
                "temperature": 1.0,
                "min_p": cfg.min_p,
                "top_p": 1.0,
                "max_tokens": stoch_tokens,
                "seed": seed,
            }
            s_res = stream_chat_completion(spec_srv.url, sp_payload, timeout_s=cfg.request_timeout_s)
            stoch_outputs.append((seed, s_res))
        stoch_end_met = fetch_server_metrics(engine, spec_srv.url)

    parity = _compare_greedy_parity(base_res, spec_res, base_tokens, spec_tokens, parity_tokens)
    parity["baseline_spec_rounds"] = base_met.get("spec_rounds")
    parity["spec_rounds"] = spec_met.get("spec_rounds")
    parity["spec_avg_tokens_per_round"] = spec_met.get("spec_avg_tokens_per_round")
    parity["baseline_active_expert_slots"] = base_met.get("active_expert_slots")
    parity["spec_active_expert_slots"] = spec_met.get("active_expert_slots")
    parity["baseline_decode_tps"] = base_res.client_decode_tps
    parity["spec_decode_tps"] = spec_res.client_decode_tps
    if engine == "extensa" and (base_met.get("spec_rounds") or 0) > 0:
        parity["passed"] = False
        parity["baseline_error"] = "non-spec baseline unexpectedly executed speculative rounds"

    dfly2_parity: Optional[Dict[str, Any]] = None
    if engine == "extensa" and cfg.dfly2 and cfg.dfly2 != cfg.dflash and not cfg.extensa_url:
        cooldown_between_runs(cfg, nvml)
        with ManagedServer(
            engine,
            cfg,
            ctx=ctx,
            dflash_override=cfg.dfly2,
            disable_spec=False,
            enable_disk_prefix_cache=False,
            extra_env=parity_env,
        ) as dfly_srv:
            dfly_res = stream_chat_completion(dfly_srv.url, parity_payload, timeout_s=cfg.request_timeout_s)
            dfly_met = fetch_server_metrics(engine, dfly_srv.url)
            dfly_tok_info = tokenize_via_api(dfly_srv.url, dfly_res.reasoning_content + dfly_res.content)
            dfly_tokens = dfly_tok_info.get("tokens") if dfly_tok_info else None
        dfly2_parity = _compare_greedy_parity(base_res, dfly_res, base_tokens, dfly_tokens, parity_tokens)
        dfly2_parity["spec_rounds"] = dfly_met.get("spec_rounds")
        dfly2_parity["spec_avg_tokens_per_round"] = dfly_met.get("spec_avg_tokens_per_round")
        dfly2_parity["spec_active_expert_slots"] = dfly_met.get("active_expert_slots")
        dfly2_parity["spec_decode_tps"] = dfly_res.client_decode_tps

    stoch_sanity = _check_stochastic_sanity(stoch_outputs)
    stoch_sanity["cuda_healthy"] = stoch_end_met.get("cuda_healthy")
    if stoch_end_met.get("cuda_healthy") is False:
        stoch_sanity["passed"] = False
        stoch_sanity["issues"].append("server reported cuda_healthy=false")

    kld_passed = all(v.get("passed", True) for v in kld_receipt.values())
    dfly2_passed = dfly2_parity["passed"] if dfly2_parity is not None else True
    all_passed = bool(kld_passed and parity["passed"] and dfly2_passed and stoch_sanity["passed"])
    out: Dict[str, Any] = {
        "suite": 6,
        "name": "quality_and_lossless_receipts",
        "engine": engine,
        "mode": "quick" if cfg.quick else "full",
        "kld_receipts": kld_receipt,
        "greedy_parity": parity,
        "stochastic_min_p_sanity": stoch_sanity,
        "passed": all_passed,
    }
    if dfly2_parity is not None:
        out["dfly2_greedy_parity"] = dfly2_parity
    return out


# ---------------------------------------------------------------------------
# Suite 7: Zero-Repack Onboarding & SSD Wear Receipt
# ---------------------------------------------------------------------------


def run_suite_7_onboarding_ssd_wear(
    engine: str,
    cfg: BenchConfig,
    nvml: Optional[NvmlProbe],
) -> Dict[str, Any]:
    model_path = cfg.model_for(engine)
    repack = inspect_repack_artifacts(model_path)
    ctx = min(cfg.ctx, 16384) if cfg.quick else min(cfg.ctx, 32768)
    prompt = "Return the exact string 'READY' followed by a one-sentence summary of PCIe Gen5 bandwidth."

    with ManagedServer(engine, cfg, ctx=ctx, enable_disk_prefix_cache=False) as srv:
        t_spawn = srv.spawn_t
        io_before = srv.io_at_spawn or (read_proc_io(srv.pid) if srv.pid else None)
        with ResourceWindow(srv.pid, nvml=nvml, interval_s=cfg.poll_interval_s) as rwin:
            req_start = time.perf_counter()
            res = stream_chat_completion(
                srv.url,
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "seed": 42,
                },
                timeout_s=cfg.request_timeout_s,
            )
            t_first_tok = req_start + (res.ttft_ms / 1000.0)
        io_after = read_proc_io(srv.pid) if srv.pid else None
        # Total process I/O from spawn (or earliest readable snapshot) through first token completion.
        io_total = (
            asdict(io_after)
            if io_after is not None
            else (diff_proc_io(io_before, io_after) or {})
        )
        engine_temp_bytes = dir_bytes(srv.tmp_dir) if srv.tmp_dir is not None else 0
        cold_onboarding_ttft_s = round(t_first_tok - t_spawn, 4)
        launch_to_ready_s = srv.launch_to_ready_s

    proc_write_bytes = int(io_total.get("write_bytes", 0) or 0)
    offline_repack_bytes = int(repack["repack_bytes"])
    total_disk_bytes_written = proc_write_bytes + offline_repack_bytes
    return {
        "suite": 7,
        "name": "zero_repack_onboarding_ssd_wear",
        "engine": engine,
        "mode": "quick" if cfg.quick else "full",
        "model_dir": model_path,
        "cold_launch_to_ready_s": launch_to_ready_s,
        "first_request_ttft_ms": res.ttft_ms,
        "cold_onboarding_ttft_s": cold_onboarding_ttft_s,
        "proc_io_total": io_total,
        "proc_write_bytes": proc_write_bytes,
        "engine_temp_dir_bytes": engine_temp_bytes,
        "offline_repack_bytes": offline_repack_bytes,
        "offline_repack_files": repack["repack_files"],
        "safetensors_bytes": repack["safetensors_bytes"],
        "safetensors_files": repack["safetensors_files"],
        "total_disk_bytes_written": total_disk_bytes_written,
        "zero_repack_verified": (offline_repack_bytes == 0),
        "resources": asdict(rwin.summary),
        "passed": True,
    }


# ---------------------------------------------------------------------------
# Suite orchestration & Markdown report formatting
# ---------------------------------------------------------------------------


def _fmt_num(val: Optional[float], digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "n/a"
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024.0:.1f} KiB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024.0 * 1024.0):.2f} MiB"
    return f"{n / (1024.0 * 1024.0 * 1024.0):.2f} GiB"


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    mode = report.get("mode", "full")
    engines = report.get("engines", [])
    host = report.get("host_info", {})
    lines.append(f"# Extensa vs NimbleChonk Benchmark & Quality Receipt ({mode.upper()})")
    lines.append("")
    lines.append(
        f"- **Timestamp (UTC):** {report.get('timestamp_utc', 'n/a')}  \n"
        f"- **Engines:** {', '.join(engines)}  \n"
        f"- **Host:** {host.get('hostname', 'n/a')} | CPU: {host.get('cpu_model', 'n/a')} "
        f"({host.get('cpu_count_logical', '?')} threads) | RAM: {_fmt_num(host.get('mem_total_mib'), 0, ' MiB')}  \n"
        f"- **GPU:** {host.get('gpu_name', 'n/a')} ({_fmt_num(host.get('vram_total_mib'), 0, ' MiB')}) | "
        f"Repo SHA: `{host.get('repo_git_sha') or 'n/a'}`"
    )
    lines.append("")

    suites = report.get("suites", {})

    # Suite 1
    if "suite_1" in suites:
        lines.append("## Suite 1 — Exact `bench_api.py` Parity (`T=0`)")
        lines.append("")
        lines.append("| Engine | Workload | Cold Pass-1 (client tok/s) | Warm Median (client tok/s) | Warm Median (server tok/s) | Warm TTFT (ms) | Peak VRAM (MiB) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for eng, data in suites["suite_1"].items():
            vram = (data.get("resources") or {}).get("peak_vram_used_mib")
            for wname, w in (data.get("workloads") or {}).items():
                cold_tps = (w.get("cold_pass_1") or {}).get("client_decode_tps")
                lines.append(
                    f"| {eng} | {wname} | {_fmt_num(cold_tps, 2)} | "
                    f"{_fmt_num(w.get('warm_client_decode_tps_median'), 2)} | "
                    f"{_fmt_num(w.get('warm_server_decode_tps_median'), 2)} | "
                    f"{_fmt_num(w.get('warm_ttft_ms_median'), 1)} | {_fmt_num(vram, 0)} |"
                )
        lines.append("")

    # Suite 2
    if "suite_2" in suites:
        s2 = suites["suite_2"]
        lines.append(f"## Suite 2 — Live Unseen Multi-Prompt ({s2.get('interleaved', 'single')}, {s2.get('prompt_count', 0)} prompts)")
        lines.append("")
        if "paired_abba" in s2:
            lines.append("| Regime | Extensa A med (tok/s) | NimbleChonk B med (tok/s) | A - B med | A vs B (%) | Speedup |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for reg_name, pdata in s2["paired_abba"].items():
                ov = pdata.get("overall_client_decode_tps") or {}
                lines.append(
                    f"| {reg_name} | {_fmt_num(ov.get('a_median'), 2)} | {_fmt_num(ov.get('b_median'), 2)} | "
                    f"{_fmt_num(ov.get('delta_a_minus_b_median'), 2)} | {_fmt_num(ov.get('pct_a_vs_b_median'), 2, '%')} | "
                    f"{_fmt_num(ov.get('speedup_a_over_b'), 3, 'x')} |"
                )
        else:
            lines.append("| Engine | Regime | Ratio-of-Sums Decode (tok/s) | Median TTFT (ms) | Median TPOT (ms) |")
            lines.append("|---|---|---:|---:|---:|")
            for eng, edata in (s2.get("engines") or {}).items():
                for reg_name, rdata in (edata.get("regimes") or {}).items():
                    ov = rdata.get("overall") or {}
                    lines.append(
                        f"| {eng} | {reg_name} | {_fmt_num(ov.get('client_decode_tps'), 2)} | "
                        f"{_fmt_num(ov.get('median_ttft_ms'), 1)} | {_fmt_num(ov.get('median_tpot_ms'), 2)} |"
                    )
        lines.append("")

    # Suite 3
    if "suite_3" in suites:
        lines.append("## Suite 3 — Agentic Coding & Code-Edit Replay")
        lines.append("")
        lines.append("| Engine | Turns | Warm Prefix Hit (%) | Median Turn (ms) | P95 Turn (ms) | Active SSD Writes | Rewrites |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for eng, data in suites["suite_3"].items():
            agg = data.get("aggregate") or {}
            ec = data.get("edge_cases_exercised") or {}
            lines.append(
                f"| {eng} | {data.get('total_turns', 0)} | {_fmt_num(agg.get('warm_prefix_hit_pct'), 2, '%')} | "
                f"{_fmt_num(agg.get('median_turn_wall_ms'), 1)} | {_fmt_num(agg.get('p95_turn_wall_ms'), 1)} | "
                f"{_fmt_bytes(agg.get('active_turn_ssd_write_bytes'))} | {ec.get('last_turn_tool_rewrites', 0)} |"
            )
        lines.append("")

    # Suite 4
    if "suite_4" in suites:
        lines.append("## Suite 4 — Long-Context Scaling")
        lines.append("")
        lines.append("| Engine | Drafter | Prompt Toks | Prefill (client tok/s) | Cold Decode (tok/s) | Repeat Decode (tok/s) | Peak VRAM (MiB) | Min MemAvail (MiB) | Peak Swap (MiB) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for eng, data in suites["suite_4"].items():
            drafter = data.get("drafter", "default")
            for pt in data.get("points") or []:
                if pt.get("status") != "ok":
                    lines.append(f"| {eng} | {drafter} | {pt.get('target_tokens')} | {pt.get('status')} | - | - | - | - | - |")
                    continue
                res = pt.get("resources") or {}
                lines.append(
                    f"| {eng} | {drafter} | {pt.get('prompt_tokens', 0)} | "
                    f"{_fmt_num(pt.get('client_prefill_tps'), 1)} | {_fmt_num(pt.get('cold_decode_client_tps'), 2)} | "
                    f"{_fmt_num(pt.get('repeat_decode_client_tps'), 2)} | {_fmt_num(res.get('peak_vram_used_mib'), 0)} | "
                    f"{_fmt_num(res.get('min_mem_available_mib'), 0)} | {_fmt_num(res.get('peak_swap_used_mib'), 1)} |"
                )
        lines.append("")

    # Suite 5
    if "suite_5" in suites:
        lines.append("## Suite 5 — Multimodal Screenshot Turn")
        lines.append("")
        lines.append("| Engine | Resolution | Cold TTFT (ms) | Vision Encode (ms) | Cold Decode (tok/s) | Repeat TTFT (ms) | LRU Hit Delta | Slots Lost |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for eng, data in suites["suite_5"].items():
            for c in data.get("cases") or []:
                if c.get("status") != "ok":
                    lines.append(f"| {eng} | {c.get('resolution')} | {c.get('status')} | - | - | - | - | - |")
                    continue
                t1 = c.get("cold_turn_1") or {}
                t2 = c.get("repeat_turn_2") or {}
                lru_delta = t2.get("vision_lru_hit_delta")
                cache_obs = t2.get("vision_cache_hit_observed")
                if lru_delta is not None:
                    lru_str = str(lru_delta)
                elif cache_obs:
                    lru_str = "HIT (enc+0)"
                else:
                    lru_str = "n/a"
                lines.append(
                    f"| {eng} | {c.get('resolution')} | {_fmt_num(t1.get('ttft_ms'), 1)} | "
                    f"{_fmt_num(t1.get('vision_encode_ms'), 1)} | {_fmt_num(t1.get('post_vision_decode_tps'), 2)} | "
                    f"{_fmt_num(t2.get('ttft_ms'), 1)} | {lru_str} | "
                    f"{c.get('permanent_vram_slots_lost')} |"
                )
        lines.append("")

    # Suite 6
    if "suite_6" in suites:
        lines.append("## Suite 6 — Mandatory Quality & Lossless Receipts")
        lines.append("")
        lines.append("| Engine | KLD Gate 26 | Greedy Parity | T=1.0 min_p Sanity | Overall |")
        lines.append("|---|---|---|---|---|")
        for eng, data in suites["suite_6"].items():
            g26 = (data.get("kld_receipts") or {}).get("gate_26") or {}
            kld_str = (
                f"{g26['kld']:.5f} ({'PASS' if g26.get('passed') else 'FAIL'})"
                if "kld" in g26
                else str(g26.get("status", "n/a"))
            )
            gp = data.get("greedy_parity") or {}
            gp_str = f"{gp.get('matched_tokens')}/{gp.get('compared_tokens')} ({'PASS' if gp.get('passed') else 'FAIL'})"
            dp = data.get("dfly2_greedy_parity")
            if isinstance(dp, dict):
                gp_str += f"; DFly2 {dp.get('matched_tokens')}/{dp.get('compared_tokens')} ({'PASS' if dp.get('passed') else 'FAIL'})"
            st = data.get("stochastic_min_p_sanity") or {}
            st_str = f"{st.get('distinct_outputs')}/{st.get('total_seeds')} distinct ({'PASS' if st.get('passed') else 'FAIL'})"
            lines.append(f"| {eng} | {kld_str} | {gp_str} | {st_str} | {'PASS' if data.get('passed') else 'FAIL'} |")
        lines.append("")

    # Suite 7
    if "suite_7" in suites:
        lines.append("## Suite 7 — Zero-Repack Onboarding & SSD Wear Receipt")
        lines.append("")
        lines.append("| Engine | Launch -> Ready (s) | Cold Onboarding TTFT (s) | Proc Write Bytes | Offline Repack Bytes | Total SSD Written | Zero-Repack |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for eng, data in suites["suite_7"].items():
            lines.append(
                f"| {eng} | {_fmt_num(data.get('cold_launch_to_ready_s'), 2)} | "
                f"{_fmt_num(data.get('cold_onboarding_ttft_s'), 2)} | "
                f"{_fmt_bytes(data.get('proc_write_bytes'))} | {_fmt_bytes(data.get('offline_repack_bytes'))} | "
                f"{_fmt_bytes(data.get('total_disk_bytes_written'))} | "
                f"{'YES' if data.get('zero_repack_verified') else 'NO'} |"
            )
        lines.append("")

    verdict = report.get("summary_verdict", {})
    lines.append(f"**Overall Verdict:** {'PASS' if verdict.get('all_passed') else 'FAIL'}")
    lines.append("")
    return "\n".join(lines)


def run_benchmark_suite(cfg: BenchConfig, nvml: Optional[NvmlProbe] = None) -> Dict[str, Any]:
    own_nvml = nvml is None
    probe = nvml if nvml is not None else NvmlProbe(gpu_index=cfg.gpu_index)
    engines = cfg.engines_list()
    suites_out: Dict[str, Any] = {}
    all_passed = True

    try:
        host_info = collect_host_info(probe)
        for s_num in cfg.suites:
            if s_num == 2:
                res2 = run_suite_2_unseen_multiprompt(cfg, probe)
                suites_out["suite_2"] = res2
                all_passed = all_passed and bool(res2.get("passed", False))
                cooldown_between_runs(cfg, probe)
                continue

            per_engine: Dict[str, Any] = {}
            for idx, eng in enumerate(engines):
                if idx > 0:
                    cooldown_between_runs(cfg, probe)
                if s_num == 1:
                    sres = run_suite_1_parity(eng, cfg, probe)
                elif s_num == 3:
                    sres = run_suite_3_agentic_replay(eng, cfg, probe)
                elif s_num == 4:
                    sres = run_suite_4_long_context(eng, cfg, probe)
                elif s_num == 5:
                    sres = run_suite_5_multimodal(eng, cfg, probe)
                elif s_num == 6:
                    sres = run_suite_6_quality_receipts(eng, cfg, probe)
                elif s_num == 7:
                    sres = run_suite_7_onboarding_ssd_wear(eng, cfg, probe)
                else:
                    raise ValueError(f"unsupported suite number: {s_num}")
                per_engine[eng] = sres
                all_passed = all_passed and bool(sres.get("passed", False))
            suites_out[f"suite_{s_num}"] = per_engine
            cooldown_between_runs(cfg, probe)
    finally:
        if own_nvml:
            probe.close()

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "quick" if cfg.quick else "full",
        "engines": engines,
        "host_info": host_info,
        "config": {
            "engine": cfg.engine,
            "extensa_bin": cfg.extensa_bin,
            "nimblechonk_bin": cfg.nimblechonk_bin,
            "model": cfg.model,
            "nimblechonk_model": cfg.nimblechonk_model,
            "dflash": cfg.dflash,
            "dfly2": cfg.dfly2,
            "suites": list(cfg.suites),
            "quick": cfg.quick,
            "ctx": cfg.ctx,
            "effort": cfg.effort,
            "min_p": cfg.min_p,
            "long_sizes": list(QUICK_LONG_SIZES if cfg.quick else cfg.long_sizes),
        },
        "suites": suites_out,
        "summary_verdict": {
            "all_passed": all_passed,
            "suites_run": list(cfg.suites),
        },
    }
    return report


# ---------------------------------------------------------------------------
# CLI parsing
# ---------------------------------------------------------------------------


def parse_suites_spec(spec: str) -> Tuple[int, ...]:
    s = spec.strip().lower()
    if not s or s == "all":
        return DEFAULT_SUITES
    seen: List[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            num = int(tok)
        except ValueError as exc:
            raise ValueError(f"invalid suite number {tok!r} (expected 1..7 or 'all')") from exc
        if num not in DEFAULT_SUITES:
            raise ValueError(f"suite number {num} out of range (expected 1..7)")
        if num not in seen:
            seen.append(num)
    if not seen:
        raise ValueError("at least one suite must be selected")
    return tuple(seen)


def parse_sizes_spec(spec: str) -> Tuple[int, ...]:
    vals: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        num = int(tok)
        if num <= 0:
            raise ValueError(f"context size must be positive, got {num}")
        vals.append(num)
    if not vals:
        raise ValueError("at least one long-context size is required")
    return tuple(vals)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--engine", choices=("extensa", "nimblechonk", "both"), default="extensa")
    p.add_argument("--extensa-bin", default="./build/extensa", help="Path to extensa binary")
    p.add_argument("--nimblechonk-bin", default="nimblechonk", help="Path to nimblechonk binary")
    p.add_argument("--model", default="", help="Path to raw HF safetensors model directory")
    p.add_argument(
        "--nimblechonk-model",
        default=None,
        help="Optional separate model/bundle directory for NimbleChonk (defaults to --model)",
    )
    p.add_argument("--dflash", default=None, help="Optional DFlash2 drafter directory")
    p.add_argument(
        "--dfly2",
        default=None,
        help="Optional DFly2 0-KV long-context drafter directory (used in Suite 4 for Extensa)",
    )
    p.add_argument(
        "--suites",
        default="1,2,3,4,5,6,7",
        help="Comma-separated suite numbers in 1..7, or 'all' (default: 1,2,3,4,5,6,7)",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke subset across selected suites for verification",
    )
    p.add_argument("--json-out", type=Path, default=None, help="Write full JSON receipt to PATH")
    p.add_argument("--md-out", type=Path, default=None, help="Write Markdown report to PATH")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0, help="Server TCP port (0 = auto ephemeral port)")
    p.add_argument("--ctx", type=int, default=131072, help="Max context length (default: 131072)")
    p.add_argument("--effort", default="off", help="Reasoning effort level (default: off)")
    p.add_argument("--min-p", type=float, default=DEFAULT_MIN_P, help="min_p for live T=1.0 suites")
    p.add_argument("--extensa-extra-args", default="", help="Extra CLI args appended to extensa serve")
    p.add_argument("--nimblechonk-extra-args", default="", help="Extra CLI args appended to nimblechonk serve")
    p.add_argument("--extensa-env", action="append", default=[], help="Extra KEY=VAL env for Extensa")
    p.add_argument("--nimblechonk-env", action="append", default=[], help="Extra KEY=VAL env for NimbleChonk")
    p.add_argument("--gold-26", type=Path, default=None, help="Gold float32 logits for Suite 6 26-tok KLD")
    p.add_argument("--gold-2k", type=Path, default=None, help="Gold float32 logits for Suite 6 2K KLD")
    p.add_argument("--ids-26", type=Path, default=None, help="Prompt IDs file matching --gold-26")
    p.add_argument("--ids-2k", type=Path, default=None, help="Prompt IDs file matching --gold-2k")
    p.add_argument("--kld-vocab", type=int, default=None, help="Override vocab size for KLD evaluation")
    p.add_argument("--kld-limit", type=float, default=DEFAULT_KLD_LIMIT)
    p.add_argument("--kld-2k-limit", type=float, default=DEFAULT_KLD_LIMIT)
    p.add_argument(
        "--self-gold-dense-mode",
        default="hybrid",
        choices=("hybrid", "native", "mxfp8"),
        help="Dense mode for Suite 6 self-generated BF16-KV reference (default: hybrid, 8 GB safe)",
    )
    p.add_argument(
        "--no-self-gold",
        action="store_true",
        help="Skip self-generated BF16-KV reference in Suite 6 when --gold-26 is omitted",
    )
    p.add_argument(
        "--long-sizes",
        default="1000,8000,32000,109000,128000",
        help="Comma-separated target prompt sizes for Suite 4",
    )
    p.add_argument("--cooldown-sec", type=float, default=None, help="Pause between cold server switches")
    p.add_argument("--no-gpu-wait", action="store_true", help="Skip NVML settle check between runs")
    p.add_argument("--request-timeout", type=float, default=900.0)
    p.add_argument("--startup-timeout", type=float, default=300.0)
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--extensa-url", default=None, help="Attach to already-running Extensa URL")
    p.add_argument("--nimblechonk-url", default=None, help="Attach to already-running NimbleChonk URL")
    p.add_argument(
        "--no-suite3-disk-cache",
        action="store_true",
        help="Disable disk prefix cache in Suite 3 (default enables isolated temp disk cache)",
    )
    return p


def config_from_args(args: argparse.Namespace) -> BenchConfig:
    suites = parse_suites_spec(args.suites)
    long_sizes = parse_sizes_spec(args.long_sizes)
    cooldown = args.cooldown_sec if args.cooldown_sec is not None else (0.0 if args.quick else 2.0)
    return BenchConfig(
        engine=args.engine,
        extensa_bin=args.extensa_bin,
        nimblechonk_bin=args.nimblechonk_bin,
        model=args.model,
        nimblechonk_model=args.nimblechonk_model,
        dflash=args.dflash,
        dfly2=args.dfly2,
        suites=suites,
        quick=args.quick,
        json_out=args.json_out,
        md_out=args.md_out,
        host=args.host,
        port=args.port,
        ctx=args.ctx,
        effort=args.effort,
        min_p=args.min_p,
        extensa_extra_args=args.extensa_extra_args,
        nimblechonk_extra_args=args.nimblechonk_extra_args,
        extensa_env=parse_env_pairs(args.extensa_env),
        nimblechonk_env=parse_env_pairs(args.nimblechonk_env),
        gold_26=args.gold_26,
        gold_2k=args.gold_2k,
        ids_26=args.ids_26,
        ids_2k=args.ids_2k,
        kld_vocab=args.kld_vocab,
        kld_limit=args.kld_limit,
        kld_2k_limit=args.kld_2k_limit,
        self_gold=not args.no_self_gold,
        self_gold_dense_mode=args.self_gold_dense_mode,
        long_sizes=long_sizes,
        cooldown_sec=cooldown,
        no_gpu_wait=args.no_gpu_wait,
        request_timeout_s=args.request_timeout,
        startup_timeout_s=args.startup_timeout,
        gpu_index=args.gpu_index,
        extensa_url=args.extensa_url,
        nimblechonk_url=args.nimblechonk_url,
        suite3_disk_cache=not args.no_suite3_disk_cache,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    if not cfg.model and not (
        (cfg.engine == "extensa" and cfg.extensa_url)
        or (cfg.engine == "nimblechonk" and cfg.nimblechonk_url)
        or (cfg.engine == "both" and cfg.extensa_url and cfg.nimblechonk_url)
    ):
        parser.error("--model is required unless attaching via --extensa-url/--nimblechonk-url")

    def _on_signal(signum: int, _frame: Any) -> None:
        _cleanup_all_active_procs()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    report = run_benchmark_suite(cfg)
    md = render_markdown_report(report)

    if cfg.json_out is not None:
        cfg.json_out.parent.mkdir(parents=True, exist_ok=True)
        cfg.json_out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if cfg.md_out is not None:
        cfg.md_out.parent.mkdir(parents=True, exist_ok=True)
        cfg.md_out.write_text(md, encoding="utf-8")
    print(md, end="")
    return 0 if report["summary_verdict"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
