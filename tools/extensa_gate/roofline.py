"""Empirical hardware roofs (`extensa-test --calibrate-roofs`) and the pre-flight SOL gate."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

GPU_LOCK = "/tmp/extensa-gpu.lock"
SATURATED_PCT = 88.0
ROOF_KEYS = {"dram": "dram_read_gb_s", "l2": "l2_read_gb_s", "pcie_h2d": "pcie_h2d_gb_s",
             "pcie_d2h": "pcie_d2h_gb_s", "host": "host_read_gb_s"}


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "extensa" / "roofs"


def fingerprint(name: str, uuid: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return f"{slug}-{uuid.lower().replace('gpu-', '')[:8]}"


def visible_gpu(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """nvidia-smi `-i` selector for CUDA device 0 under CUDA_VISIBLE_DEVICES: a UUID/MIG id
    as given, or a physical index (which matches CUDA order only with CUDA_DEVICE_ORDER=PCI_BUS_ID).
    None when no GPU is visible."""
    env = os.environ if env is None else env
    raw = env.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return "0"
    first = raw.split(",")[0].strip()
    if not first or first.startswith("-"):
        return None
    return first


def list_gpus(run: Callable = subprocess.run) -> List[Tuple[int, str, str]]:
    """(nvidia-smi index, name, uuid) for every GPU; [] when nvidia-smi is unavailable."""
    try:
        out = run(["nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"],
                  capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            gpus.append((int(parts[0]), parts[1], parts[2]))
    return gpus


def query_fingerprint(run: Callable = subprocess.run, env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Fingerprint of CUDA device 0. A GPU-UUID selector is matched by UUID. A numeric ordinal
    is trusted as an nvidia-smi index only with one GPU or CUDA_DEVICE_ORDER=PCI_BUS_ID (CUDA's
    default FASTEST_FIRST order can differ); otherwise None, and the caller falls back."""
    env = os.environ if env is None else env
    device = visible_gpu(env)
    gpus = list_gpus(run) if device is not None else []
    if device is None or not gpus:
        return None
    if device.isdigit():
        if len(gpus) > 1 and env.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            return None
        match = [g for g in gpus if g[0] == int(device)]
    else:
        match = [g for g in gpus if g[2].lower().startswith(device.lower())]
    return fingerprint(match[0][1], match[0][2]) if match else None


def query_clocks(run: Callable = subprocess.run, env: Optional[Dict[str, str]] = None) -> Optional[Dict]:
    """Memory clock and P-state right after calibration (best effort): DRAM GB/s tracks them,
    e.g. a laptop GPU idling in P2 reads ~6% below its P0 roof."""
    device = visible_gpu(env)
    if device is None:
        return None
    try:
        out = run(["nvidia-smi", "--query-gpu=clocks.mem,clocks.max.mem,pstate", "--format=csv,noheader,nounits",
                   "-i", device], capture_output=True, text=True, timeout=10, check=True).stdout
        mem, mem_max, pstate = (x.strip() for x in out.strip().splitlines()[0].split(","))
        return {"mem_clock_mhz": int(mem), "mem_clock_max_mhz": int(mem_max), "pstate": pstate}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _lock_held_by_ancestor(path: str) -> bool:
    """True when we run under `flock <path> ...` (Linux /proc walk); re-locking would deadlock."""
    pid = os.getppid()
    for _ in range(16):
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return False
        if argv and os.path.basename(argv[0]) == b"flock" and path.encode() in argv:
            return True
        pid = int(stat.rsplit(")", 1)[1].split()[1])
        if pid <= 1:
            return False
    return False


@contextlib.contextmanager
def gpu_lock(path: str = GPU_LOCK) -> Iterator[None]:
    try:
        import fcntl
    except ImportError:  # Windows: no shared GPU lock convention
        fcntl = None
    if fcntl is None or _lock_held_by_ancestor(path):
        yield
        return
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def calibrate(build_dir: str, run: Callable = subprocess.run, out_dir: Optional[Path] = None) -> Dict:
    binary = str(Path(build_dir) / "extensa-test")
    with gpu_lock():
        proc = run([binary, "--calibrate-roofs"], capture_output=True, text=True, timeout=600)
        clocks = query_clocks(run)
    if proc.returncode != 0:
        raise RuntimeError(f"calibration failed ({proc.returncode}): {proc.stderr.strip()[-400:]}")
    roofs = json.loads(proc.stdout[proc.stdout.index("{"):])
    if roofs.get("coverage_verified") is not True:
        raise RuntimeError("calibration output lacks coverage_verified=true; rebuild extensa-test")
    roofs["clocks_after"] = clocks
    roofs["fingerprint"] = fingerprint(roofs["gpu"]["name"], roofs["gpu"]["uuid"])
    target = (out_dir or cache_dir()) / f"{roofs['fingerprint']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(roofs, indent=2) + "\n", encoding="utf-8")
    roofs["cache_path"] = str(target)
    return roofs


def validate_roofs(data: Dict, source: str) -> Dict:
    """Fail closed: only roofs whose probe proved exact read coverage are usable."""
    if not isinstance(data, dict) or data.get("coverage_verified") is not True:
        raise ValueError(f"{source}: roofs lack coverage_verified=true; re-run `extensa-gate calibrate`")
    for key in ROOF_KEYS.values():
        value = data.get(key)
        if not isinstance(value, (int, float)) or not value > 0:
            raise ValueError(f"{source}: roof {key} missing or not positive")
    return data


def load_roofs(path: Optional[str] = None, run: Callable = subprocess.run,
               env: Optional[Dict[str, str]] = None) -> Dict:
    if path:
        return validate_roofs(json.loads(Path(path).read_text(encoding="utf-8")), path)
    fp = query_fingerprint(run, env)
    device = visible_gpu(os.environ if env is None else env)
    if not fp and (device is None or not device.isdigit()):
        # No GPU visible (-1 / empty) or an unmatched UUID: never fall back to another GPU's roofs.
        raise FileNotFoundError(f"no roofs for CUDA_VISIBLE_DEVICES selection {device!r}; pass --roofs")
    if fp:
        candidates = [cache_dir() / f"{fp}.json"]
    else:  # ambiguous ordinal (multi-GPU without PCI_BUS_ID): fail closed if ordinal is out of range
        gpus = list_gpus(run)
        if device is not None and device.isdigit() and int(device) >= len(gpus):
            raise FileNotFoundError(f"no roofs for CUDA_VISIBLE_DEVICES selection {device!r}; pass --roofs")
        present = {fingerprint(name, uuid) for _, name, uuid in gpus}
        candidates = [cache_dir() / f"{f}.json" for f in sorted(present)]
        candidates = [c for c in candidates if c.is_file()]
        if len(candidates) > 1:
            raise FileNotFoundError("several GPUs have cached roofs; pass --roofs or a GPU-UUID "
                                    "CUDA_VISIBLE_DEVICES")
    if not candidates or not candidates[0].is_file():
        raise FileNotFoundError("no cached roofs for this GPU; run `extensa-gate calibrate` first")
    return validate_roofs(json.loads(candidates[0].read_text(encoding="utf-8")), str(candidates[0]))


_UNITS = {"": 1, "b": 1, "k": 1e3, "kb": 1e3, "m": 1e6, "mb": 1e6, "g": 1e9, "gb": 1e9,
          "kib": 2**10, "mib": 2**20, "gib": 2**30}


def parse_bytes(text: str) -> float:
    m = re.fullmatch(r"\s*([0-9.eE+]+)\s*([a-zA-Z]*)\s*", text)
    if not m or m[2].lower() not in _UNITS:
        raise ValueError(f"bad byte count {text!r}")
    return float(m[1]) * _UNITS[m[2].lower()]


def stage_ms(profile_text: str, stage: str) -> float:
    """Stage time from `extensa --profile` stderr, via the bench_ab.py parsers."""
    from bench_ab import parse_extensa_output  # tools/ is on sys.path via extensa_gate.py

    metrics = parse_extensa_output(profile_text)
    for name in (stage, f"{stage}_ms"):
        value = metrics.get_metric(name)
        if value is not None:
            return float(value)
    raise KeyError(f"stage {stage!r} not found in profile output")


def preflight(bytes_moved: float, ms: float, roofs: Dict, roof: str = "dram",
              hypothesis: str = "") -> Dict:
    roof_gb_s = float(roofs[ROOF_KEYS[roof]])
    achieved = bytes_moved / (ms * 1e6)
    sol = 100.0 * achieved / roof_gb_s
    saturated = sol >= SATURATED_PCT
    verdict = "HEADROOM"
    if saturated:
        verdict = "ROOFLINE_SATURATED_ALLOWED" if hypothesis.strip() else "ROOFLINE_SATURATED"
    return {"verdict": verdict, "pass": verdict != "ROOFLINE_SATURATED", "roof": roof,
            "roof_gb_s": roof_gb_s, "achieved_gb_s": round(achieved, 2), "stage_ms": ms,
            "sol_bw_pct": round(sol, 2), "byte_reduction_hypothesis": hypothesis or None}
