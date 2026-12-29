"""Validate and snapshot an Extensa warm expert profile for a benchmark."""

import hashlib
from pathlib import Path

PROFILE_MAGIC = b"EXWP0001"  # + u32 experts + u64 samples + experts x f32 (engine_cache.cpp)


def snapshot_profile(src, dest_dir):
    """Read and validate an expert profile once; return (snapshot path, sha256, header facts)."""
    data = Path(src).read_bytes()
    if len(data) < 20 or data[:8] != PROFILE_MAGIC:
        raise ValueError(f"--frozen-profile {src}: no {PROFILE_MAGIC.decode()} header (empty or not a profile)")
    experts, samples = int.from_bytes(data[8:12], "little"), int.from_bytes(data[12:20], "little")
    if not experts or len(data) != 20 + 4 * experts:
        raise ValueError(f"--frozen-profile {src}: {len(data)} bytes does not match {experts} experts (truncated?)")
    if not samples:
        raise ValueError(f"--frozen-profile {src}: zero routing samples (a cold profile)")
    snap = Path(dest_dir) / "frozen-profile.bin"
    snap.write_bytes(data)
    return snap, hashlib.sha256(data).hexdigest(), dict(experts=experts, samples=samples, bytes=len(data))
