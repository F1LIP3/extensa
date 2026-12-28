#!/usr/bin/env python3
"""Check that every public .hpp header under include/extensa/ compiles standalone.

For each header, invokes the C++20 compiler with `-fsyntax-only` on a synthetic
translation unit containing only `#include "<header>"`. Exit 0 when all headers
compile cleanly; exit 1 on any failure. Zero third-party dependencies.

Usage:
  python3 -B scripts/check_headers.py [--root DIR] [--cxx g++] [--cuda-path DIR] [--jobs N]
  python3 -B scripts/check_headers.py --self-test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(ROOT_DEFAULT) not in sys.path:
    sys.path.insert(0, str(ROOT_DEFAULT))

import configure  # noqa: E402

WARN_FLAGS = (
    "-Wall",
    "-Wextra",
    "-Wno-unused-parameter",
    "-Wshadow",
    "-Wformat=2",
    "-Wundef",
    "-Wnull-dereference",
    "-Werror",
)

# Optional-backend headers are checked with their feature defines enabled as well.
EXTRA_DEFINES_BY_REL = {
    "extensa/models/qwen4_moe/vision_npu.hpp": ("ENABLE_EXPERIMENTAL_NPU_VISION=1",),
    "extensa/models/qwen4_moe/vk_engine.hpp": ("ENABLE_EXPERIMENTAL_VK_IGPU=1", "EXTENSA_NO_CUDA=1"),
    "extensa/models/qwen4_moe/vk_layers.hpp": ("ENABLE_EXPERIMENTAL_VK_IGPU=1", "EXTENSA_NO_CUDA=1"),
    "extensa/models/qwen4_moe/vk_model.hpp": ("ENABLE_EXPERIMENTAL_VK_IGPU=1", "EXTENSA_NO_CUDA=1"),
    "extensa/ops/vk_igpu_nvfp4.hpp": ("ENABLE_EXPERIMENTAL_VK_IGPU=1",),
}


def discover_headers(root: Path) -> list[Path]:
    inc = root / "include" / "extensa"
    if not inc.is_dir():
        return []
    return sorted(p for p in inc.rglob("*.hpp") if p.is_file())


def check_one_header(
    root: Path,
    header: Path,
    cxx: str,
    cuda_inc: str | None,
    extra_defines: tuple[str, ...] = (),
) -> tuple[str, int, str]:
    rel = header.relative_to(root / "include").as_posix()
    cmd = [cxx, "-std=c++20", "-fsyntax-only", *WARN_FLAGS, "-fno-rtti", f"-I{root / 'include'}"]
    if cuda_inc and Path(cuda_inc).is_dir():
        cmd.append(f"-I{cuda_inc}")
    cmd.append("-DEXTENSA_MODEL_QWEN4_MOE=1")
    for d in extra_defines:
        cmd.append(f"-D{d}")
    cmd.extend(["-x", "c++", "-"])
    proc = subprocess.run(cmd, input=f'#include "{rel}"\n', capture_output=True, text=True)
    return rel, proc.returncode, proc.stderr.strip()


def check_all(root: Path, cxx: str, cuda_path: str | None, jobs: int) -> int:
    headers = discover_headers(root)
    if not headers:
        print(f"FAIL: no public .hpp headers found under {root / 'include' / 'extensa'}", file=sys.stderr)
        return 1

    resolved_cuda = cuda_path or configure.detect_cuda_path(target_os="linux")
    cuda_inc = os.path.join(resolved_cuda, "include") if resolved_cuda else None

    tasks: list[tuple[Path, tuple[str, ...]]] = []
    for h in headers:
        rel = h.relative_to(root / "include").as_posix()
        tasks.append((h, ()))
        if rel in EXTRA_DEFINES_BY_REL:
            tasks.append((h, EXTRA_DEFINES_BY_REL[rel]))

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = [pool.submit(check_one_header, root, h, cxx, cuda_inc, defs) for h, defs in tasks]
        for fut, (_, defs) in zip(futs, tasks):
            rel, rc, err = fut.result()
            if rc != 0:
                failures += 1
                suffix = f" ({', '.join(defs)})" if defs else ""
                print(f"FAIL: include/{rel}{suffix}\n{err}", file=sys.stderr)

    if failures:
        print(f"FAIL: {failures}/{len(tasks)} standalone header checks failed", file=sys.stderr)
        return 1
    print(f"PASS: {len(headers)} public .hpp headers ({len(tasks)} checks) compile standalone with -Werror")
    return 0


def self_test(cxx: str) -> int:
    with tempfile.TemporaryDirectory(prefix="check_headers_") as td:
        root = Path(td)
        inc = root / "include" / "extensa" / "core"
        inc.mkdir(parents=True)
        (inc / "good.hpp").write_text("#pragma once\n#include <cstdint>\ninline uint32_t ok_fn() { return 42u; }\n")
        assert check_all(root, cxx, cuda_path="", jobs=2) == 0, "clean header must pass"
        (inc / "bad.hpp").write_text("#pragma once\ninline uint32_t missing_inc() { return 0u; }\n")
        assert check_all(root, cxx, cuda_path="", jobs=2) == 1, "missing <cstdint> header must fail"
    print("PASS: check_headers self-test")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT_DEFAULT, help="repository root")
    ap.add_argument("--cxx", default="g++", help="C++ compiler (default: g++)")
    ap.add_argument("--cuda-path", default=None, help="CUDA toolkit root (default: auto-detect)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="parallel jobs")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-test in a temp dir")
    args = ap.parse_args()
    if args.self_test:
        return self_test(args.cxx)
    return check_all(args.root, args.cxx, args.cuda_path, args.jobs)


if __name__ == "__main__":
    sys.exit(main())
