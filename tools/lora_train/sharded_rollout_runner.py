#!/usr/bin/env python3
"""Deterministic multi-GPU rollout sharding orchestrator for Wave 3 RLVR.

Splits uncompleted tasks across N isolated GPUs (`CUDA_VISIBLE_DEVICES=i`),
launching one `batched_rollout_engine.py` worker process per GPU with proportional
CPU sandbox `--workers`, and atomically merging per-task `<sha256(task_id)>.jsonl`
checkpoints into the target `--output` directory.

Resume-safe:
  - Tasks whose non-empty `<sha256(task_id)>.jsonl` already exists in `--output`
    (with no sibling `.error.json`) are skipped BEFORE sharding so remaining work
    is evenly re-balanced across all active GPUs.
  - On partial worker failure, any completed clean per-task `.jsonl` checkpoints
    are salvaged into `--output` before raising so resume never discards work.
  - Single-GPU (`--gpu-count 1`) delegates cleanly without creating shard overhead.

Pure Python stdlib (zero third-party deps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

LORA_TRAIN_DIR = Path(__file__).resolve().parent
if str(LORA_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(LORA_TRAIN_DIR))

if __package__:
    from .async_sandbox_runner import add_toolchain_options
else:
    from async_sandbox_runner import add_toolchain_options


DEFAULT_MAX_TOKENS = 16384


def task_checkpoint_filename(task_id: Any) -> str:
    """Exact mirror of `batched_rollout_engine.py` per-task checkpoint filename."""
    return hashlib.sha256(str(task_id).encode("utf-8")).hexdigest() + ".jsonl"


def load_tasks_strict(tasks_path: Path) -> list[dict[str, Any]]:
    """Load task JSONL rows, rejecting missing or duplicate `task_id`s."""
    if not tasks_path.is_file():
        raise FileNotFoundError(f"Tasks JSONL not found: {tasks_path}")
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(tasks_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {tasks_path}:{lineno}: {exc}") from exc
        tid = str(row.get("task_id", "")).strip()
        if not tid:
            raise ValueError(f"Missing or empty task_id in {tasks_path}:{lineno}")
        if tid in seen:
            raise ValueError(f"Duplicate task_id {tid!r} in {tasks_path}:{lineno}")
        seen.add(tid)
        tasks.append(row)
    return tasks


def filter_pending_tasks(
    tasks: Sequence[dict[str, Any]],
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split tasks into (pending, already_completed) based on clean checkpoints in `output_dir`."""
    pending: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    for task in tasks:
        ckpt = output_dir / task_checkpoint_filename(task["task_id"])
        err = ckpt.with_suffix(".error.json")
        if ckpt.is_file() and ckpt.stat().st_size > 0 and not err.exists():
            completed.append(task)
        else:
            pending.append(task)
    return pending, completed


def shard_tasks_round_robin(
    tasks: Sequence[dict[str, Any]],
    num_shards: int,
) -> list[list[dict[str, Any]]]:
    """Deterministically sort tasks by `task_id` and distribute round-robin across active shards."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not tasks:
        return []
    ordered = sorted(tasks, key=lambda t: str(t["task_id"]))
    active = min(num_shards, len(ordered))
    shards: list[list[dict[str, Any]]] = [[] for _ in range(active)]
    for idx, task in enumerate(ordered):
        shards[idx % active].append(task)
    return shards


def parse_gpu_ids(gpu_count: int, gpu_ids_arg: str | None) -> list[str]:
    """Resolve explicit `--gpu-ids` or default `0..gpu_count-1` list."""
    if gpu_ids_arg:
        ids = [tok.strip() for tok in gpu_ids_arg.split(",") if tok.strip()]
        if not ids:
            raise ValueError("--gpu-ids produced an empty GPU list")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate entries in --gpu-ids: {gpu_ids_arg!r}")
        return ids
    if gpu_count < 1:
        raise ValueError(f"--gpu-count must be >= 1, got {gpu_count}")
    return [str(i) for i in range(gpu_count)]


def build_engine_argv(
    args: argparse.Namespace,
    *,
    tasks_path: Path,
    output_dir: Path,
    workers: int,
    endpoints: Sequence[str] | None = None,
) -> list[str]:
    """Build exact `batched_rollout_engine.py` CLI argv for one shard worker."""
    argv = [
        str(args.python),
        "-u",
        str(args.engine),
        "--tasks",
        str(tasks_path),
        "--output",
        str(output_dir),
        "--backend",
        str(args.backend),
        "--workers",
        str(max(1, int(workers))),
        "--rollout-wall",
        str(args.rollout_wall),
        "--batch-size",
        str(args.batch_size),
        "--group-size",
        str(args.group_size),
        "--probe",
        str(args.probe),
        "--max-tokens",
        str(args.max_tokens),
        "--max-turns",
        str(args.max_turns),
        "--lora-scale",
        str(args.lora_scale),
    ]
    if args.backend == "live":
        if not args.model:
            raise ValueError("--backend live requires --model")
        argv.extend(["--model", str(args.model)])
        if getattr(args, "adapter", None):
            argv.extend(["--adapter", str(args.adapter)])
    else:
        ep = list(endpoints or ())
        if not ep:
            raise ValueError("--backend extensa requires --endpoints")
        argv.extend(["--endpoints", *ep])
        argv.extend(["--per-endpoint-concurrency", str(args.per_endpoint_concurrency)])
        if args.no_logprobs:
            argv.append("--no-logprobs")
    if args.toolchains:
        for tool in args.toolchains:
            argv.extend(["--toolchain", str(tool)])
    if args.sandbox_venv:
        argv.extend(["--sandbox-venv", str(args.sandbox_venv)])
    if getattr(args, "allow_container_subproc_fallback", False):
        argv.append("--allow-container-subproc-fallback")
    return argv


def _write_jsonl_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, delete=False, encoding="utf-8"
    ) as stream:
        try:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(stream.name)
            raise
    os.replace(stream.name, path)


def _salvage_and_merge_shard(shard_out: Path, final_out: Path) -> tuple[int, list[str]]:
    """Atomically move clean `.jsonl` checkpoints to `final_out` and collect any `.error.json` names."""
    moved = 0
    errors: list[str] = []
    if not shard_out.is_dir():
        return moved, errors
    for err_file in sorted(shard_out.glob("*.error.json")):
        errors.append(err_file.name)
        os.replace(err_file, final_out / err_file.name)
    for ckpt in sorted(shard_out.glob("*.jsonl")):
        if ckpt.stat().st_size <= 0:
            continue
        if (final_out / ckpt.with_suffix(".error.json").name).exists():
            continue
        os.replace(ckpt, final_out / ckpt.name)
        moved += 1
    return moved, errors


def run_sharded_rollouts(args: argparse.Namespace) -> dict[str, Any]:
    """Execute sharded rollout collection and merge checkpoints into `args.output`."""
    t0 = time.monotonic()
    tasks = load_tasks_strict(args.tasks)
    gpu_ids = parse_gpu_ids(args.gpu_count, args.gpu_ids)
    total_workers = int(args.total_workers) if args.total_workers and args.total_workers > 0 else (os.cpu_count() or 1)

    flat_endpoints: list[str] = []
    if args.endpoints:
        flat_endpoints = [u.strip() for item in args.endpoints for u in item.split(",") if u.strip()]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    pending, completed = filter_pending_tasks(tasks, output_dir)

    if not pending:
        return {
            "total_tasks": len(tasks),
            "completed_before": len(completed),
            "dispatched_tasks": 0,
            "merged_new": 0,
            "shards_used": 0,
            "gpu_ids": [],
            "workers_per_shard": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    max_shards = len(gpu_ids) if args.backend == "live" else max(1, min(len(gpu_ids), len(flat_endpoints) or 1))
    shards = shard_tasks_round_robin(pending, max_shards)
    active_shards = len(shards)
    active_gpus = gpu_ids[:active_shards]
    workers_per_shard = max(1, total_workers // active_shards)

    # Single active shard: run directly into output_dir (skip temp staging merge overhead).
    if active_shards == 1:
        with tempfile.TemporaryDirectory(dir=output_dir, prefix=".shard-single-") as tmp:
            shard_tasks_path = Path(tmp) / "tasks.jsonl"
            _write_jsonl_atomic(shard_tasks_path, shards[0])
            ep_slice = flat_endpoints if args.backend == "extensa" else None
            argv = build_engine_argv(
                args,
                tasks_path=shard_tasks_path,
                output_dir=output_dir,
                workers=workers_per_shard,
                endpoints=ep_slice,
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if args.backend == "live":
                env["CUDA_VISIBLE_DEVICES"] = active_gpus[0]
            proc = subprocess.run(argv, env=env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Single-shard rollout worker (GPU {active_gpus[0]}) exited with code {proc.returncode}"
                )

        err_files = sorted(p.name for p in output_dir.glob("*.error.json"))
        if err_files:
            raise RuntimeError(f"Rollout produced {len(err_files)} error checkpoints: {err_files[:5]}")
        missing = [
            str(t["task_id"])
            for t in shards[0]
            if not (output_dir / task_checkpoint_filename(t["task_id"])).is_file()
            or (output_dir / task_checkpoint_filename(t["task_id"])).stat().st_size == 0
        ]
        if missing:
            raise RuntimeError(f"Rollout finished with {len(missing)} missing task checkpoints: {missing[:5]}")
        return {
            "total_tasks": len(tasks),
            "completed_before": len(completed),
            "dispatched_tasks": len(pending),
            "merged_new": len(pending),
            "shards_used": 1,
            "gpu_ids": active_gpus,
            "workers_per_shard": workers_per_shard,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    staging_root = output_dir / ".shards"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True, exist_ok=True)

    procs: list[tuple[int, str, Path, subprocess.Popen[Any]]] = []
    try:
        for idx, shard_rows in enumerate(shards):
            gpu_id = active_gpus[idx]
            shard_tasks_path = staging_root / f"shard_{idx}.jsonl"
            shard_out_dir = staging_root / f"shard_{idx}_out"
            shard_out_dir.mkdir(parents=True, exist_ok=True)
            _write_jsonl_atomic(shard_tasks_path, shard_rows)

            ep_slice: list[str] | None = None
            if args.backend == "extensa":
                ep_slice = [u for i, u in enumerate(flat_endpoints) if i % active_shards == idx]
            argv = build_engine_argv(
                args,
                tasks_path=shard_tasks_path,
                output_dir=shard_out_dir,
                workers=workers_per_shard,
                endpoints=ep_slice,
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if args.backend == "live":
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
            proc = subprocess.Popen(argv, env=env)
            procs.append((idx, gpu_id, shard_out_dir, proc))

        failures: list[str] = []
        # Monitor all children; fail-fast terminate siblings if any worker aborts.
        remaining_procs = list(procs)
        while remaining_procs:
            still_running: list[tuple[int, str, Path, subprocess.Popen[Any]]] = []
            for item in remaining_procs:
                idx, gpu_id, shard_out_dir, proc = item
                rc = proc.poll()
                if rc is None:
                    still_running.append(item)
                elif rc != 0:
                    failures.append(f"shard {idx} (GPU {gpu_id}) exit={rc}")
            if failures and still_running:
                for _, _, _, proc in still_running:
                    proc.terminate()
                deadline = time.monotonic() + 10.0
                for _, _, _, proc in still_running:
                    wait_s = max(0.1, deadline - time.monotonic())
                    try:
                        proc.wait(timeout=wait_s)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                break
            remaining_procs = still_running
            if remaining_procs:
                time.sleep(0.1)
    except BaseException:
        for _, _, _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for _, _, _, proc in procs:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        raise

    # Always salvage clean completed checkpoints before checking failures so resume preserves work.
    total_merged = 0
    all_errors: list[str] = []
    for _, _, shard_out_dir, _ in procs:
        moved, errs = _salvage_and_merge_shard(shard_out_dir, output_dir)
        total_merged += moved
        all_errors.extend(errs)

    if failures:
        raise RuntimeError(
            f"Sharded rollout failed ({'; '.join(failures)}); salvaged {total_merged} completed checkpoints"
        )
    if all_errors:
        raise RuntimeError(
            f"Sharded rollout produced {len(all_errors)} error checkpoints ({all_errors[:5]}); "
            f"salvaged {total_merged} completed checkpoints"
        )

    missing = [
        str(t["task_id"])
        for t in pending
        if not (output_dir / task_checkpoint_filename(t["task_id"])).is_file()
        or (output_dir / task_checkpoint_filename(t["task_id"])).stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(
            f"Sharded rollout finished with {len(missing)}/{len(pending)} missing checkpoints: {missing[:5]}"
        )

    shutil.rmtree(staging_root, ignore_errors=True)
    return {
        "total_tasks": len(tasks),
        "completed_before": len(completed),
        "dispatched_tasks": len(pending),
        "merged_new": total_merged,
        "shards_used": active_shards,
        "gpu_ids": active_gpus,
        "workers_per_shard": workers_per_shard,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-count", type=int, default=1, help="Number of GPUs to shard rollouts across")
    parser.add_argument("--gpu-ids", default=None, help="Optional comma-separated GPU IDs (default: 0..gpu-count-1)")
    parser.add_argument("--total-workers", type=int, default=0, help="Total CPU sandbox workers across all shards (0 = nproc)")
    parser.add_argument(
        "--engine",
        type=Path,
        default=Path(__file__).resolve().with_name("batched_rollout_engine.py"),
        help="Path to batched_rollout_engine.py",
    )
    parser.add_argument("--python", default=sys.executable, help="Python executable for shard workers")
    parser.add_argument("--tasks", type=Path, required=True, help="Input tasks JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Final merged per-task JSONL output directory")
    parser.add_argument("--backend", choices=("live", "extensa"), default="live")
    parser.add_argument("--model", help="Base model or adapter path for --backend live")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path forwarded when set")
    parser.add_argument("--endpoints", nargs="+", help="Replica base URLs for --backend extensa")
    parser.add_argument("--per-endpoint-concurrency", type=int, default=1)
    parser.add_argument("--no-logprobs", action="store_true")
    add_toolchain_options(parser)
    parser.add_argument("--rollout-wall", type=float, default=1800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--probe", type=int, choices=(0, 3, 4), default=4)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--lora-scale", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true", help="Print sharding plan without launching workers")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if min(args.gpu_count, args.batch_size, args.group_size, args.max_tokens, args.max_turns, args.per_endpoint_concurrency) < 1:
        parser.error("limits and --gpu-count must be positive")
    if args.no_logprobs and args.backend != "extensa":
        parser.error("--no-logprobs is only supported with --backend extensa")
    if args.backend == "live" and not args.model:
        parser.error("--backend live requires --model")
    if args.backend == "extensa" and not args.endpoints:
        parser.error("--backend extensa requires --endpoints")

    if args.dry_run:
        gpu_ids = parse_gpu_ids(args.gpu_count, args.gpu_ids)
        tasks = load_tasks_strict(args.tasks) if args.tasks.is_file() else []
        pending, completed = filter_pending_tasks(tasks, args.output)
        shards = shard_tasks_round_robin(pending, len(gpu_ids))
        total_workers = int(args.total_workers) if args.total_workers and args.total_workers > 0 else (os.cpu_count() or 1)
        workers_per_shard = max(1, total_workers // max(1, len(shards)))
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "total_tasks": len(tasks),
                    "completed_before": len(completed),
                    "pending_tasks": len(pending),
                    "gpu_ids": gpu_ids[: len(shards)],
                    "shard_sizes": [len(s) for s in shards],
                    "workers_per_shard": workers_per_shard,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    summary = run_sharded_rollouts(args)
    print(
        f"[SHARDED ROLLOUT PASS] shards={summary['shards_used']} gpus={summary['gpu_ids']} "
        f"dispatched={summary['dispatched_tasks']} merged={summary['merged_new']} "
        f"completed_before={summary['completed_before']} ({summary['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
