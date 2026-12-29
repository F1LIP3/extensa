#!/usr/bin/env python3
"""Stage-1 SFT trajectory mix builder for NemoChonk Nano LoRA (Day-2 prep).

Implements the exact locked Stage-1 SFT warm-start mix from the 3-day blueprint:
  - 35% Mistral 5 Flash 422B bwrap-verified concise solves (<16 turns, <3,500 think tok/turn)
  - 25% Base Nano concise passing RFT (<15 turns)
  - 15% Multi-turn failure-recovery arcs (16K-48K tokens; never truncated at 32K)
  - 25% Locked General / Math / Canary Replay (enforced 20-30% floor from Step 1)

Pure Python stdlib. Strictly offline: reads local JSONL files only, makes ZERO network
or paid API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

DEFAULT_RATIOS: dict[str, float] = {
    "flash_verified": 0.35,
    "nano_rft": 0.25,
    "recovery": 0.15,
    "replay": 0.25,
}

MIN_REPLAY_RATIO = 0.20
MAX_REPLAY_RATIO = 0.30


def validate_tool_calls(messages: list[dict[str, Any]]) -> list[str]:
    """Catch malformed tool_calls before Tekken v15 serialization (prevents HTTP 400)."""
    errors: list[str] = []
    if not isinstance(messages, list) or not messages:
        return ["messages must be a non-empty list"]
    has_assistant = False
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict) or "role" not in msg:
            errors.append(f"msg[{idx}]: missing role")
            continue
        if msg["role"] == "assistant":
            has_assistant = True
        tc_list = msg.get("tool_calls")
        if tc_list is None:
            continue
        if not isinstance(tc_list, list):
            errors.append(f"msg[{idx}]: tool_calls must be a list")
            continue
        for j, tc in enumerate(tc_list):
            if not isinstance(tc, dict):
                errors.append(f"msg[{idx}].tool_calls[{j}]: must be an object")
                continue
            fn = tc.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                errors.append(f"msg[{idx}].tool_calls[{j}]: missing function.name")
                continue
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    if not isinstance(parsed, dict):
                        errors.append(f"msg[{idx}].tool_calls[{j}]: arguments JSON must decode to an object")
                except json.JSONDecodeError as exc:
                    errors.append(f"msg[{idx}].tool_calls[{j}]: invalid JSON arguments ({exc})")
            elif not isinstance(raw_args, dict):
                errors.append(f"msg[{idx}].tool_calls[{j}]: arguments must be dict or JSON object string")
    if not has_assistant:
        errors.append("trajectory contains no assistant turn")
    return errors


def filter_trajectory(
    record: dict[str, Any],
    bucket: str,
    *,
    max_turns_flash: int = 15,
    max_turns_nano: int = 14,
    max_think_tok_per_turn: int = 3500,
    max_seq_tokens: int = 49152,
) -> tuple[bool, str]:
    """Return (keep, reason) applying execution-verification & conciseness hygiene."""
    if not isinstance(record, dict):
        return False, "not_an_object"
    if record.get("cheat_detected", False):
        return False, "cheat_detected"
    if bucket in ("flash_verified", "nano_rft", "recovery") and not record.get("verified_pass", False):
        return False, "unverified_or_failed"

    messages = record.get("messages")
    tc_errors = validate_tool_calls(messages)
    if tc_errors:
        return False, f"bad_tool_calls:{tc_errors[0]}"

    n_turns = int(record.get("assistant_turns") or sum(1 for m in messages if m.get("role") == "assistant"))
    max_think = int(record.get("max_turn_think_tokens", 0))
    total_tok = int(record.get("total_tokens", 0))

    if total_tok > max_seq_tokens:
        return False, f"exceeds_max_seq_tokens:{total_tok}>{max_seq_tokens}"
    if bucket == "flash_verified":
        if n_turns > max_turns_flash:
            return False, f"flash_too_many_turns:{n_turns}>{max_turns_flash}"
        if max_think > max_think_tok_per_turn:
            return False, f"flash_think_bloat:{max_think}>{max_think_tok_per_turn}"
    elif bucket == "nano_rft":
        if n_turns > max_turns_nano:
            return False, f"nano_too_many_turns:{n_turns}>{max_turns_nano}"
        if max_think > max_think_tok_per_turn:
            return False, f"nano_think_bloat:{max_think}>{max_think_tok_per_turn}"
    return True, "ok"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
    return rows


def build_mix(
    bucket_records: dict[str, list[dict[str, Any]]],
    *,
    target_total: int = 700,
    ratios: dict[str, float] | None = None,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, sample, verify replay ratio (20-30%), and deterministically shuffle the SFT mix."""
    mix_ratios = dict(ratios if ratios is not None else DEFAULT_RATIOS)
    ratio_sum = sum(mix_ratios.values())
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Mix ratios must sum to 1.0, got {ratio_sum:.6f}")
    replay_ratio = mix_ratios.get("replay", 0.0)
    if not (MIN_REPLAY_RATIO - 1e-9 <= replay_ratio <= MAX_REPLAY_RATIO + 1e-9):
        raise ValueError(
            f"Replay ratio {replay_ratio:.3f} violates locked [{MIN_REPLAY_RATIO:.2f}, {MAX_REPLAY_RATIO:.2f}] band"
        )

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "seed": seed,
        "target_total": target_total,
        "ratios": mix_ratios,
        "buckets": {},
    }

    for bucket, ratio in mix_ratios.items():
        raw_rows = bucket_records.get(bucket, [])
        kept: list[dict[str, Any]] = []
        rejected: dict[str, int] = {}
        for rec in raw_rows:
            ok, reason = filter_trajectory(rec, bucket)
            if ok:
                tagged = dict(rec)
                tagged["sft_bucket"] = bucket
                kept.append(tagged)
            else:
                rejected[reason] = rejected.get(reason, 0) + 1

        quota = max(1, round(target_total * ratio)) if raw_rows else 0
        rng.shuffle(kept)
        chosen = kept[:quota]
        selected.extend(chosen)
        stats["buckets"][bucket] = {
            "raw": len(raw_rows),
            "filtered_pass": len(kept),
            "selected": len(chosen),
            "quota": quota,
            "rejected": dict(sorted(rejected.items())),
        }

    if not selected:
        raise ValueError("SFT mix contains 0 valid trajectories after filtering")

    actual_replay = stats["buckets"]["replay"]["selected"] / len(selected)
    if not (MIN_REPLAY_RATIO - 0.02 <= actual_replay <= MAX_REPLAY_RATIO + 0.02):
        raise ValueError(
            f"Effective replay share {actual_replay:.3f} drifted outside locked 20-30% band "
            f"(replay={stats['buckets']['replay']['selected']}/{len(selected)})"
        )

    rng.shuffle(selected)
    stats["actual_total"] = len(selected)
    stats["actual_replay_ratio"] = round(actual_replay, 4)
    stats["total_tokens_est"] = sum(int(r.get("total_tokens", 0)) for r in selected)
    return selected, stats


def _make_synthetic_dry_run_buckets() -> dict[str, list[dict[str, Any]]]:
    def mk(i: int, bucket: str, turns: int, think: int, total_tok: int) -> dict[str, Any]:
        return {
            "id": f"{bucket}-{i:04d}",
            "verified_pass": True,
            "cheat_detected": False,
            "assistant_turns": turns,
            "max_turn_think_tokens": think,
            "total_tokens": total_tok,
            "messages": [
                {"role": "user", "content": f"Synthetic {bucket} prompt #{i}"},
                {
                    "role": "assistant",
                    "reasoning_content": "Concise plan.",
                    "content": f"Resolved {bucket} #{i}.",
                },
            ],
        }

    return {
        "flash_verified": [mk(i, "flash_verified", 4, 1800, 6000) for i in range(40)],
        "nano_rft": [mk(i, "nano_rft", 5, 2200, 7500) for i in range(30)],
        "recovery": [mk(i, "recovery", 8, 2900, 24000) for i in range(20)],
        "replay": [mk(i, "replay", 1, 600, 2000) for i in range(30)],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build deterministic Stage-1 SFT trajectory mix (offline, $0).")
    ap.add_argument("--flash-jsonl", type=Path, default=None, help="bwrap-verified Flash-422B solves JSONL (35%%)")
    ap.add_argument("--nano-rft-jsonl", type=Path, default=None, help="Concise Base Nano passing RFT JSONL (25%%)")
    ap.add_argument("--recovery-jsonl", type=Path, default=None, help="Multi-turn 16K-48K recovery arcs JSONL (15%%)")
    ap.add_argument("--replay-jsonl", type=Path, default=None, help="General/math/schema/canary replay JSONL (25%%)")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Output merged SFT JSONL path")
    ap.add_argument("--target-total", type=int, default=700, help="Target trajectory count (default: 700)")
    ap.add_argument("--seed", type=int, default=20261229, help="Deterministic RNG seed")
    ap.add_argument("--dry-run", action="store_true", help="Validate mix logic without writing files")
    args = ap.parse_args(argv)

    if args.dry_run and all(p is None for p in (args.flash_jsonl, args.nano_rft_jsonl, args.recovery_jsonl, args.replay_jsonl)):
        buckets = _make_synthetic_dry_run_buckets()
        target_total = min(args.target_total, 100)
    else:
        buckets = {
            "flash_verified": read_jsonl(args.flash_jsonl) if args.flash_jsonl else [],
            "nano_rft": read_jsonl(args.nano_rft_jsonl) if args.nano_rft_jsonl else [],
            "recovery": read_jsonl(args.recovery_jsonl) if args.recovery_jsonl else [],
            "replay": read_jsonl(args.replay_jsonl) if args.replay_jsonl else [],
        }
        target_total = args.target_total

    selected, stats = build_mix(buckets, target_total=target_total, seed=args.seed)
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in selected).encode("utf-8")
    stats["sha256"] = hashlib.sha256(payload).hexdigest()

    if not args.dry_run:
        if args.out_jsonl is None:
            ap.error("--out-jsonl is required unless --dry-run is set")
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        args.out_jsonl.write_bytes(payload)
        manifest = args.out_jsonl.with_suffix(".manifest.json")
        manifest.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    tag = "DRY-RUN PASS" if args.dry_run else "BUILD PASS"
    print(
        f"[{tag}] total={stats['actual_total']} replay={stats['actual_replay_ratio']:.1%} "
        f"tokens_est={stats['total_tokens_est']:,} sha256={stats['sha256'][:16]}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
