#!/usr/bin/env python3
"""Deterministic Needle-in-a-Haystack (NIAH) generator & verifier (stdlib-only).

Supports 32K, 128K, 470K, and 650K approximate token contexts with 3 seeded
needle placements (10%, 50%, 90% depth). Can emit a prompt + expected passkeys
manifest, verify responses against an `extensa serve` OpenAI endpoint, or run
a fast offline `--self-test` / `--dry-run`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SUPPORTED_TARGETS = (32_000, 128_000, 470_000, 650_000)
DEFAULT_DEPTHS = (0.10, 0.50, 0.90)
DEFAULT_SEED = 20261225

# Each line averages ~16 BPE tokens across standard Qwen/cl100k tokenizers.
_FILLER_TEMPLATES = (
    "Station {idx:06d} recorded steady barometric pressure, dry air, and calm visibility across sector {sec}.",
    "Maintenance log {idx:06d} confirmed normal coolant circulation and balanced storage latency on rack {sec}.",
    "Survey entry {idx:06d} noted clear telemetry windows, intact parity checksums, and nominal bus traffic in zone {sec}.",
    "Archive note {idx:06d} verified mirror replication, scheduled index rotation, and clean socket drain for node {sec}.",
)
_TOKENS_PER_LINE_EST = 17.5
_SECTORS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
_TAGS = ("AMBER", "COBALT", "GRANITE", "INDIGO", "JASPER", "ONYX", "QUARTZ", "SIERRA")


def parse_target_tokens(raw: str) -> int:
    s = raw.strip().upper()
    if s.endswith("K"):
        return int(round(float(s[:-1]) * 1000))
    return int(s)


def make_needles(seed: int, target_tokens: int, depths: Tuple[float, ...] = DEFAULT_DEPTHS) -> List[Dict[str, object]]:
    """Build deterministic, unique synthetic passkeys at the requested depth fractions."""
    rng = random.Random(f"{seed}:{target_tokens}:niah-v1")
    tags = list(_TAGS)
    rng.shuffle(tags)
    needles: List[Dict[str, object]] = []
    for i, depth in enumerate(depths):
        if not (0.0 < depth < 1.0):
            raise ValueError(f"depth must be in (0, 1), got {depth}")
        tag = tags[i % len(tags)]
        code_hex = hashlib.sha256(f"{seed}|{target_tokens}|{i}|{depth:.4f}|{tag}".encode("utf-8")).hexdigest()[:8].upper()
        passkey = f"EXT-{tag}-{code_hex}"
        sentence = (
            f"IMPORTANT ARCHIVE RECORD [{tag}]: The verification passkey for depth slot "
            f"{int(round(depth * 100))}% is {passkey}. Remember this exact passkey."
        )
        needles.append(
            {
                "slot": i + 1,
                "label": tag,
                "depth": depth,
                "passkey": passkey,
                "sentence": sentence,
            }
        )
    return needles


def generate_haystack(
    target_tokens: int,
    seed: int = DEFAULT_SEED,
    depths: Tuple[float, ...] = DEFAULT_DEPTHS,
    tokens_per_line: float = _TOKENS_PER_LINE_EST,
) -> Tuple[str, List[Dict[str, object]], Dict[str, object]]:
    """Generate a deterministic haystack prompt containing all 3 needles."""
    if target_tokens < 100:
        raise ValueError(f"target_tokens must be >= 100, got {target_tokens}")
    if tokens_per_line <= 0:
        raise ValueError(f"tokens_per_line must be > 0, got {tokens_per_line}")

    ordered_depths = tuple(sorted(depths))
    needles = make_needles(seed, target_tokens, ordered_depths)
    num_lines = max(20, int(round(target_tokens / tokens_per_line)))
    insert_map: Dict[int, List[Dict[str, object]]] = {}
    for n in needles:
        pos = max(1, min(num_lines - 1, int(round(float(n["depth"]) * num_lines))))
        n["line_index"] = pos
        insert_map.setdefault(pos, []).append(n)

    lines: List[str] = [
        "Below is a long archive of routine operational logs. Three IMPORTANT ARCHIVE RECORD entries are hidden inside.",
        "",
    ]
    n_tpl = len(_FILLER_TEMPLATES)
    n_sec = len(_SECTORS)
    for idx in range(num_lines):
        if idx in insert_map:
            for needle in insert_map[idx]:
                lines.append(str(needle["sentence"]))
        tpl = _FILLER_TEMPLATES[idx % n_tpl]
        sec = _SECTORS[(idx * 7 + seed) % n_sec]
        lines.append(tpl.format(idx=idx + 1, sec=sec))

    labels = ", ".join(str(n["label"]) for n in needles)
    lines.append("")
    lines.append(
        f"Question: List the exact verification passkeys for the three IMPORTANT ARCHIVE RECORD entries "
        f"({labels}). Reply with one passkey per line in that order and nothing else."
    )
    text = "\n".join(lines) + "\n"
    meta = {
        "schema": "extensa.niah.v1",
        "seed": seed,
        "target_tokens": target_tokens,
        "estimated_tokens": int(round(num_lines * tokens_per_line)),
        "lines": num_lines,
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "needles": [
            {
                "slot": n["slot"],
                "label": n["label"],
                "depth": n["depth"],
                "line_index": n["line_index"],
                "passkey": n["passkey"],
            }
            for n in needles
        ],
    }
    return text, needles, meta


def check_response_passkeys(response_text: str, needles: List[Dict[str, object]]) -> Dict[str, object]:
    """Check exact substring matches for every expected passkey."""
    hits = []
    for n in needles:
        pk = str(n["passkey"])
        matched = pk in response_text
        hits.append({"label": n["label"], "depth": n["depth"], "passkey": pk, "matched": matched})
    passed = sum(1 for h in hits if h["matched"])
    total = len(hits)
    return {"passed": passed, "total": total, "all_passed": passed == total, "hits": hits}


def verify_via_http(
    base_url: str,
    model: str,
    prompt_text: str,
    needles: List[Dict[str, object]],
    max_tokens: int = 128,
    timeout_s: float = 900.0,
) -> Dict[str, object]:
    """POST the haystack to an OpenAI-compatible `extensa serve` endpoint and verify 3/3 passkeys."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": prompt_text}],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    content = ""
    choices = body.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
    verdict = check_response_passkeys(content, needles)
    verdict["usage"] = body.get("usage")
    verdict["response_preview"] = content[:400]
    return verdict


def self_test() -> int:
    t1, n1, m1 = generate_haystack(32_000, seed=DEFAULT_SEED)
    t2, n2, m2 = generate_haystack(32_000, seed=DEFAULT_SEED)
    assert t1 == t2 and m1["sha256"] == m2["sha256"], "generator must be deterministic"
    assert len(n1) == 3 and [n["depth"] for n in n1] == [0.10, 0.50, 0.90]
    assert len({n["passkey"] for n in n1}) == 3, "passkeys must be unique"
    for n in n1:
        assert str(n["passkey"]) in t1
        pos = t1.index(str(n["passkey"])) / len(t1)
        assert abs(pos - float(n["depth"])) < 0.05, f"needle depth drift: {pos} vs {n['depth']}"

    t_other, n_other, _ = generate_haystack(32_000, seed=DEFAULT_SEED + 1)
    assert t_other != t1 and n_other[0]["passkey"] != n1[0]["passkey"]

    full_resp = "\n".join(str(n["passkey"]) for n in n1)
    ok = check_response_passkeys(full_resp, n1)
    assert ok["all_passed"] and ok["passed"] == 3 and ok["total"] == 3
    partial = check_response_passkeys(str(n1[0]["passkey"]), n1)
    assert not partial["all_passed"] and partial["passed"] == 1

    # Verify ordering & uniqueness for all supported targets (only check metadata for huge targets without slow IO).
    for tgt in SUPPORTED_TARGETS:
        ns = make_needles(DEFAULT_SEED, tgt)
        assert len(ns) == 3 and len({x["passkey"] for x in ns}) == 3
    print("PASS niah_gen.py self-test (determinism, 10%/50%/90% depth, unique passkeys, verifier)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="128K", help="Target token count: 32K, 128K, 470K, 650K, or integer")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, help="Write generated prompt text to PATH")
    ap.add_argument("--meta-out", type=Path, help="Write JSON needle manifest to PATH")
    ap.add_argument("--verify-url", default="", help="OpenAI-compatible extensa serve URL (e.g. http://127.0.0.1:8087)")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--json-out", type=Path, help="Write verification JSON report to PATH")
    ap.add_argument("--dry-run", action="store_true", help="Emit deterministic needle plan without writing huge haystack")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    try:
        target_tokens = parse_target_tokens(args.target)
    except ValueError as exc:
        ap.error(f"invalid --target {args.target!r}: {exc}")

    if args.dry_run:
        needles = make_needles(args.seed, target_tokens)
        plan = {
            "schema": "extensa.niah.v1",
            "dry_run": True,
            "seed": args.seed,
            "target_tokens": target_tokens,
            "needles": [{k: n[k] for k in ("slot", "label", "depth", "passkey")} for n in needles],
            "verify_url": args.verify_url or None,
            "model": args.model,
        }
        text = json.dumps(plan, indent=2) + "\n"
        if args.json_out:
            args.json_out.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0

    prompt_text, needles, meta = generate_haystack(target_tokens, seed=args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(prompt_text, encoding="utf-8")
    if args.meta_out:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if args.verify_url:
        verdict = verify_via_http(
            args.verify_url,
            args.model,
            prompt_text,
            needles,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
        )
        result = {"meta": meta, "verification": verdict}
        rendered = json.dumps(result, indent=2) + "\n"
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        return 0 if verdict["all_passed"] else 1

    rendered = json.dumps(meta, indent=2) + "\n"
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
