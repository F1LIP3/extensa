#!/usr/bin/env python3
"""Build, stratify, and decontaminate the lean ~250-env v05 training manifest.

Follows the Red-Team 5.5-day sprint layout:
  - 100 UltraTerminal (non-eval Harbor container tasks)
  -  60 fast SWE-smith (Docker repos disjoint from SWE-bench Verified/Pro Hard 51)
  -  60 native Bubblewrap/local coding sandboxes
  -  30 plain code/math anchors (LiveCodeBench-train / MATH-verify, no tools)
Total: 250 environments.

Stratification guarantees:
  - Among the 220 agentic tasks: 25% multi-harness (28 claude_code + 27 codex = 55)
    and 75% Pi 1.10.0 (165 pi); 30 anchors use 'plain' (no tool schema).
  - Equal per-effort sampling across (off, low, high, xhigh):
    55 each on the 220 agentic tasks; 63/63/62/62 overall across 250 tasks.
  - Strict decontamination against held-out eval IDs (slug, SHA, prompt 5-gram,
    and Jaccard similarity < 0.25).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from schemas import normalize_text_for_dedup  # noqa: E402

EFFORTS = ("off", "low", "high", "xhigh")

SOURCE_COUNTS = {
    "ultraterminal": 100,
    "swe_smith": 60,
    "bubblewrap_native": 60,
    "code_math_anchor": 30,
}

# Built-in held-out suite slug prefixes / repo blocklist (extended via --eval-ids JSON).
DEFAULT_HELDOUT_SLUGS = (
    "v05-eval",
    "terminal-bench-2.1",
    "swe-bench-verified",
    "swe-bench-pro-hard-51",
)
DEFAULT_HELDOUT_REPOS = (
    "django/django",
    "sympy/sympy",
    "scikit-learn/scikit-learn",
    "matplotlib/matplotlib",
    "pytest-dev/pytest",
    "astropy/astropy",
)

_ULTRATERMINAL_CATEGORIES = (
    "cli-pipeline",
    "log-analysis",
    "systemd-debug",
    "build-fix",
    "git-repair",
    "data-wrangle",
    "net-troubleshoot",
    "archive-ops",
    "script-refactor",
    "env-config",
)
_SWE_LANGUAGES = ("python",)
_NATIVE_CATEGORIES = (
    "write-from-scratch",
    "multi-hunk-edit",
    "ranged-read-fix",
    "tight-turn-debug",
    "algo-refactor",
    "cli-parser-bug",
)
_NATIVE_LANGS = ("python", "cpp", "rust", "typescript", "go", "bash")
_ANCHOR_DOMAINS = ("livecodebench-train", "math-verify-train")


def _prompt_sha256(text: str) -> str:
    norm = " ".join(normalize_text_for_dedup(text))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _ngrams(tokens: list[str], n: int = 5) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_contamination(
    tasks: list[dict[str, Any]],
    heldout_ids: set[str],
    heldout_repos: set[str],
    heldout_shas: set[str],
    heldout_prompts: list[str],
    jaccard_limit: float = 0.25,
) -> list[dict[str, str]]:
    """Return a list of contamination violations (empty means strictly clean)."""
    violations: list[dict[str, str]] = []
    heldout_5grams = set()
    heldout_tok_sets = []
    for p in heldout_prompts:
        toks = normalize_text_for_dedup(p)
        heldout_5grams.update(_ngrams(toks, 5))
        heldout_tok_sets.append(set(toks))

    slug_prefixes = tuple(s.lower() for s in DEFAULT_HELDOUT_SLUGS)
    repos_lower = {r.lower() for r in heldout_repos}
    ids_lower = {i.lower() for i in heldout_ids}

    for task in tasks:
        tid = str(task.get("task_id", ""))
        tid_l = tid.lower()
        repo_l = str(task.get("repo", "")).lower()
        prompt = str(task.get("prompt", ""))
        psha = str(task.get("prompt_sha256") or _prompt_sha256(prompt))

        if tid_l in ids_lower or any(tid_l.startswith(pfx) for pfx in slug_prefixes):
            violations.append({"task_id": tid, "reason": "held-out task_id/slug match"})
            continue
        if repo_l and repo_l in repos_lower:
            violations.append({"task_id": tid, "reason": f"held-out repo overlap: {repo_l}"})
            continue
        if psha in heldout_shas:
            violations.append({"task_id": tid, "reason": "exact normalized prompt SHA-256 match"})
            continue
        if heldout_prompts and prompt:
            toks = normalize_text_for_dedup(prompt)
            if heldout_5grams.intersection(_ngrams(toks, 5)):
                violations.append({"task_id": tid, "reason": "prompt 5-gram overlap with held-out eval"})
                continue
            tset = set(toks)
            if any(_jaccard(tset, hset) >= jaccard_limit for hset in heldout_tok_sets):
                violations.append({"task_id": tid, "reason": f"prompt Jaccard >= {jaccard_limit}"})
                continue
    return violations


def _build_template_tasks(seed: int = 20261225) -> list[dict[str, Any]]:
    """Build the 250-env lean manifest slots referencing public datasets/templates."""
    rng = random.Random(seed)
    agentic: list[dict[str, Any]] = []

    # 100 UltraTerminal slots (non-eval Harbor train split)
    for idx in range(SOURCE_COUNTS["ultraterminal"]):
        cat = _ULTRATERMINAL_CATEGORIES[idx % len(_ULTRATERMINAL_CATEGORIES)]
        prompt = (
            f"UltraTerminal task {idx:03d} ({cat}): inspect the container workspace, "
            f"diagnose the {cat.replace('-', ' ')} fault described in TASK.md, apply a "
            f"minimal fix, verify behavior with local checks, and summarize your change."
        )
        agentic.append({
            "task_id": f"ut-{idx:03d}-{cat}",
            "source": "ultraterminal",
            "dataset_ref": "harness-hub/UltraTerminal",
            "split": "train_non_eval",
            "backend": "docker",
            "language": "bash",
            "category": cat,
            "repo": "",
            "max_turns": 20,
            "verify_timeout_s": 30,
            "prompt": prompt,
            "prompt_sha256": _prompt_sha256(prompt),
            "hydrated": False,
        })

    # 60 fast SWE-smith slots (MIT, fast <30s pytest, disjoint repos)
    disjoint_repos = (
        "pallets/itsdangerous",
        "psf/requests-toolbelt",
        "marshmallow-code/marshmallow",
        "encode/httpx",
        "tiangolo/typer",
        "pydantic/pydantic-settings",
        "Textualize/rich",
        "aio-libs/yarl",
        "python-attrs/cattrs",
        "jmespath/jmespath.py",
    )
    for idx in range(SOURCE_COUNTS["swe_smith"]):
        repo = disjoint_repos[idx % len(disjoint_repos)]
        prompt = (
            f"SWE-smith task {idx:03d} on {repo}: read the issue statement in ISSUE.md, "
            f"locate the buggy module, apply the smallest correct patch, run the targeted "
            f"test suite, and report the root cause and fix."
        )
        agentic.append({
            "task_id": f"swesmith-{idx:03d}",
            "source": "swe_smith",
            "dataset_ref": "SWE-bench/SWE-smith",
            "split": "train_fast_disjoint",
            "backend": "docker",
            "language": _SWE_LANGUAGES[0],
            "category": "repo-bugfix",
            "repo": repo,
            "max_turns": 25,
            "verify_timeout_s": 30,
            "prompt": prompt,
            "prompt_sha256": _prompt_sha256(prompt),
            "hydrated": False,
        })

    # 60 native Bubblewrap/local coding sandboxes
    for idx in range(SOURCE_COUNTS["bubblewrap_native"]):
        cat = _NATIVE_CATEGORIES[idx % len(_NATIVE_CATEGORIES)]
        lang = _NATIVE_LANGS[idx % len(_NATIVE_LANGS)]
        prompt = (
            f"Native sandbox task {idx:03d} ({lang}, {cat}): follow SPEC.md inside the "
            f"isolated workspace, complete the requested implementation or edit within the "
            f"turn budget, run the workspace smoke command, and return a concise summary."
        )
        agentic.append({
            "task_id": f"bwrap-{idx:03d}-{lang}-{cat}",
            "source": "bubblewrap_native",
            "dataset_ref": "local://lora_v05/envs/native",
            "split": "train",
            "backend": "bwrap",
            "language": lang,
            "category": cat,
            "repo": "",
            "max_turns": 12 if cat == "tight-turn-debug" else 16,
            "verify_timeout_s": 15,
            "prompt": prompt,
            "prompt_sha256": _prompt_sha256(prompt),
            "hydrated": False,
        })

    # Assign 25% multi-harness schemas on the 220 agentic tasks (55 non-Pi: 28 claude_code, 27 codex; 165 pi)
    n_agentic = len(agentic)
    assert n_agentic == 220
    harness_pool = (["pi"] * 165) + (["claude_code"] * 28) + (["codex"] * 27)
    rng.shuffle(harness_pool)
    for task, harness in zip(agentic, harness_pool):
        task["harness"] = harness

    # Equal per-effort stratification on agentic tasks (55 per effort = 220)
    effort_pool = list(EFFORTS) * (n_agentic // len(EFFORTS))
    assert len(effort_pool) == n_agentic
    rng.shuffle(effort_pool)
    for task, effort in zip(agentic, effort_pool):
        task["effort"] = effort

    # 30 plain code/math anchors (no Pi tool prompt)
    anchors: list[dict[str, Any]] = []
    for idx in range(SOURCE_COUNTS["code_math_anchor"]):
        dom = _ANCHOR_DOMAINS[idx % len(_ANCHOR_DOMAINS)]
        prompt = (
            f"Anchor problem {idx:03d} ({dom}): solve the standalone specification with "
            f"clean reasoning and provide only the verified code or final numeric answer."
        )
        anchors.append({
            "task_id": f"anchor-{idx:03d}-{dom}",
            "source": "code_math_anchor",
            "dataset_ref": "livecodebench/code_generation_lite" if "code" in dom else "DigitalLearningGmbH/MATH-lighteval",
            "split": "train_pre2025",
            "backend": "subprocess",
            "language": "python" if "code" in dom else "math",
            "category": dom,
            "repo": "",
            "harness": "plain",
            "effort": EFFORTS[idx % len(EFFORTS)],
            "max_turns": 1,
            "verify_timeout_s": 10,
            "prompt": prompt,
            "prompt_sha256": _prompt_sha256(prompt),
            "hydrated": False,
        })

    return agentic + anchors


def summarize_manifest(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: dict[str, int] = {}
    by_harness: dict[str, int] = {}
    by_effort: dict[str, int] = {}
    agentic_non_pi = 0
    agentic_total = 0
    for t in tasks:
        by_source[t["source"]] = by_source.get(t["source"], 0) + 1
        h = t["harness"]
        by_harness[h] = by_harness.get(h, 0) + 1
        by_effort[t["effort"]] = by_effort.get(t["effort"], 0) + 1
        if h != "plain":
            agentic_total += 1
            if h != "pi":
                agentic_non_pi += 1
    return {
        "total_tasks": len(tasks),
        "agentic_tasks": agentic_total,
        "multi_harness_non_pi_count": agentic_non_pi,
        "multi_harness_non_pi_frac": round(agentic_non_pi / agentic_total, 4) if agentic_total else 0.0,
        "by_source": by_source,
        "by_harness": by_harness,
        "by_effort": by_effort,
    }


def build_manifest(
    seed: int = 20261225,
    heldout_ids: set[str] | None = None,
    heldout_repos: set[str] | None = None,
    heldout_shas: set[str] | None = None,
    heldout_prompts: list[str] | None = None,
) -> dict[str, Any]:
    tasks = _build_template_tasks(seed=seed)
    violations = check_contamination(
        tasks=tasks,
        heldout_ids=heldout_ids or set(),
        heldout_repos=(heldout_repos or set()) | set(DEFAULT_HELDOUT_REPOS),
        heldout_shas=heldout_shas or set(),
        heldout_prompts=heldout_prompts or [],
    )
    if violations:
        raise ValueError(f"contamination detected in generated manifest: {violations[:3]}")
    return {
        "schema": "extensa.lora_v05.envs.v1",
        "seed": seed,
        "summary": summarize_manifest(tasks),
        "contamination_check": {
            "passed": True,
            "heldout_repos_checked": sorted((heldout_repos or set()) | set(DEFAULT_HELDOUT_REPOS)),
            "heldout_ids_checked": len(heldout_ids or ()),
            "heldout_prompts_checked": len(heldout_prompts or ()),
            "violations": 0,
        },
        "tasks": tasks,
    }


def load_heldout_file(path: Path | None) -> tuple[set[str], set[str], set[str], list[str]]:
    if path is None:
        return set(), set(), set(), []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return (
        set(raw.get("task_ids", [])),
        set(raw.get("repos", [])),
        set(raw.get("prompt_sha256s", [])),
        list(raw.get("prompts", [])),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "envs" / "manifest.json",
        help="Output manifest JSON path",
    )
    ap.add_argument("--seed", type=int, default=20261225)
    ap.add_argument("--eval-ids", type=Path, default=None, help="Optional JSON of held-out eval IDs/repos/prompts")
    ap.add_argument("--check", type=Path, default=None, help="Validate an existing manifest instead of generating")
    args = ap.parse_args()

    h_ids, h_repos, h_shas, h_prompts = load_heldout_file(args.eval_ids)
    if args.check:
        data = json.loads(args.check.read_text(encoding="utf-8"))
        tasks = data["tasks"]
        violations = check_contamination(
            tasks, h_ids, h_repos | set(DEFAULT_HELDOUT_REPOS), h_shas, h_prompts
        )
        if violations:
            print(json.dumps({"passed": False, "violations": violations}, indent=2))
            return 1
        print(json.dumps({"passed": True, "summary": summarize_manifest(tasks)}, indent=2))
        return 0

    manifest = build_manifest(
        seed=args.seed,
        heldout_ids=h_ids,
        heldout_repos=h_repos,
        heldout_shas=h_shas,
        heldout_prompts=h_prompts,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
