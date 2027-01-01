"""Weak-RSI overnight loop: MAP-Elites Pareto archive, bottleneck ranking, dead-end memory.

Each candidate is a hypothesis (optionally a patch) that is built in its own worktree,
judged by `extensa-gate judge`, and either archived or logged to DEAD_ENDS.md.
"""

from __future__ import annotations

import datetime
import json
import math
import re
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional

OBJECTIVES = (("speed_gain_pct", 1), ("kld", -1), ("vram_mib", -1), ("delta_loc", -1))
IDEAS_URL = "https://raw.githubusercontent.com/lxe/inference-optimization/main/README.md"


def cell_key(entry: Dict) -> str:
    kld_bin = int(math.floor(math.log10(max(entry["kld"], 1e-9))))
    loc_bin = next(i for i, cap in enumerate((0, 25, 150, 500, 1500, 10**9)) if entry["delta_loc"] <= cap)
    return f"kld1e{kld_bin}|vram{int(entry['vram_mib'] // 256)}|loc{loc_bin}"


def dominates(a: Dict, b: Dict) -> bool:
    better = [sign * (a[k] - b[k]) for k, sign in OBJECTIVES]
    return all(x >= 0 for x in better) and any(x > 0 for x in better)


def load_archive(path: Path) -> Dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"cells": {}, "front": []}


def update_archive(archive: Dict, entry: Dict) -> Dict[str, bool]:
    key = cell_key(entry)
    incumbent = archive["cells"].get(key)
    elite = incumbent is None or entry["speed_gain_pct"] > incumbent["speed_gain_pct"]
    if elite:
        archive["cells"][key] = entry
    front = archive["front"]
    on_front = not any(dominates(f, entry) for f in front)
    if on_front:
        archive["front"] = [f for f in front if not dominates(entry, f)] + [entry]
    return {"elite": elite, "pareto": on_front}


def rank_bottlenecks(stages: Dict[str, Dict[str, float]]) -> List[Dict]:
    """stages: {name: {"ms": t, "sol_bw_pct": s}} -> sorted by ms_share * (1 - sol)."""
    total = sum(s["ms"] for s in stages.values()) or 1.0
    ranked = [{"stage": name, "ms_share": s["ms"] / total, "sol_bw_pct": s.get("sol_bw_pct", 0.0),
               "score": round(s["ms"] / total * (1.0 - min(s.get("sol_bw_pct", 0.0), 100.0) / 100.0), 4)}
              for name, s in stages.items()]
    return sorted(ranked, key=lambda r: r["score"], reverse=True)


_DEAD = re.compile(r"^\s*-\s+`?([\w.\-/]+)`?\s*:\s*(.*)$")


def load_dead_ends(path: Path) -> Dict[str, str]:
    if not path.is_file():
        return {}
    return {m[1]: m[2] for m in map(_DEAD.match, path.read_text(encoding="utf-8").splitlines()) if m}


def append_dead_end(path: Path, slug: str, reason: str, today: Optional[str] = None) -> None:
    today = today or datetime.date.today().isoformat()
    header = "" if path.is_file() else "# Dead ends\n\nCandidates that failed `extensa-gate judge`.\n\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{header}- `{slug}`: {reason.strip()} ({today})\n")


def fetch_ideas(url: str = IDEAS_URL, opener: Callable = urllib.request.urlopen, limit: int = 20) -> List[str]:
    """Bullet-list ideas from a public notes page; any failure means offline, not an error."""
    try:
        with opener(url, timeout=10) as resp:
            text = resp.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - offline fallback by design
        return []
    ideas = [m[1].strip() for m in re.finditer(r"^\s*[-*]\s+(.{12,200})$", text, re.MULTILINE)]
    return ideas[:limit]


def plan(candidate: Dict, base: str, worktree_root: Path, build_cmd: str) -> List[List[str]]:
    wt = str(worktree_root / candidate["slug"])
    cmds = [["git", "worktree", "add", "-b", f"evolve/{candidate['slug']}", wt, base]]
    if candidate.get("patch"):
        cmds.append(["git", "-C", wt, "apply", str(Path(candidate["patch"]).resolve())])
    cmds.append(["sh", "-c", f"cd {wt} && {build_cmd}"])
    cmds.append(["flock", "/tmp/extensa-gpu.lock", "python3", "tools/bench_ab.py", "--bin-a",
                 "build/extensa", "--bin-b", f"{wt}/build/extensa", "--json-out", f"{wt}/evolve_ab.json"])
    cmds.append(["python3", "tools/extensa_gate.py", "judge", "--repo", wt, "--base", base,
                 "--ab", f"{wt}/evolve_ab.json", "--json-out", f"{wt}/evolve_judge.json"])
    return cmds


def run(candidates: List[Dict], archive_path: Path, dead_ends_path: Path, base: str,
        worktree_root: Path, dry_run: bool = True, runner: Optional[Callable] = None,
        build_cmd: str = "python3 configure.py && ninja") -> Dict:
    archive = load_archive(archive_path)
    dead = load_dead_ends(dead_ends_path)
    log = []
    for cand in candidates:
        slug = cand["slug"]
        if slug in dead:
            log.append({"slug": slug, "status": "skipped_dead_end", "reason": dead[slug]})
            continue
        cmds = plan(cand, base, worktree_root, build_cmd)
        if dry_run:
            result = cand.get("mock_result")
            if result is None:
                log.append({"slug": slug, "status": "planned", "commands": cmds})
                continue
        else:
            result = runner(cmds)  # type: ignore[misc]
        if result.get("pass"):
            entry = {"slug": slug, **{k: result[k] for k, _ in OBJECTIVES}}
            log.append({"slug": slug, "status": "accepted", **update_archive(archive, entry)})
        else:
            reason = result.get("reason", "failed judge")
            append_dead_end(dead_ends_path, slug, reason)
            dead[slug] = reason
            log.append({"slug": slug, "status": "dead_end", "reason": reason})
    archive_path.write_text(json.dumps(archive, indent=1) + "\n", encoding="utf-8")
    return {"dry_run": dry_run, "candidates": log, "front_size": len(archive["front"]),
            "cells": len(archive["cells"])}


def t3_worktrees_active(repo_name: str, home: Optional[Path] = None) -> bool:
    """AGENTS.md: never run another worktree manager while T3 worktrees are active."""
    root = (home or Path.home()) / ".t3" / "worktrees" / repo_name
    return root.is_dir() and any(root.iterdir())
