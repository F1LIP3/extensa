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
IDEAS_URL = "https://inference-optimization.lxe.co/api/techniques"


def cell_key(entry: Dict) -> str:
    kld, vram = entry.get("kld"), entry.get("vram_mib")
    kld_bin = "NA" if kld is None else int(math.floor(math.log10(max(kld, 1e-9))))
    vram_bin = "NA" if vram is None else int(vram // 256)
    loc_bin = next(i for i, cap in enumerate((0, 25, 150, 500, 1500, 10**9)) if entry["delta_loc"] <= cap)
    return f"kld1e{kld_bin}|vram{vram_bin}|loc{loc_bin}"


def _score(entry: Dict, key: str, sign: int) -> float:
    """Signed objective (higher is better); an unmeasured (None) objective is the worst value,
    so an unverified entry can never dominate a measured one on that axis."""
    value = entry.get(key)
    return -math.inf if value is None else sign * float(value)


def dominates(a: Dict, b: Dict) -> bool:
    sa = [_score(a, k, s) for k, s in OBJECTIVES]
    sb = [_score(b, k, s) for k, s in OBJECTIVES]
    return all(x >= y for x, y in zip(sa, sb)) and any(x > y for x, y in zip(sa, sb))


def load_archive(path: Path) -> Dict:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"cells": {}, "front": []}


def update_archive(archive: Dict, entry: Dict) -> Dict[str, bool]:
    key = cell_key(entry)
    incumbent = archive["cells"].get(key)
    elite = incumbent is None or _score(entry, "speed_gain_pct", 1) > _score(incumbent, "speed_gain_pct", 1)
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


def fetch_ideas(url: str = IDEAS_URL, opener: Callable = urllib.request.urlopen, limit: int = 20) -> List[Dict]:
    """Techniques from the inference-optimization catalogue API ({"items": [{id, name,
    category, summary}, ...]}) as un-implemented candidates. Offline or malformed -> []."""
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "extensa-gate"})
        with opener(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        items = data.get("items", []) if isinstance(data, dict) else data
        ideas = [{"slug": re.sub(r"[^\w.\-]+", "-", str(it["id"])).strip("-"), "hypothesis": str(it["name"]),
                  "category": it.get("category"), "summary": str(it.get("summary", ""))[:300]}
                 for it in items if isinstance(it, dict) and it.get("id") and it.get("name")]
    except Exception:  # noqa: BLE001 - offline fallback by design
        return []
    return ideas[:limit]


def plan(candidate: Dict, base: str, worktree_root: Path, build_cmd: str,
         bench_args: Optional[List[str]] = None) -> List[List[str]]:
    """Commands for one candidate. bench_args must name the prompt (e.g. ["--prompt-file", F]):
    bench_ab.py would otherwise pass an empty --prompt-file that `extensa generate` rejects."""
    if candidate.get("prompt_file"):
        bench_args = ["--prompt-file", str(candidate["prompt_file"])]
    if not bench_args or not any(a in bench_args for a in ("--prompt-file", "--prompt", "--prompt-ids-file")):
        raise ValueError("no benchmark prompt: pass --bench-prompt-file or a candidate prompt_file")
    wt = str(worktree_root / candidate["slug"])
    cmds = [["git", "worktree", "add", "-b", f"evolve/{candidate['slug']}", wt, base]]
    if candidate.get("patch"):
        cmds.append(["git", "-C", wt, "apply", str(Path(candidate["patch"]).resolve())])
    cmds.append(["sh", "-c", f"cd {wt} && {build_cmd}"])
    cmds.append(["flock", "/tmp/extensa-gpu.lock", "python3", "tools/bench_ab.py", "--bin-a",
                 "build/extensa", "--bin-b", f"{wt}/build/extensa", *bench_args,
                 "--json-out", f"{wt}/evolve_ab.json"])
    cmds.append(["python3", "tools/extensa_gate.py", "judge", "--repo", wt, "--base", base,
                 "--ab", f"{wt}/evolve_ab.json", "--json-out", f"{wt}/evolve_judge.json"])
    return cmds


def run(candidates: List[Dict], archive_path: Path, dead_ends_path: Path, base: str,
        worktree_root: Path, dry_run: bool = True, runner: Optional[Callable] = None,
        build_cmd: str = "python3 configure.py && ninja", bench_args: Optional[List[str]] = None) -> Dict:
    archive = load_archive(archive_path)
    dead = load_dead_ends(dead_ends_path)
    log = []
    for cand in candidates:
        slug = cand["slug"]
        if slug in dead:
            log.append({"slug": slug, "status": "skipped_dead_end", "reason": dead[slug]})
            continue
        try:
            cmds = plan(cand, base, worktree_root, build_cmd, bench_args)
        except ValueError as err:
            log.append({"slug": slug, "status": "invalid", "reason": str(err)})
            continue
        if dry_run:
            result = cand.get("mock_result")
            if result is None:
                log.append({"slug": slug, "status": "planned", "commands": cmds})
                continue
        else:
            result = runner(cmds)  # type: ignore[misc]
        if result.get("pass"):
            entry = {"slug": slug, **{k: result.get(k) for k, _ in OBJECTIVES}}
            missing = [k for k, _ in OBJECTIVES if entry[k] is None]
            if missing:
                entry["unverified"] = missing
            log.append({"slug": slug, "status": "accepted", **update_archive(archive, entry),
                        **({"unverified": missing} if missing else {})})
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
