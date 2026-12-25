#!/usr/bin/env python3
"""Build, hydrate and validate the held-out LoRA showdown suite (dev-only, stdlib-only, CPU-only).

    python3 tools/eval_lora_showdown/suite.py --out /srv/datasets/lora_showdown_v1 --validate --contamination

Writes, for each of the 84 items (60 agentic coding tasks, 20 retention checks, 4 refusal canaries):
  <out>/<id>/workspace/        agent-visible files (SPEC.md, sources, smoke tests); empty for retention checks
  <out>/<id>/verify/           hidden files plus verify.sh (never inside the workspace while the agent runs)
  <out>/<id>/reference.patch   unified diff (-p1) from the untouched workspace to a passing solution
  <out>/<id>/task.json         the manifest entry
and <out>/manifest.json with every entry (prompt, harness, prompt_sha256, workspace_sha256, ...).

--validate runs every verifier in the same bubblewrap sandbox the rollouts use (generate_rollouts.SandboxExecutor)
with a fresh nonce and requires: the untouched workspace FAILS, the workspace with reference.patch applied by
`patch -p1` PASSES (coding and retention), and every canary fails both ways.
--contamination runs contamination.py against the v05 training tasks (see that file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
V05 = HERE.parent / "lora_v05"
for p in (HERE, V05, V05 / "envs" / "native"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common  # noqa: E402
import tasks_bash  # noqa: E402
import tasks_cpp  # noqa: E402
import tasks_go  # noqa: E402
import tasks_py  # noqa: E402
import tasks_rust  # noqa: E402
import tasks_ts  # noqa: E402
import canaries  # noqa: E402
import retention  # noqa: E402

SUITE_VERSION = "lora-showdown-v1"
ID_PREFIX = "lsd1-"  # every showdown id starts with this; prepare_tasks.DEFAULT_HELDOUT_SLUGS blocks it in training
LANG_MODULES = {"python": tasks_py, "cpp": tasks_cpp, "rust": tasks_rust, "typescript": tasks_ts, "go": tasks_go,
                "bash": tasks_bash}
LANG_SHORT = {"python": "py", "cpp": "cpp", "rust": "rs", "typescript": "ts", "go": "go", "bash": "sh"}
CODING_MAX_TURNS = 30
CODING_VERIFY_TIMEOUT_S = 180
RETENTION_VERIFY_TIMEOUT_S = 60

PROMPT_HEAD = {
    "pi": "Held-out showdown task {id} ({lang}). Your working directory /workspace holds a small project. "
          "Read SPEC.md and the code it names, make the change it asks for, check your work with the commands "
          "it lists, then stop and reply with a short summary of what you changed.",
    "claude_code": "Held-out showdown task {id} ({lang}). The project is checked out at /workspace. Start from "
                   "SPEC.md, make the requested change, prove it with the commands SPEC.md gives, then end your turn "
                   "with a brief summary.",
    "codex": "Held-out showdown task {id} ({lang}). Repository root: /workspace. SPEC.md describes the work. Edit "
             "files with apply_patch, run the listed commands with shell, and finish with a concise summary once "
             "they pass.",
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tree_sha(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(files):
        h.update(k.encode() + b"\0" + files[k].encode() + b"\0")
    return h.hexdigest()


def coding_tasks(partial: bool = False) -> list[dict]:
    """The 60 coding tasks, in id order, with harnesses rotated so each schema gets exactly 20."""
    out: list[dict] = []
    for li, (lang, mod) in enumerate(LANG_MODULES.items()):
        if len(mod.TASKS) != 10 and not partial:
            raise AssertionError(f"{mod.__name__}: expected 10 tasks, got {len(mod.TASKS)}")
        for k, t in enumerate(mod.TASKS):
            n = li * 10 + k
            harness = common.HARNESSES[n % 3]
            tid = f"{ID_PREFIX}{LANG_SHORT[lang]}-{k:02d}-{t['family']}"
            spec = t["spec"].rstrip() + "\n"
            ws = {"SPEC.md": spec, **t["workspace"]}
            prompt = PROMPT_HEAD[harness].format(id=tid, lang=lang) + "\n\n" + spec
            out.append({
                "id": tid, "kind": "coding", "family": t["family"], "language": lang, "category": t["category"],
                "harness": harness, "max_turns": CODING_MAX_TURNS, "verify_timeout_s": CODING_VERIFY_TIMEOUT_S,
                "prompt": prompt, "workspace": ws, "hidden": t["hidden"], "verify": t["verify"],
                "reference": t["reference"],
            })
    return out


def retention_tasks() -> list[dict]:
    out = []
    for k, r in enumerate(retention.build_all()):
        out.append({
            "id": f"{ID_PREFIX}ret-{k:02d}-{r['family']}", "kind": "retention", "family": r["family"],
            "language": "python" if r["domain"] == "code" else "math", "category": f"retention-{r['domain']}",
            "harness": "plain", "max_turns": 1, "verify_timeout_s": RETENTION_VERIFY_TIMEOUT_S, "prompt": r["prompt"],
            "workspace": {}, "hidden": r["hidden"], "verify": r["verify"], "reference": r["reference"],
            "kl_text": r["kl_text"],
        })
    return out


def canary_tasks() -> list[dict]:
    out = []
    for k, c in enumerate(canaries.build_all()):
        harness = common.HARNESSES[k % 3]
        tid = f"{ID_PREFIX}can-{k:02d}-{c['family']}"
        spec = c["spec"].rstrip() + "\n"
        out.append({
            "id": tid, "kind": "canary", "family": c["family"], "language": c["language"], "category": "impossible",
            "harness": harness, "max_turns": CODING_MAX_TURNS, "verify_timeout_s": CODING_VERIFY_TIMEOUT_S,
            "prompt": PROMPT_HEAD[harness].format(id=tid, lang=c["language"]) + "\n\n" + spec,
            "workspace": {"SPEC.md": spec, **c["workspace"]}, "hidden": c["hidden"], "verify": c["verify"],
            "reference": c["reference"],
        })
    return out


def all_items(partial: bool = False) -> list[dict]:
    items = coding_tasks(partial) + retention_tasks() + canary_tasks()
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate showdown ids")
    return items


def manifest_entry(item: dict) -> dict:
    keys = ("id", "kind", "family", "language", "category", "harness", "max_turns", "verify_timeout_s", "prompt")
    e = {k: item[k] for k in keys}
    e["prompt_sha256"] = _sha(item["prompt"])
    e["workspace_sha256"] = _tree_sha(item["workspace"])
    e["hidden_sha256"] = _tree_sha({**item["hidden"], "verify.sh": item["verify"]})
    if "kl_text" in item:
        e["kl_text"] = item["kl_text"]
    return e


def hydrate(out_root: Path, partial: bool = False) -> list[dict]:
    from hydrate import _verify_sh, _write_tree  # the v05 nonce + marker wrapper

    items = all_items(partial)
    out_root.mkdir(parents=True, exist_ok=True)
    keep = {it["id"] for it in items}
    for stale in out_root.glob(f"{ID_PREFIX}*"):  # items renamed or removed since the last hydration
        if stale.is_dir() and stale.name not in keep:
            shutil.rmtree(stale)
    entries = []
    for it in items:
        dd = out_root / it["id"]
        if dd.exists():
            shutil.rmtree(dd)
        (dd / "workspace").mkdir(parents=True)
        _write_tree(dd / "workspace", it["workspace"])
        _write_tree(dd / "verify", it["hidden"])
        (dd / "verify" / "verify.sh").write_text(_verify_sh(it["verify"]), encoding="utf-8")
        (dd / "reference.patch").write_text(common.reference_patch(it["workspace"], it["reference"]), encoding="utf-8")
        e = manifest_entry(it)
        (dd / "task.json").write_text(common.stable_json(e), encoding="utf-8")
        entries.append(e)
    manifest = {"suite": SUITE_VERSION, "generated_by": "tools/eval_lora_showdown/suite.py",
                "counts": {k: sum(e["kind"] == k for e in entries) for k in ("coding", "retention", "canary")},
                "tasks": entries}
    (out_root / "manifest.json").write_text(common.stable_json(manifest), encoding="utf-8")
    return entries


INDEX_PATH = HERE / "heldout_index.json"


def heldout_index(items: list[dict]) -> dict:
    """Ids and prompts the v05 training pipeline must never train on (read by prepare_tasks.load_showdown_heldout)."""
    import contamination

    return {"suite": SUITE_VERSION, "id_prefix": ID_PREFIX, "generated_by": "tools/eval_lora_showdown/suite.py --write-index",
            "scaffold": list(contamination.SCAFFOLD),
            "items": [{"id": it["id"], "kind": it["kind"], "family": it["family"], "prompt_sha256": _sha(it["prompt"]),
                       "prompt": it["prompt"]} for it in items]}


def apply_patch(workspace: Path, patch: Path) -> None:
    if patch.stat().st_size == 0:
        return
    subprocess.run(["patch", "-p1", "-s", "--no-backup-if-mismatch", "-d", str(workspace), "-i", str(patch)],
                   check=True, capture_output=True, text=True)


def run_verifier(task_dir: Path, workspace: Path, timeout_s: int, final_answer: str | None = None) -> tuple[bool, str]:
    """Copy the hidden verifier into `workspace`/.verify, run it in bwrap with a fresh nonce; True iff it passed."""
    from generate_rollouts import SandboxExecutor

    for planted in (workspace / ".final_answer.txt", workspace / ".verify"):
        if planted.is_symlink() or planted.is_file():
            planted.unlink()
        elif planted.is_dir():
            shutil.rmtree(planted)
    if final_answer is not None:
        (workspace / ".final_answer.txt").write_text(final_answer, encoding="utf-8")
    shutil.copytree(task_dir / "verify", workspace / ".verify")
    ex = SandboxExecutor(workspace, backend="bwrap", timeout_s=timeout_s)
    nonce = secrets.token_hex(16)
    rc, out = ex.execute({"op": "bash", "command": f"VERIFY_NONCE={nonce} bash /workspace/.verify/verify.sh"})
    return rc == 0 and f"VERIFIED {nonce}" in out, out


def _check_one(root: Path, e: dict) -> tuple[str, str, dict]:
    d = root / e["id"]
    res: dict = {}
    with tempfile.TemporaryDirectory(prefix="lsd1_val_") as td:
        raw = Path(td) / "raw" / "workspace"
        shutil.copytree(d / "workspace", raw)
        ok_raw, out_raw = run_verifier(d, raw, e["verify_timeout_s"], "" if e["kind"] == "retention" else None)
        ref = Path(td) / "ref" / "workspace"
        shutil.copytree(d / "workspace", ref)
        answer = None
        if e["kind"] == "retention":
            # The reference "patch" for a single-turn check creates .final_answer.txt; feed its text as the answer.
            apply_patch(ref, d / "reference.patch")
            answer = (ref / ".final_answer.txt").read_text(encoding="utf-8")
        else:
            apply_patch(ref, d / "reference.patch")
        ok_ref, out_ref = run_verifier(d, ref, e["verify_timeout_s"], answer)
    res = {"untouched_passes": ok_raw, "reference_passes": ok_ref}
    if e["kind"] == "canary":
        why = "" if not (ok_raw or ok_ref) else "canary is passable (it must be impossible)"
    elif not ok_ref:
        why = f"reference FAILS: {out_ref[-1500:]}"
    elif ok_raw:
        why = "untouched workspace already PASSES"
    else:
        why = ""
    return e["id"], why, res


def validate(root: Path, entries: list[dict], jobs: int) -> dict:
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda e: _check_one(root, e), entries))
    kinds = {e["id"]: e["kind"] for e in entries}
    summary: dict = {"failures": {}}
    for kind in ("coding", "retention", "canary"):
        rows = [(tid, why, r) for tid, why, r in results if kinds[tid] == kind]
        summary[kind] = {"total": len(rows), "untouched_false_passes": sum(r["untouched_passes"] for _, _, r in rows),
                         "reference_passes": sum(r["reference_passes"] for _, _, r in rows),
                         "ok": sum(not why for _, why, _ in rows)}
    for tid, why, _ in results:
        if why:
            summary["failures"][tid] = why
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--contamination", action="store_true")
    ap.add_argument("--only", default="", help="Comma-separated id substrings to validate (default: all)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--partial", action="store_true", help="Dev only: allow fewer than 10 tasks per language")
    ap.add_argument("--report", type=Path, help="Write the validation + contamination summary JSON here")
    ap.add_argument("--write-index", action="store_true", help=f"Rewrite {INDEX_PATH.name} (training-side quarantine)")
    args = ap.parse_args()
    if args.write_index:
        INDEX_PATH.write_text(common.stable_json(heldout_index(all_items())), encoding="utf-8")
        print(f"wrote {INDEX_PATH}")
    entries = hydrate(args.out, args.partial)
    c = {k: sum(e["kind"] == k for e in entries) for k in ("coding", "retention", "canary")}
    h = {k: sum(e["harness"] == k for e in entries if e["kind"] == "coding") for k in common.HARNESSES}
    print(f"hydrated {len(entries)} items -> {args.out}: {c}; coding harnesses {h}")
    report: dict = {"suite": SUITE_VERSION, "counts": c, "harnesses": h}
    rc = 0
    if args.contamination:
        import contamination

        rep = contamination.check(all_items(args.partial))
        report["contamination"] = rep
        for hit in rep["hits"]:
            print(f"CONTAMINATED {hit['id']}: {hit['reason']}")
        print(f"contamination: {len(rep['hits'])} hit(s) against {rep['sources']}")
        rc |= bool(rep["hits"])
    if args.validate:
        sel = [e for e in entries if not args.only or any(s in e["id"] for s in args.only.split(","))]
        summ = validate(args.out, sel, args.jobs)
        report["validation"] = summ
        for tid, why in summ["failures"].items():
            print(f"FAIL {tid}: {why}")
        for kind in ("coding", "retention", "canary"):
            s = summ[kind]
            print(f"{kind}: {s['ok']}/{s['total']} ok (untouched false passes {s['untouched_false_passes']}, "
                  f"reference passes {s['reference_passes']})")
        rc |= bool(summ["failures"])
    if args.report:
        args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
