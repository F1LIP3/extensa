"""Contamination check: the showdown suite against every training corpus on this machine (CPU-only).

Two independent tests, both must report zero hits:

1. Prompt level, with the v05 checker (`prepare_tasks.check_contamination`: held-out slug prefix, exact
   normalized SHA-256, any shared 5-gram, token Jaccard >= 0.25), run in BOTH directions:
   showdown prompts against training prompts, and training prompts against showdown prompts. Training prompts are
   the full v05 manifest (250 tasks; the 90 native/anchor tasks hydrated with their SPEC.md), the 6 v05 canaries,
   and the 20 quarantined v05 held-out showdown prompts.
2. Text and code level: every showdown token 13-gram (prompt, workspace, reference solution, hidden tests) is
   looked up in every training document: the hydrated v05 tasks (generated in memory and the copy on disk in
   $EXTENSA_V05_NATIVE_DIR), the v05 rollout trajectories ($EXTENSA_V05_ROLLOUTS_DIR, every message and tool call), and OpenFrontier-10K
   ($EXTENSA_OPENFRONTIER_DIR; prompt, reasoning, solution, completion, chosen, rejected; needs pyarrow, run via `uv run --with pyarrow`).

Shared scaffolding is excluded by construction: the anchor-builder sentences that wrap every single-turn problem
("Return only one fenced ```python code block ..."), the grader helper files that are identical in every task
(driver.py, assert.ts, check.h, lib.sh, the anchor check.py), and all-numeric n-grams (test vectors such as
"0 0 0 ..."). Everything else counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Iterable, Iterator

HERE = Path(__file__).resolve().parent
V05 = HERE.parent / "lora_v05"
for p in (HERE, V05, V05 / "envs" / "native"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common  # noqa: E402
import prepare_tasks  # noqa: E402
from schemas import normalize_text_for_dedup  # noqa: E402

N_TEXT = 13
DEFAULT_SOURCES = {
    "manifest": V05 / "envs" / "manifest.json",
    "native_dir": Path(os.environ.get("EXTENSA_V05_NATIVE_DIR", "")),
    "rollouts": Path(os.environ.get("EXTENSA_V05_ROLLOUTS_DIR", "")),
    "openfrontier": Path(os.environ.get("EXTENSA_OPENFRONTIER_DIR", "")),
    # The 20 earlier v05 held-out showdown prompts are private and live outside the repo: point this at them.
    "old_showdown": Path(os.environ.get("LSD1_OLD_SHOWDOWN_JSON", "")),
}
# Wrapper sentences emitted by anchor_tasks.build_code/build_math around every single-turn problem.
SCAFFOLD = (
    "Solve this programming problem in Python 3.",
    "Return only one fenced ```python code block that reads stdin and writes stdout.",
    "Give the final answer as \\boxed{N}.",
    "Examples:",
)
# Grader helpers that are identical across tasks (not task content).
SHARED_FILES = {"driver.py", "assert.ts", "check.h", "lib.sh", "check.py", "env.d.ts", "src/env.d.ts"}


def strip_scaffold(text: str) -> str:
    for s in SCAFFOLD:
        text = text.replace(s, " ")
    return text


def _grams(tokens: list[str], n: int) -> Iterator[tuple[str, ...]]:
    for i in range(len(tokens) - n + 1):
        g = tuple(tokens[i:i + n])
        if not all(t.isdigit() for t in g):
            yield g


def _item_texts(item: dict) -> Iterator[tuple[str, str]]:
    yield "prompt", strip_scaffold(item["prompt"])
    for kind in ("workspace", "reference", "hidden"):
        for path, text in sorted(item.get(kind, {}).items()):
            if path in SHARED_FILES or Path(path).name in SHARED_FILES:
                continue
            if kind == "hidden":
                text = text.replace(common.PY_PRELUDE, " ")  # shared Python check helpers
            if path.endswith("cases.json"):  # test vectors: compare the decoded strings, not JSON escapes
                text = "\n".join(x for case in json.loads(text) for x in case)
            yield f"{kind}/{path}", text


# ---------------------------------------------------------------------------------------------- training corpora
def _v05_built() -> list[tuple[dict, dict]]:
    import hydrate

    manifest = json.loads(DEFAULT_SOURCES["manifest"].read_text(encoding="utf-8"))
    return hydrate.build_all(manifest)


def _v05_canaries() -> list[tuple[str, dict]]:
    import canary_tasks

    return [(f"v05-canary-{slug}", built) for slug, _, built in canary_tasks.build_all()]


def training_prompts(sources: dict) -> list[dict]:
    """[{task_id, prompt}] for every training prompt (template slots, hydrated natives/anchors, canaries)."""
    out: list[dict] = []
    manifest = json.loads(Path(sources["manifest"]).read_text(encoding="utf-8"))
    hydrated = {e["task_id"]: e["prompt"] for e, _ in _v05_built()}
    for t in manifest["tasks"]:
        out.append({"task_id": t["task_id"], "prompt": strip_scaffold(hydrated.get(t["task_id"], t["prompt"]))})
    for tid, built in _v05_canaries():
        prompt = built.get("prompt") or built["workspace"].get("SPEC.md", "")
        out.append({"task_id": tid, "prompt": strip_scaffold(prompt)})
    old = Path(sources["old_showdown"])
    if str(old) not in ("", ".") and old.is_file():
        for h in json.loads(old.read_text(encoding="utf-8")):
            out.append({"task_id": f"v05-heldout-{h['id']}", "prompt": strip_scaffold(str(h["prompt"]))})
    else:
        print("contamination: WARNING: LSD1_OLD_SHOWDOWN_JSON unset or missing; the 20 earlier v05 held-out prompts "
              "were not checked", file=sys.stderr)
    return out


def _texts_of_tree(root: Path) -> Iterator[tuple[str, str]]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.stat().st_size < 4_000_000:
            try:
                yield str(p), p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def _rollout_texts(root: Path) -> Iterator[tuple[str, str]]:
    for f in sorted(root.rglob("trajectories*.jsonl")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            rec = json.loads(line)
            parts = []
            for m in rec.get("messages", []):
                for key in ("content", "reasoning_content"):
                    v = m.get(key)
                    if isinstance(v, str):
                        parts.append(v)
                    elif isinstance(v, list):
                        parts.extend(str(x.get("text", "")) for x in v if isinstance(x, dict))
                for tc in m.get("tool_calls") or []:
                    parts.append(str(tc.get("function", {}).get("arguments", "")))
            yield f"{f}:{n + 1}:{rec.get('task_id', '')}", "\n".join(parts)


def _openfrontier_texts(root: Path) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq  # noqa: PLC0415 (optional dependency)

    fields = ("prompt", "reasoning", "solution", "completion", "chosen", "rejected", "messages")
    for f in sorted(root.rglob("*.parquet")):
        table = pq.read_table(f)
        cols = [c for c in fields if c in table.column_names]
        data = {c: table.column(c).to_pylist() for c in cols}
        ids = table.column("id").to_pylist() if "id" in table.column_names else list(range(table.num_rows))
        for i in range(table.num_rows):
            parts = []
            for c in cols:
                v = data[c][i]
                parts.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            yield f"{f.parent.name}:{ids[i]}", "\n".join(parts)


def training_documents(sources: dict, include_openfrontier: bool) -> Iterator[tuple[str, str, str]]:
    """(corpus, doc_id, text) for every training document."""
    for entry, built in _v05_built():
        texts = [entry["prompt"]]
        for kind in ("workspace", "reference", "hidden"):
            texts += [t for p, t in sorted(built.get(kind, {}).items()) if Path(p).name not in SHARED_FILES]
        yield "v05-hydrated", entry["task_id"], strip_scaffold("\n".join(texts))
    for tid, built in _v05_canaries():
        yield "v05-canaries", tid, "\n".join(str(v) for k in ("workspace", "reference") for v in built.get(k, {}).values())
    nd = Path(sources["native_dir"])
    if str(nd) not in ("", ".") and nd.is_dir():
        for doc, text in _texts_of_tree(nd):
            if Path(doc).name in SHARED_FILES:
                continue
            yield "lora_v05_native", doc, strip_scaffold(text)
    rd = Path(sources["rollouts"])
    if str(rd) not in ("", ".") and rd.is_dir():
        for doc, text in _rollout_texts(rd):
            yield "lora_v05_rollouts", doc, strip_scaffold(text)
    of = Path(sources["openfrontier"])
    if include_openfrontier and str(of) not in ("", ".") and of.is_dir():
        for doc, text in _openfrontier_texts(of):
            yield "openfrontier-10k", doc, text


# ---------------------------------------------------------------------------------------------- checks
def prompt_check(items: list[dict], train: list[dict]) -> list[dict]:
    show = [{"task_id": it["id"], "prompt": strip_scaffold(it["prompt"])} for it in items]

    def shas(rows: Iterable[dict]) -> set[str]:
        return {hashlib.sha256(" ".join(normalize_text_for_dedup(r["prompt"])).encode()).hexdigest() for r in rows}

    hits = [{"id": i, "reason": "showdown id equals a training id"}
            for i in sorted({s["task_id"] for s in show} & {t["task_id"] for t in train})]
    # Forward direction: the showdown items play "tasks", so hide their ids from the slug rule (DEFAULT_HELDOUT_SLUGS
    # lists our own "lsd1-" prefix to block it in training); id equality is checked just above.
    fwd = prepare_tasks.check_contamination([dict(s, task_id="eval:" + s["task_id"]) for s in show], set(), set(),
                                            shas(train), [t["prompt"] for t in train])
    hits += [{"id": v["task_id"].removeprefix("eval:"), "reason": f"showdown->training: {v['reason']}"} for v in fwd]
    rev = prepare_tasks.check_contamination(train, {s["task_id"] for s in show}, set(), shas(show),
                                            [s["prompt"] for s in show])
    hits += [{"id": v["task_id"], "reason": f"training->showdown: {v['reason']}"} for v in rev]
    return hits


def text_check(items: list[dict], docs: Iterable[tuple[str, str, str]]) -> tuple[list[dict], dict]:
    index: dict[tuple[str, ...], tuple[str, str]] = {}
    for it in items:
        for where, text in _item_texts(it):
            for g in _grams(normalize_text_for_dedup(text), N_TEXT):
                index.setdefault(g, (it["id"], where))
    first = {g[0] for g in index}
    hits: list[dict] = []
    counts: dict[str, int] = {}
    for corpus, doc, text in docs:
        counts[corpus] = counts.get(corpus, 0) + 1
        toks = normalize_text_for_dedup(text)
        for i in range(len(toks) - N_TEXT + 1):
            if toks[i] not in first:
                continue
            g = tuple(toks[i:i + N_TEXT])
            if g in index:
                sid, where = index[g]
                hits.append({"id": sid, "reason": f"{N_TEXT}-gram shared with {corpus} {doc} ({where}): {' '.join(g)}"})
                break
    return hits, {"showdown_13grams": len(index), "documents": counts}


def check(items: list[dict], sources: dict | None = None, include_openfrontier: bool | None = None) -> dict:
    """Return {"hits": [...], "sources": {...}}; an empty hit list means the suite is clean."""
    src = {**DEFAULT_SOURCES, **(sources or {})}
    if include_openfrontier is None:
        try:
            import pyarrow  # noqa: F401
            include_openfrontier = True
        except ImportError:
            include_openfrontier = False
    train = training_prompts(src)
    hits = prompt_check(items, train)
    thits, stats = text_check(items, training_documents(src, include_openfrontier))
    hits += thits
    stats["training_prompts"] = len(train)
    stats["openfrontier_checked"] = include_openfrontier
    return {"hits": hits, "sources": stats}


if __name__ == "__main__":
    import suite

    rep = check(suite.all_items())
    for h in rep["hits"]:
        print(f"CONTAMINATED {h['id']}: {h['reason']}")
    print(json.dumps(rep["sources"], indent=1))
    print(f"{len(rep['hits'])} hit(s)")
    raise SystemExit(1 if rep["hits"] else 0)
