#!/usr/bin/env python3
"""Unit tests for the held-out LoRA showdown (CPU-only, stdlib-only): python3 tools/eval_lora_showdown/test_showdown.py

The slow full check (every verifier in bwrap: 0/60 untouched passes, 60/60 reference passes) is
`suite.py --out DIR --validate --contamination`; these tests cover structure, quarantine and the runner.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import shutil
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import suite  # noqa: E402  (also puts tools/lora_v05 on sys.path)
import run_showdown  # noqa: E402
import prepare_tasks  # noqa: E402

ITEMS = suite.all_items()


class SuiteShape(unittest.TestCase):
    def test_counts_harnesses_languages(self) -> None:
        kinds = collections.Counter(i["kind"] for i in ITEMS)
        self.assertEqual(kinds, {"coding": 60, "retention": 20, "canary": 4})
        coding = [i for i in ITEMS if i["kind"] == "coding"]
        self.assertEqual(collections.Counter(i["harness"] for i in coding), {"pi": 20, "claude_code": 20, "codex": 20})
        self.assertEqual(set(collections.Counter(i["language"] for i in coding).values()), {10})
        self.assertEqual(len({i["language"] for i in coding}), 6)
        ret = collections.Counter(i["category"] for i in ITEMS if i["kind"] == "retention")
        self.assertEqual(ret, {"retention-code": 10, "retention-math": 10})

    def test_ids_are_quarantined_in_training(self) -> None:
        self.assertTrue(all(i["id"].startswith(suite.ID_PREFIX) for i in ITEMS))
        self.assertIn(suite.ID_PREFIX, prepare_tasks.DEFAULT_HELDOUT_SLUGS)
        self.assertEqual(len({i["family"] for i in ITEMS}), len(ITEMS), "families must be unique")

    def test_heldout_index_is_current(self) -> None:
        idx = json.loads(suite.INDEX_PATH.read_text(encoding="utf-8"))
        want = {i["id"]: hashlib.sha256(i["prompt"].encode()).hexdigest() for i in ITEMS}
        got = {i["id"]: i["prompt_sha256"] for i in idx["items"]}
        self.assertEqual(got, want, "heldout_index.json is stale: run suite.py --out DIR --write-index")

    def test_hidden_files_never_in_workspace(self) -> None:
        for i in ITEMS:
            self.assertFalse(set(i["hidden"]) & set(i["workspace"]), i["id"])
            for path in i["workspace"]:
                self.assertFalse(path.startswith((".verify", "/", "..")), (i["id"], path))

    def test_training_prompts_do_not_overlap(self) -> None:
        ids, prompts, scaffold = prepare_tasks.load_showdown_heldout()
        manifest = json.loads((prepare_tasks.HERE / "envs" / "manifest.json").read_text(encoding="utf-8"))
        tasks = [dict(t, prompt=prepare_tasks.strip_scaffold(t["prompt"], scaffold)) for t in manifest["tasks"]]
        self.assertEqual(prepare_tasks.check_contamination(tasks, ids, set(), set(), prompts), [])
        leak = [{"task_id": "x", "prompt": prompts[3]}]
        self.assertTrue(prepare_tasks.check_contamination(leak, ids, set(), set(), prompts))


class Stats(unittest.TestCase):
    def test_mcnemar_exact(self) -> None:
        self.assertAlmostEqual(run_showdown.mcnemar_exact(0, 6), 0.03125)
        self.assertAlmostEqual(run_showdown.mcnemar_exact(2, 8), 0.109375)
        self.assertEqual(run_showdown.mcnemar_exact(4, 4), 1.0)

    def test_bootstrap_ci_contains_mean(self) -> None:
        a = [1, 1, 0, 1, 1, 0, 1, 1, 1, 0] * 6
        b = [1, 0, 0, 1, 0, 0, 1, 0, 1, 0] * 6
        m, lo, hi = run_showdown.paired_bootstrap(a, b, iters=4000)
        self.assertAlmostEqual(m, 0.3)
        self.assertTrue(lo < m < hi and lo > 0)

    def test_default_pairs(self) -> None:
        self.assertEqual(run_showdown.default_pairs(["base", "pi-adapted", "v05-armb", "v05-armw"]),
                         [("v05-armb", "pi-adapted"), ("v05-armb", "base"), ("v05-armw", "pi-adapted"),
                          ("v05-armw", "base")])


@unittest.skipUnless(shutil.which("bwrap") and shutil.which("g++") and shutil.which("tsc"), "needs bwrap, g++, tsc")
class EndToEnd(unittest.TestCase):
    def test_runner_self_test(self) -> None:
        self.assertEqual(run_showdown.self_test(), 0)


_V05_NATIVE_ENV = os.environ.get("EXTENSA_V05_NATIVE_DIR", "")


@unittest.skipUnless(bool(_V05_NATIVE_ENV) and Path(_V05_NATIVE_ENV).is_dir(), "needs EXTENSA_V05_NATIVE_DIR")
class Contamination(unittest.TestCase):
    def test_zero_hits_against_v05(self) -> None:
        import contamination

        rep = contamination.check(ITEMS, include_openfrontier=False)
        self.assertEqual(rep["hits"], [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
