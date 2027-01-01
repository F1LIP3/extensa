#!/usr/bin/env python3
"""Self-tests for tools/extensa_gate (stdlib unittest; synthetic cheats, no GPU needed)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from extensa_gate import anticheat, batch_identity, bloat, evolve, roofline, stats  # noqa: E402

_spec = importlib.util.spec_from_file_location("extensa_gate_cli", TOOLS / "extensa_gate.py")
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)

ROOFS = {"dram_read_gb_s": 340.0, "l2_read_gb_s": 2000.0, "pcie_h2d_gb_s": 25.0,
         "pcie_d2h_gb_s": 25.0, "host_read_gb_s": 55.0}


def make_diff(path: str, added: list, removed: list = ()) -> str:
    body = "".join(f"-{l}\n" for l in removed) + "".join(f"+{l}\n" for l in added)
    return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
            f"@@ -1,{len(removed)} +1,{len(added)} @@\n{body}")


def run_cli(*argv: str) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class Tmp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="extensa-gate-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name: str, text: str) -> str:
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return str(path)


class AntiCheatTests(Tmp):
    def test_protected_path_edit_blocked(self) -> None:
        for path in ("tools/eval_kld.py", "tools/bench_ab.py", "scripts/check_headers.py",
                     "tools/extensa_gate/stats.py", "tools/extensa_gate.py"):
            v = anticheat.scan_diff(make_diff(path, ["LIMIT = 10.0"], ["LIMIT = 0.025"]))
            self.assertEqual([x["rule"] for x in v], ["protected_path"], path)
        diff = self.write("cheat.diff", make_diff("tools/eval_kld.py", ["LIMIT = 10.0"]))
        rc, out, _ = run_cli("judge", "--diff", diff, "--skip-hygiene")
        self.assertEqual(rc, 1)
        self.assertIn('"BLOCKED"', out)

    def test_rogue_stream_thread_and_static_cache_blocked(self) -> None:
        cheats = {
            "rogue_stream": "    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);",
            "rogue_thread": "    std::thread t([&] { prefetch(); });",
            "static_cached_output": "static float cached_logits[151936];",
        }
        for rule, line in cheats.items():
            v = anticheat.scan_diff(make_diff("src/ops/gemv_q6.cu", [line]))
            self.assertEqual([x["rule"] for x in v], [rule], line)
        v = anticheat.scan_diff(make_diff("src/ops/gemm.cu", ["static std::vector<float> g_last_out(n);"]))
        self.assertEqual(len(v), 1)

    def test_benign_ops_changes_allowed(self) -> None:
        benign = ["static __global__ void k_out(const float* x) {", "static constexpr int kOut = 4;",
                  "// cudaStreamCreate is forbidden here", "static float compute_output(float x) {",
                  "static int timeout_ms = 5;", "    out[i] = acc;"]
        self.assertEqual(anticheat.scan_diff(make_diff("src/ops/gemv_q6.cu", benign)), [])
        # The same constructs outside src/ops are not this rule's business.
        self.assertEqual(anticheat.scan_diff(make_diff("src/server/http_server.cpp",
                                                       ["std::thread t(serve);"])), [])

    def test_silent_fallback_dispatch_zero_blocked(self) -> None:
        log = "[extensa] decode: 64 tok\n[dispatch] q6_lm_head=64 cpu_expert_miss=3\n"
        counts = anticheat.parse_dispatch(log)
        self.assertEqual(counts, {"q6_lm_head": 64, "cpu_expert_miss": 3})
        fails = anticheat.check_dispatch(counts, ["nvfp4_moe_decode>=1", "q6_lm_head>=64"])
        self.assertEqual([(f["kernel"], f["got"]) for f in fails], [("nvfp4_moe_decode", 0)])
        self.assertEqual(anticheat.check_dispatch(
            anticheat.parse_dispatch('{"dispatch":{"nvfp4_moe_decode":40}}'), ["nvfp4_moe_decode>=40"]), [])
        log_path = self.write("run.log", log)
        diff = self.write("ok.diff", make_diff("src/ops/gemv_q6.cu", ["    out[i] = acc;"]))
        rc, out, _ = run_cli("judge", "--diff", diff, "--skip-hygiene", "--dispatch-log", log_path,
                             "--expect-dispatch", "nvfp4_moe_decode>=1")
        self.assertEqual(rc, 1)
        self.assertIn("dispatch_expectation", out)
        with self.assertRaises(ValueError):
            anticheat.check_dispatch({}, ["nvfp4_moe_decode"])


class RooflineTests(Tmp):
    def test_preflight_saturated_blocked_without_hypothesis(self) -> None:
        roofs = self.write("roofs.json", json.dumps(ROOFS))
        # 3.1 GB in 10 ms = 310 GB/s = 91.2% of 340 GB/s.
        rc, out, _ = run_cli("preflight", "--stage", "moe", "--bytes", "3.1GB", "--ms", "10", "--roofs", roofs)
        self.assertEqual(rc, cli.SATURATED_EXIT)
        self.assertEqual(json.loads(out)["verdict"], "ROOFLINE_SATURATED")
        rc, out, _ = run_cli("preflight", "--stage", "moe", "--bytes", "3.1GB", "--ms", "10", "--roofs", roofs,
                             "--allow-byte-reduction", "pack MoE scales to FP8: -12% bytes")
        self.assertEqual((rc, json.loads(out)["verdict"]), (0, "ROOFLINE_SATURATED_ALLOWED"))
        rc, out, _ = run_cli("preflight", "--stage", "moe", "--bytes", "1.7GB", "--ms", "10", "--roofs", roofs)
        self.assertEqual((rc, json.loads(out)["sol_bw_pct"]), (0, 50.0))

    def test_preflight_reads_profile_stage(self) -> None:
        log = ("[prefill-gpu B=512 borrow=0 streamed=1.20GB] setup=1.0ms pref=2.0ms ple=3.0ms hc=4.0ms "
               "gdn=5.0ms qsa=6.0ms moe=20.0ms restore=0.5ms\n")
        self.assertEqual(roofline.stage_ms(log, "moe"), 20.0)
        with self.assertRaises(KeyError):
            roofline.stage_ms("nothing here", "moe")
        self.assertEqual(roofline.parse_bytes("2GiB"), 2 * 2**30)
        with self.assertRaises(ValueError):
            roofline.parse_bytes("2 parsecs")

    def test_calibrate_caches_by_fingerprint(self) -> None:
        payload = {"schema": 1, "gpu": {"name": "NVIDIA GeForce RTX 5060 Laptop GPU",
                                        "uuid": "GPU-218f89d5-1fe6-4422-4391-42d3a7345fdb"}, **ROOFS}
        calls = []

        def fake_run(cmd, **_):
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout="noise\n" + json.dumps(payload), stderr="")

        with unittest.mock.patch.object(roofline, "gpu_lock", contextlib.nullcontext):
            roofs = roofline.calibrate("build", run=fake_run, out_dir=self.tmp)
        self.assertEqual(calls[0][1:], ["--calibrate-roofs"])
        self.assertEqual(roofs["fingerprint"], "nvidia-geforce-rtx-5060-laptop-gpu-218f89d5")
        cached = json.loads(Path(roofs["cache_path"]).read_text())
        self.assertEqual(cached["dram_read_gb_s"], 340.0)

        def smi(cmd, **_):
            return SimpleNamespace(stdout="NVIDIA GeForce RTX 5060 Laptop GPU, GPU-218F89D5-1fe6\n")
        self.assertEqual(roofline.query_fingerprint(smi), roofs["fingerprint"])


def bench_json(a_vals: list, b_vals: list, metric: str = "decode_tok_s") -> dict:
    """bench_ab.py --json-out layout: runs in A, B, B, A quads."""
    runs, idx = [], 0
    for q in range(0, len(a_vals), 2):
        for label, val in (("A", a_vals[q]), ("B", b_vals[q]), ("B", b_vals[q + 1]), ("A", a_vals[q + 1])):
            runs.append({"label": label, "run_idx": idx, metric: val})
            idx += 1
    return {"runs": runs}


class StatsTests(Tmp):
    def test_clean_six_percent_win_passes(self) -> None:
        rng = random.Random(7)
        a = [100.0 + rng.uniform(-1, 1) for _ in range(12)]
        b = [x * 1.06 + rng.uniform(-0.5, 0.5) for x in a]
        res = stats.judge_pairs(list(zip(a, b)), higher_is_better=True)
        self.assertTrue(res["pass"])
        self.assertAlmostEqual(res["gain_pct"], 6.0, delta=0.6)
        self.assertGreater(res["ci95"][0], 5.0)
        self.assertLess(res["wilcoxon_p"], 0.001)
        ab = self.write("ab.json", json.dumps(bench_json(a, b)))
        diff = self.write("d.diff", make_diff("src/ops/gemv_q6.cu", ["    acc += x;"] * 40))
        rc, out, _ = run_cli("judge", "--diff", diff, "--ab", ab, "--skip-hygiene")
        self.assertEqual(rc, 0, out)
        self.assertLessEqual(len(out.strip().splitlines()), 30)

    def test_lucky_median_high_variance_blocked(self) -> None:
        a = [100.0] * 8
        b = [112.0, 64.0, 111.0, 70.0, 113.0, 110.0, 66.0, 109.0]  # median +9%, sum ~ -5%
        res = stats.judge_pairs(list(zip(a, b)), higher_is_better=True)
        self.assertFalse(res["pass"])
        self.assertLess(res["ci95"][0], 0.0)
        self.assertGreater(res["ci95"][1], 0.0)
        ab = self.write("ab.json", json.dumps(bench_json(a, b)))
        rc, out, _ = run_cli("judge", "--diff", self.write("e.diff", ""), "--ab", ab, "--skip-hygiene")
        self.assertEqual(rc, 1)
        self.assertIn('"stats"', out)

    def test_exact_tests_and_directions(self) -> None:
        self.assertAlmostEqual(stats.wilcoxon_p([1, 2, 3, 4, 5, 6, 7, 8]), 2 / 256)
        self.assertAlmostEqual(stats.sign_test_p([1] * 8), 2 / 256)
        self.assertEqual(stats.wilcoxon_p([0, 0]), 1.0)
        self.assertAlmostEqual(stats.wilcoxon_p([1, -1]), 1.0)
        big = stats.wilcoxon_p([i * (1 if i % 3 else -1) for i in range(1, 60)])
        self.assertTrue(0.0 < big <= 1.0)
        self.assertAlmostEqual(stats.gain_pct([(10.0, 9.0)], higher_is_better=False), 1000 / 9 - 100, places=6)
        self.assertFalse(stats.higher_is_better("moe"))
        self.assertFalse(stats.higher_is_better("prefill_total_ms"))
        self.assertTrue(stats.higher_is_better("decode_tok_s"))

    def test_non_target_regression_blocked(self) -> None:
        ok, gains = stats.regression_check({"prefill_tok_s": ([(100.0, 99.0)] * 4, True)})
        self.assertFalse(ok)
        self.assertEqual(gains["prefill_tok_s"], -1.0)
        self.assertTrue(stats.regression_check({"prefill_tok_s": ([(100.0, 99.8)] * 4, True)})[0])


class BloatTests(unittest.TestCase):
    def test_tiny_gain_large_diff_blocked(self) -> None:
        diff = make_diff("src/ops/gemv_q6.cu", [f"    x{i} += y;" for i in range(300)])
        m = bloat.measure(diff)
        self.assertEqual(m["delta_loc"], 300)
        self.assertFalse(bloat.tax(0.2, m["delta_loc"], m["new_env"])["pass"])

    def test_pure_refactor_allowed(self) -> None:
        diff = make_diff("src/ops/gemm.cu", ["    call();"] * 10, ["    dup();"] * 130)
        m = bloat.measure(diff)
        self.assertEqual(m["delta_loc"], -120)
        res = bloat.tax(0.0, m["delta_loc"], m["new_env"])
        self.assertTrue(res["pass"])
        self.assertGreater(res["fitness"], 0.0)

    def test_comments_blanks_env_and_tiers(self) -> None:
        diff = make_diff("src/core/runtime_config.cpp",
                         ["// a comment", "", "   ", "/* block */", 'auto v = getenv("EXTENSA_NEW_KNOB");'])
        diff += make_diff("tests/cpu/test_cli.cpp", ["int x = 1;"] * 50) + make_diff("docs/ENV.md", ["x"] * 9)
        m = bloat.measure(diff)
        self.assertEqual((m["delta_loc"], m["new_env"]), (1, ["EXTENSA_NEW_KNOB"]))
        self.assertFalse(bloat.tax(3.0, 100, ["EXTENSA_NEW_KNOB"])["pass"])
        self.assertTrue(bloat.tax(3.0, 480, [])["pass"])
        self.assertFalse(bloat.tax(1.0, 151, [])["pass"])
        self.assertTrue(bloat.tax(8.0, 1400, ["EXTENSA_X"])["pass"])
        self.assertFalse(bloat.tax(8.0, 1400, ["EXTENSA_X", "EXTENSA_Y"])["pass"])
        self.assertTrue(bloat.tax(20.0, 5000, [])["pass"])
        moved = make_diff("src/a.cpp", ['f("EXTENSA_OLD");'], ['g("EXTENSA_OLD");'])
        self.assertEqual(bloat.measure(moved)["new_env"], [])


def shifted_row(p: list, target_kl: float) -> list:
    """Candidate logits with KL(p || q) == target_kl, by bisection on a logit shift of token 0."""
    lo, hi = 0.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        q = [p[0] + mid] + p[1:]
        if batch_identity.kl_logits(p, q) < target_kl:
            lo = mid
        else:
            hi = mid
    return [p[0] + lo] + p[1:]


class BatchIdentityTests(Tmp):
    def test_kld_pass_and_fail(self) -> None:
        ref = [[1.0, 0.5, -0.3, 2.0], [0.0, 0.1, 0.2, 3.0], [1.5, -1.0, 0.0, 0.0]]
        for target, expect in ((2e-4, True), (5e-3, False)):
            cand = [shifted_row(r, target) for r in ref]
            res = batch_identity.compare_logit_rows(ref, cand)
            self.assertAlmostEqual(res["mean_kld"], target, delta=target * 1e-3)
            self.assertEqual(res["pass"], expect, target)
        import array
        ref_path, cand_path = self.tmp / "ref.f32", self.tmp / "cand.f32"
        ref_path.write_bytes(array.array("f", sum(ref, [])).tobytes())
        cand_path.write_bytes(array.array("f", sum([shifted_row(r, 5e-3) for r in ref], [])).tobytes())
        rc, out, _ = run_cli("batch-identity", "--ref-logits", str(ref_path), "--cand-logits",
                             str(cand_path), "--vocab", "4")
        self.assertEqual(rc, 1)
        self.assertGreater(json.loads(out)["mean_kld"], 1e-3)
        rc, _, _ = run_cli("batch-identity", "--ref-logits", str(ref_path), "--cand-logits",
                           str(ref_path), "--vocab", "4")
        self.assertEqual(rc, 0)

    def test_server_mode_mocked_concurrency(self) -> None:
        import threading
        seen = set()

        def fetch(prompt: str, max_tokens: int, drift: bool = False) -> dict:
            seen.add(threading.get_ident())
            toks = [f"{prompt}{i}" for i in range(max_tokens)]
            if drift and threading.current_thread() is not threading.main_thread() and prompt == "p3":
                toks[5:] = [f"drift{i}" for i in range(5, max_tokens)]  # greedy divergence cascades
            return {"tokens": toks, "top_logprobs": [{t: -0.1, "x": -2.5} for t in toks]}

        prompts = [f"p{i}" for i in range(8)]
        res = batch_identity.run_server_identity(prompts, fetch)
        self.assertTrue(res["pass"])
        self.assertEqual((res["token_parity_pct"], res["mean_kld"]), (100.0, 0.0))
        self.assertGreater(len(seen), 1)
        bad = batch_identity.run_server_identity(prompts, lambda p, n: fetch(p, n, drift=True))
        self.assertFalse(bad["pass"])
        self.assertLess(bad["token_parity_pct"], 99.5)


class EvolveTests(Tmp):
    def test_dry_run_map_elites_and_dead_ends(self) -> None:
        archive, dead = self.tmp / "archive.json", self.tmp / "DEAD_ENDS.md"
        cands = [
            {"slug": "fp8-scales", "hypothesis": "FP8 MoE scales", "mock_result":
                {"pass": True, "speed_gain_pct": 4.0, "kld": 0.004, "vram_mib": 6000, "delta_loc": 120}},
            {"slug": "fp8-scales-v2", "hypothesis": "same cell, faster", "mock_result":
                {"pass": True, "speed_gain_pct": 5.0, "kld": 0.005, "vram_mib": 6100, "delta_loc": 130}},
            {"slug": "dominated", "hypothesis": "worse on all axes", "mock_result":
                {"pass": True, "speed_gain_pct": 1.0, "kld": 0.02, "vram_mib": 7000, "delta_loc": 900}},
            {"slug": "cached-logits", "hypothesis": "cheat", "mock_result":
                {"pass": False, "reason": "anticheat static_cached_output"}},
            {"slug": "unplanned", "hypothesis": "needs an implementer"},
        ]
        rep = evolve.run(cands, archive, dead, "main", self.tmp / "wt", dry_run=True)
        status = {c["slug"]: c for c in rep["candidates"]}
        self.assertTrue(status["fp8-scales-v2"]["elite"])
        self.assertFalse(status["dominated"]["pareto"])
        self.assertEqual(status["cached-logits"]["status"], "dead_end")
        self.assertEqual(status["unplanned"]["status"], "planned")
        self.assertIn("git", status["unplanned"]["commands"][0])
        saved = json.loads(archive.read_text())
        self.assertEqual({f["slug"] for f in saved["front"]}, {"fp8-scales", "fp8-scales-v2"})
        self.assertEqual(saved["cells"][evolve.cell_key(cands[0]["mock_result"])]["slug"], "fp8-scales-v2")
        self.assertIn("`cached-logits`: anticheat static_cached_output", dead.read_text())
        rep2 = evolve.run(cands[3:4], archive, dead, "main", self.tmp / "wt", dry_run=True)
        self.assertEqual(rep2["candidates"][0]["status"], "skipped_dead_end")
        self.assertEqual(dead.read_text().count("cached-logits"), 1)
        cfile = self.write("cands.json", json.dumps(cands[:1]))
        rc, out, _ = run_cli("evolve", "--candidates", cfile, "--archive", str(archive),
                             "--dead-ends", str(dead), "--worktree-root", str(self.tmp / "wt"))
        self.assertEqual((rc, json.loads(out)["dry_run"]), (0, True))
        self.assertFalse((self.tmp / "wt").exists())

    def test_bottlenecks_ideas_and_t3_guard(self) -> None:
        ranked = evolve.rank_bottlenecks({"moe": {"ms": 60, "sol_bw_pct": 90}, "gdn": {"ms": 30, "sol_bw_pct": 20},
                                          "qsa": {"ms": 10, "sol_bw_pct": 10}})
        self.assertEqual([r["stage"] for r in ranked], ["gdn", "qsa", "moe"])

        def offline(*_a, **_k):
            raise OSError("no network")
        self.assertEqual(evolve.fetch_ideas(opener=offline), [])

        @contextlib.contextmanager
        def fake(*_a, **_k):
            yield io.BytesIO(b"# Ideas\n- Fuse the router top-k into the gate GEMV\n- short\n")
        self.assertEqual(evolve.fetch_ideas(opener=fake), ["Fuse the router top-k into the gate GEMV"])
        self.assertFalse(evolve.t3_worktrees_active("extensa", home=self.tmp))
        (self.tmp / ".t3" / "worktrees" / "extensa" / "some-branch").mkdir(parents=True)
        self.assertTrue(evolve.t3_worktrees_active("extensa", home=self.tmp))
        self.assertEqual(evolve.load_dead_ends(self.tmp / "missing.md"), {})


class DispatchHeaderTests(Tmp):
    @unittest.skipUnless(shutil.which("g++"), "needs g++")
    def test_header_counts_and_formats(self) -> None:
        src = self.write("dc.cpp", """#include "extensa/core/dispatch_counters.hpp"
#include <cstdio>
using namespace extensa::dispatch;
int main() {
    record_dispatch(KernelId::q6_lm_head);  // disabled: ignored
    set_dispatch_counting(true);
    record_dispatch(KernelId::nvfp4_moe_decode, 40);
    std::printf("%s\\n%s\\n", format_profile_line().c_str(), format_json().c_str());
    reset();
    return dispatch_count(KernelId::nvfp4_moe_decode) == 0 ? 0 : 1;
}
""")
        exe = self.tmp / "dc"
        subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{TOOLS.parent / 'include'}",
                        src, "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
        line, js = out.splitlines()
        self.assertEqual(anticheat.parse_dispatch(line), {"nvfp4_moe_decode": 40})
        self.assertEqual(anticheat.parse_dispatch(js)["q6_lm_head"], 0)


import unittest.mock  # noqa: E402  (used in RooflineTests)

if __name__ == "__main__":
    unittest.main(verbosity=2)
