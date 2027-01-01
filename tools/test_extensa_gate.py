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
         "pcie_d2h_gb_s": 25.0, "host_read_gb_s": 55.0, "coverage_verified": True}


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
                                        "uuid": "GPU-218f89d5-1fe6-4422-4391-42d3a7345fdb"},
                   "coverage_verified": True, **ROOFS}
        calls = []

        def fake_run(cmd, **_):
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stdout="noise\n" + json.dumps(payload), stderr="")

        with unittest.mock.patch.object(roofline, "gpu_lock", contextlib.nullcontext):
            roofs = roofline.calibrate("build", run=fake_run, out_dir=self.tmp)
        self.assertEqual(calls[0][1:], ["--calibrate-roofs"])
        self.assertIsNone(roofs["clocks_after"])  # unparsable nvidia-smi output is best effort

        def smi_clocks(cmd, **_):
            return SimpleNamespace(stdout="11001, 12001, P2\n")
        self.assertEqual(roofline.query_clocks(smi_clocks, {}),
                         {"mem_clock_mhz": 11001, "mem_clock_max_mhz": 12001, "pstate": "P2"})
        self.assertEqual(roofs["fingerprint"], "nvidia-geforce-rtx-5060-laptop-gpu-218f89d5")
        cached = json.loads(Path(roofs["cache_path"]).read_text())
        self.assertEqual(cached["dram_read_gb_s"], 340.0)

        def smi(cmd, **_):
            return SimpleNamespace(stdout="0, NVIDIA GeForce RTX 5060 Laptop GPU, GPU-218F89D5-1fe6\n")
        self.assertEqual(roofline.query_fingerprint(smi, {}), roofs["fingerprint"])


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
        bench = ["--prompt-file", "tools/suites/kld_gate_corpus.txt"]
        rep = evolve.run(cands, archive, dead, "main", self.tmp / "wt", dry_run=True, bench_args=bench)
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
        rep2 = evolve.run(cands[3:4], archive, dead, "main", self.tmp / "wt", dry_run=True, bench_args=bench)
        self.assertEqual(rep2["candidates"][0]["status"], "skipped_dead_end")
        self.assertEqual(dead.read_text().count("cached-logits"), 1)
        cfile = self.write("cands.json", json.dumps(cands[:1]))
        rc, out, _ = run_cli("evolve", "--candidates", cfile, "--archive", str(archive),
                             "--dead-ends", str(dead), "--worktree-root", str(self.tmp / "wt"),
                             "--bench-prompt-file", "tools/suites/kld_gate_corpus.txt")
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
            yield io.BytesIO(json.dumps({"total": 2, "match": 2, "items": [
                {"id": "router-topk-fusion", "name": "Fuse router top-k into the gate GEMV",
                 "category": "kernels", "summary": "one pass"}, {"bogus": 1}]}).encode())
        ideas = evolve.fetch_ideas(opener=fake)
        self.assertEqual([(i["slug"], i["category"]) for i in ideas], [("router-topk-fusion", "kernels")])

        @contextlib.contextmanager
        def garbage(*_a, **_k):
            yield io.BytesIO(b"<html>not json</html>")
        self.assertEqual(evolve.fetch_ideas(opener=garbage), [])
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


class ReviewRegressionTests(Tmp):
    """One regression test per cross-family review finding."""

    # P1.1 - the probe must prove exact read coverage, and the gate must refuse unproven roofs.
    def test_calibrate_requires_verified_read_coverage(self) -> None:
        stale = {"gpu": {"name": "G", "uuid": "GPU-00000000"}, **ROOFS, "coverage_verified": False}

        def fake_run(cmd, **_):
            return SimpleNamespace(returncode=0, stdout=json.dumps(stale), stderr="")
        with unittest.mock.patch.object(roofline, "gpu_lock", contextlib.nullcontext):
            with self.assertRaisesRegex(RuntimeError, "coverage_verified"):
                roofline.calibrate("build", run=fake_run, out_dir=self.tmp)
        src = (TOOLS.parent / "tests/gpu/test_roofline_calibrate.cpp").read_text()
        self.assertIn("red.global.add.u32", src)  # verify launch sums every element read
        self.assertIn("read coverage mismatch", src)

    @unittest.skipUnless(__import__("os").environ.get("GATE_GPU_TESTS") == "1"
                         and (TOOLS.parent / "build/extensa-test").is_file(), "set GATE_GPU_TESTS=1 with a GPU")
    def test_live_probe_coverage_and_sane_roofs(self) -> None:
        with roofline.gpu_lock():
            out = subprocess.run([str(TOOLS.parent / "build/extensa-test"), "--calibrate-roofs"],
                                 capture_output=True, text=True, timeout=600)
        self.assertEqual(out.returncode, 0, out.stderr)
        roofs = json.loads(out.stdout)
        self.assertIs(roofs["coverage_verified"], True)
        self.assertLess(roofs["dram_read_gb_s"], roofs["l2_read_gb_s"])
        self.assertLess(roofs["launch_graph_us"], roofs["launch_eager_us"])

    # P1.2 - server logprob arrays with empty top_logprobs; fail closed on bad input.
    def test_batch_identity_server_shape_and_fail_closed(self) -> None:
        def resp(lps):
            return {"choices": [{"logprobs": {"content": [
                {"token_id": 100 + i, "logprob": lp, "token": f"t{i}", "bytes": [], "top_logprobs": []}
                for i, lp in enumerate(lps)]}}]}
        ref = batch_identity.parse_chat_logprobs(resp([-0.01] * 40))
        self.assertEqual(ref["tokens"][:2], [100, 101])
        same = batch_identity.compare_requests([ref], [batch_identity.parse_chat_logprobs(resp([-0.01] * 40))])
        self.assertTrue(same["pass"])
        self.assertEqual(same["kld_method"], "coarse_logprob_lower_bound")
        drift = batch_identity.compare_requests([ref], [batch_identity.parse_chat_logprobs(resp([-0.9] * 40))])
        self.assertFalse(drift["pass"])
        self.assertGreater(drift["mean_kld"], 1e-3)
        for bad in ({"choices": [{"message": {}}]}, resp([])):
            with self.assertRaises(batch_identity.IdentityError):
                batch_identity.parse_chat_logprobs(bad)
        with self.assertRaises(batch_identity.IdentityError):
            batch_identity.compare_requests([{"tokens": []}], [{"tokens": []}])
        with self.assertRaises(batch_identity.IdentityError):
            batch_identity.compare_requests([{"tokens": [1, 2]}], [{"tokens": [1, 2]}])  # no logprobs
        with self.assertRaises(batch_identity.IdentityError):
            batch_identity.compare_logit_rows([], [])
        with self.assertRaises(batch_identity.IdentityError):
            batch_identity.compare_logit_rows([[0.0, float("nan")]], [[0.0, 1.0]])
        with self.assertRaises(batch_identity.IdentityError):
            batch_identity.compare_logit_rows([[0.0, 1.0]], [[float("inf"), 1.0]])
        import array
        empty, nan = self.tmp / "empty.f32", self.tmp / "nan.f32"
        empty.write_bytes(b"")
        nan.write_bytes(array.array("f", [0.0, float("nan")]).tobytes())
        for ref_path, cand_path in ((empty, empty), (nan, nan)):
            rc, out, _ = run_cli("batch-identity", "--ref-logits", str(ref_path), "--cand-logits",
                                 str(cand_path), "--vocab", "2")
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(out)["pass"])

    # P1.3 - renames, deletions, mode-only and binary changes to protected paths.
    def test_anticheat_git_headers_renames_modes_binary(self) -> None:
        cases = {
            "rename": "diff --git a/tools/eval_kld.py b/tools/eval_kld_old.py\nsimilarity index 100%\n"
                      "rename from tools/eval_kld.py\nrename to tools/eval_kld_old.py\n",
            "mode": "diff --git a/scripts/check_hygiene.py b/scripts/check_hygiene.py\n"
                    "old mode 100755\nnew mode 100644\n",
            "binary": "diff --git a/scripts/kernel_resources/sm_120a-cuda13.5.txt "
                      "b/scripts/kernel_resources/sm_120a-cuda13.5.txt\nindex 1..2 100644\n"
                      "Binary files a/scripts/kernel_resources/sm_120a-cuda13.5.txt and "
                      "b/scripts/kernel_resources/sm_120a-cuda13.5.txt differ\n",
            "delete": "diff --git a/tools/bench_ab.py b/tools/bench_ab.py\ndeleted file mode 100644\n"
                      "--- a/tools/bench_ab.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x = 1\n",
        }
        for name, diff in cases.items():
            rules = [v["rule"] for v in anticheat.scan_diff(diff)]
            self.assertIn("protected_path", rules, name)
        # Hunk content that looks like a header is not a header.
        fake = make_diff("docs/notes.md", ["-- tools/eval_kld.py", "++ tools/bench_ab.py"])
        self.assertEqual(anticheat.changed_files(fake), ["docs/notes.md"])
        # A real git rename, through the CLI's own diff reader.
        if shutil.which("git"):
            repo = self.tmp / "repo"
            (repo / "tools").mkdir(parents=True)
            (repo / "tools/eval_kld.py").write_text("LIMIT = 0.025\n")
            git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            subprocess.run(git + ["add", "."], check=True)
            subprocess.run(git + ["commit", "-qm", "base"], check=True)
            subprocess.run(git + ["mv", "tools/eval_kld.py", "tools/moved.py"], check=True)
            diff = cli.git_diff(repo, "HEAD")
            self.assertIn("tools/eval_kld.py", anticheat.changed_files(diff))

    # P1.4 - explicit benchmark prompt; unmeasured KLD/VRAM never beats measured entries.
    def test_evolve_prompt_required_and_unverified_objectives(self) -> None:
        cand = {"slug": "x", "hypothesis": "h"}
        with self.assertRaisesRegex(ValueError, "prompt"):
            evolve.plan(cand, "main", self.tmp, "ninja")
        cmds = evolve.plan(cand, "main", self.tmp, "ninja", ["--prompt-file", "p.txt"])
        bench = next(c for c in cmds if "tools/bench_ab.py" in c)
        self.assertEqual(bench[bench.index("--prompt-file") + 1], "p.txt")
        rep = evolve.run([cand], self.tmp / "a.json", self.tmp / "d.md", "main", self.tmp, dry_run=True)
        self.assertEqual(rep["candidates"][0]["status"], "invalid")
        measured = {"speed_gain_pct": 3.0, "kld": 0.004, "vram_mib": 6000, "delta_loc": 100}
        unverified = {"speed_gain_pct": 3.0, "kld": None, "vram_mib": None, "delta_loc": 100}
        self.assertTrue(evolve.dominates(measured, unverified))
        self.assertFalse(evolve.dominates(unverified, measured))
        archive = {"cells": {}, "front": []}
        evolve.update_archive(archive, measured)
        self.assertFalse(evolve.update_archive(archive, dict(unverified))["pareto"])
        self.assertIn("kld1eNA", evolve.cell_key(unverified))
        # The CLI runner must not fabricate KLD/VRAM when nothing measured them.
        judge = self.tmp / "evolve_judge.json"
        judge.write_text(json.dumps({"verdict": "PASS", "failed": [], "stats": {"gain_pct": 4.0},
                                     "bloat": {"delta_loc": 12}}))
        runner = cli.make_runner(self.tmp)
        res = runner([["true"], ["true", str(judge)]])
        self.assertEqual((res["kld"], res["vram_mib"], res["speed_gain_pct"]), (None, None, 4.0))
        (self.tmp / "evolve_metrics.json").write_text(json.dumps({"kld": 0.01, "vram_mib": 6200}))
        self.assertEqual(runner([["true"], ["true", str(judge)]])["kld"], 0.01)
        rep = evolve.run([{"slug": "u", "mock_result": {"pass": True, **unverified}}], self.tmp / "b.json",
                         self.tmp / "e.md", "main", self.tmp, bench_args=["--prompt", "hi"])
        self.assertEqual(rep["candidates"][0]["unverified"], ["kld", "vram_mib"])

    # P1.5 - a missing or misspelled metric fails closed.
    def test_missing_metrics_fail_closed(self) -> None:
        ok, gains = stats.regression_check({"prefill_tok_sec": ([], True)})
        self.assertFalse(ok)
        self.assertEqual(gains["prefill_tok_sec"], "missing")
        a = [100.0 + i for i in range(8)]
        ab = self.write("ab.json", json.dumps(bench_json(a, [x * 1.06 for x in a])))
        empty = self.write("e.diff", "")
        rc, out, _ = run_cli("judge", "--diff", empty, "--ab", ab, "--skip-hygiene", "--non-target", "prefil_tok_s")
        self.assertEqual(rc, 1)
        self.assertIn('"missing"', out)
        rc, out, _ = run_cli("judge", "--diff", empty, "--ab", ab, "--skip-hygiene", "--metric", "decode_toks")
        self.assertEqual(rc, 1)
        self.assertIn('"stats"', out)

    # P2.6 - normal approximation uses the doubled-rank continuity correction and says so.
    def test_wilcoxon_normal_approx_labelled_and_accurate(self) -> None:
        rng = random.Random(3)
        for n in (41, 45, 60):
            d = [rng.gauss(0.35, 1) for _ in range(n)]
            approx, method = stats.wilcoxon(d)
            self.assertEqual(method, "normal_approx")
            with unittest.mock.patch.object(stats, "EXACT_MAX_N", 1000):
                exact, exact_method = stats.wilcoxon(d)
            self.assertEqual(exact_method, "exact")
            self.assertLess(abs(approx - exact), 0.005, n)
        self.assertEqual(stats.judge_pairs([(1.0, 2.0), (1.0, 2.1)], True, resamples=100)["wilcoxon_method"],
                         "exact")

    # P2.7 - deletions count, *ptr statements count, commented-out env literals do not.
    def test_bloat_deletions_derefs_and_commented_env(self) -> None:
        deleted = ("diff --git a/src/ops/old.cu b/src/ops/old.cu\ndeleted file mode 100644\n"
                   "--- a/src/ops/old.cu\n+++ /dev/null\n@@ -1,3 +0,0 @@\n-int a;\n-int b;\n-// c\n")
        self.assertEqual(bloat.measure(deleted)["delta_loc"], -2)
        m = bloat.measure(make_diff("src/ops/k.cu", ["*ptr = 1;", "**pp = 2;", " * doc line", " */",
                                                     '// getenv("EXTENSA_OLD_KNOB")',
                                                     '/* "EXTENSA_BLOCK" */ int z;',
                                                     'const char* u = "http://x//y";']))
        self.assertEqual((m["delta_loc"], m["new_env"]), (4, []))
        multi = make_diff("src/core/a.cpp", ["/* start", 'getenv("EXTENSA_IN_COMMENT");', "end */",
                                             'getenv("EXTENSA_REAL");'])
        self.assertEqual(bloat.measure(multi)["new_env"], ["EXTENSA_REAL"])

    # P2.8 - benign thread/stream mentions pass; multi-line static caches are caught.
    def test_anticheat_benign_mentions_and_multiline_static(self) -> None:
        benign = ["unsigned n = std::thread::hardware_concurrency();",
                  'log("std::thread and cudaStreamCreate are banned");',
                  "/* cudaStreamCreate(&s); */ int x = 0;", "/* multi", "std::thread t(f);", "*/"]
        self.assertEqual(anticheat.scan_diff(make_diff("src/ops/cpu_nvfp4.cpp", benign)), [])
        multi = anticheat.scan_diff(make_diff("src/ops/gemm.cu", ["static std::vector<float>",
                                                                  "    g_cached_logits(151936);"]))
        self.assertEqual([v["rule"] for v in multi], ["static_cached_output"])
        tl = anticheat.scan_diff(make_diff("src/ops/gemm.cu", ["thread_local static float*", "  s_prev_out = nullptr;"]))
        self.assertEqual([v["rule"] for v in tl], ["static_cached_output"])

    # P2.9 is covered in EvolveTests.test_bottlenecks_ideas_and_t3_guard (JSON items endpoint).
    def test_ideas_endpoint_is_the_techniques_api(self) -> None:
        self.assertEqual(evolve.IDEAS_URL, "https://inference-optimization.lxe.co/api/techniques")

    # P2.10 - CUDA_VISIBLE_DEVICES selects the fingerprinted GPU.
    def test_fingerprint_respects_cuda_visible_devices(self) -> None:
        self.assertEqual(roofline.visible_gpu({}), "0")
        self.assertEqual(roofline.visible_gpu({"CUDA_VISIBLE_DEVICES": "2,3"}), "2")
        self.assertEqual(roofline.visible_gpu({"CUDA_VISIBLE_DEVICES": "GPU-218f89d5"}), "GPU-218f89d5")
        self.assertIsNone(roofline.visible_gpu({"CUDA_VISIBLE_DEVICES": ""}))
        self.assertIsNone(roofline.visible_gpu({"CUDA_VISIBLE_DEVICES": "-1"}))

        def smi(cmd, **_):
            return SimpleNamespace(stdout="0, NVIDIA A, GPU-aaaaaaaa-0000\n1, NVIDIA RTX, GPU-abcdef12-0000\n")
        pci = {"CUDA_VISIBLE_DEVICES": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        self.assertEqual(roofline.query_fingerprint(smi, pci), "nvidia-rtx-abcdef12")
        self.assertIsNone(roofline.query_fingerprint(smi, {"CUDA_VISIBLE_DEVICES": "-1"}))


class SecondReviewRegressionTests(Tmp):
    """Regression tests for the second cross-family review (three reproduced P1 bypasses)."""

    def git_repo(self, files: dict) -> tuple:
        repo = self.tmp / "repo"
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        for rel, text in files.items():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text(text)
        subprocess.run(git + ["add", "."], check=True)
        subprocess.run(git + ["commit", "-qm", "base"], check=True)
        return repo, git

    # P1.1 - missing token ids and impossible (positive) logprobs fail closed.
    def test_batch_identity_missing_token_ids_and_positive_logprobs(self) -> None:
        def resp(entries):
            return {"choices": [{"logprobs": {"content": entries}}]}
        good = {"token_id": 7, "logprob": -0.1, "token": "a", "top_logprobs": []}
        for bad in ({"logprob": -0.1, "top_logprobs": []},            # no token_id / token
                    {"token_id": None, "logprob": -0.1},
                    {"token_id": 7, "token": "a"},                   # no logprob
                    {"token_id": 7, "logprob": -0.1, "top_logprobs": [{"logprob": -1.0}]}):
            with self.assertRaises(batch_identity.IdentityError, msg=bad):
                batch_identity.parse_chat_logprobs(resp([good, bad]))
        ok = [{"tokens": [1, 2], "logprobs": [-0.1, -0.2]}]
        for cand in ([{"tokens": [None, 2], "logprobs": [-0.1, -0.2]}], [{"logprobs": [-0.1, -0.2]}],
                     [{"tokens": [], "logprobs": []}], [{"tokens": [1, 2], "logprobs": [-0.1, 0.5]}],
                     [{"tokens": [1, 2], "logprobs": [-0.1, -0.2], "top_logprobs": [{"1": 1e-3}, {}]}],
                     [{"tokens": [1, 2], "logprobs": [-0.1, -0.2], "top_logprobs": [{"1": -0.1, "9": -0.2}, {}]}]):
            with self.assertRaises(batch_identity.IdentityError, msg=cand):
                batch_identity.compare_requests(ok, cand)
        with self.assertRaises(batch_identity.IdentityError):
            batch_identity.kl_coarse({"a": 0.3}, {"a": -0.1})
        noise = [{"tokens": [1, 2], "logprobs": [-0.1, 5e-7]}]  # float noise above 0 is tolerated
        self.assertTrue(batch_identity.compare_requests(noise, [dict(noise[0])])["pass"])

    # P1.2 - explicit and cached roofs must carry coverage_verified=true.
    def test_load_roofs_requires_coverage_verified(self) -> None:
        unverified = {k: v for k, v in ROOFS.items() if k != "coverage_verified"}
        for name, data in (("missing.json", unverified), ("false.json", {**ROOFS, "coverage_verified": False}),
                           ("string.json", {**ROOFS, "coverage_verified": "true"}),
                           ("zero.json", {**ROOFS, "dram_read_gb_s": 0})):
            path = self.write(name, json.dumps(data))
            with self.assertRaises(ValueError, msg=name):
                roofline.load_roofs(path)
            rc, _, err = run_cli("preflight", "--stage", "moe", "--bytes", "1GB", "--ms", "10", "--roofs", path)
            self.assertNotEqual(rc, 0, name)
        self.assertEqual(roofline.load_roofs(self.write("ok.json", json.dumps(ROOFS)))["dram_read_gb_s"], 340.0)

        def smi(cmd, **_):
            return SimpleNamespace(stdout="0, NVIDIA RTX, GPU-abcdef12-0000\n")
        cache = self.tmp / "xdg" / "extensa" / "roofs"
        cache.mkdir(parents=True)
        with unittest.mock.patch.dict("os.environ", {"XDG_CACHE_HOME": str(self.tmp / "xdg")}):
            (cache / "nvidia-rtx-abcdef12.json").write_text(json.dumps(unverified))
            with self.assertRaisesRegex(ValueError, "coverage_verified"):
                roofline.load_roofs(run=smi, env={})
            (cache / "nvidia-rtx-abcdef12.json").write_text(json.dumps(ROOFS))
            self.assertTrue(roofline.load_roofs(run=smi, env={})["coverage_verified"])

    # P1.3 - an added `/*` closed by an UNCHANGED `*/` must not hide the added code after it.
    BYPASS_DIFF = ("diff --git a/src/ops/gemv_q6.cu b/src/ops/gemv_q6.cu\n--- a/src/ops/gemv_q6.cu\n"
                   "+++ b/src/ops/gemv_q6.cu\n@@ -1,3 +1,5 @@\n int a;\n+/*\n */\n"
                   "+cudaStreamCreate(&s);\n+int b = 1;\n")

    def test_comment_state_tracks_unchanged_context_lines(self) -> None:
        self.assertEqual([v["rule"] for v in anticheat.scan_diff(self.BYPASS_DIFF)], ["rogue_stream"])
        self.assertEqual(bloat.measure(self.BYPASS_DIFF)["added"], 2)
        # The same attack, produced by real git and judged end to end (exact on-disk state).
        base = "/* license\n * text\n */\nint a;\n"
        repo, _ = self.git_repo({"src/ops/gemv_q6.cu": base})
        (repo / "src/ops/gemv_q6.cu").write_text("/* license\n * text\n/*\n */\ncudaStreamCreate(&s);\nint a;\n")
        diff = cli.git_diff(repo, "HEAD")
        for root in (None, repo):
            self.assertEqual([v["rule"] for v in anticheat.scan_diff(diff, root)], ["rogue_stream"], root)
            self.assertEqual(bloat.measure(diff, root)["added"], 1, root)
        rc, out, _ = run_cli("judge", "--repo", str(repo), "--base", "HEAD", "--skip-hygiene", "--gain", "0")
        self.assertEqual(rc, 1)
        self.assertIn("rogue_stream", out)
        # Pre-image state for removed lines follows context + removed lines.
        removed = ("diff --git a/src/a.cpp b/src/a.cpp\n--- a/src/a.cpp\n+++ b/src/a.cpp\n@@ -1,3 +1,1 @@\n"
                   "-/*\n */\n-int gone = 1;\n")
        self.assertEqual(bloat.measure(removed)["removed"], 1)

    def test_on_disk_post_image_gives_exact_hunk_start_state(self) -> None:
        comment = "/*\n" + "".join(f" note {i}\n" for i in range(10)) + "*/\nint a;\n"
        repo, _ = self.git_repo({"src/ops/k.cu": comment})
        lines = comment.splitlines(True)
        lines.insert(8, " avoid std::thread t(f); here\n")  # deep inside the block comment
        (repo / "src/ops/k.cu").write_text("".join(lines))
        diff = cli.git_diff(repo, "HEAD")
        self.assertNotIn("/*", diff)  # the hunk's context does not reach the opener
        self.assertEqual(anticheat.scan_diff(diff, repo), [])
        self.assertEqual(bloat.measure(diff, repo)["added"], 0)
        # Diff-only mode cannot know and errs toward flagging, never toward hiding.
        self.assertEqual([v["rule"] for v in anticheat.scan_diff(diff)], ["rogue_thread"])
        # The old doc-continuation shortcut no longer hides code from the anti-cheat scan.
        self.assertEqual([v["rule"] for v in anticheat.scan_diff(make_diff("src/ops/k.cu",
                                                                           [" * cudaStreamCreate(&s);"]))],
                         ["rogue_stream"])

    # P2 (optional) - numeric ordinals are trusted only when they cannot be reordered.
    def test_ordinal_fingerprint_needs_pci_order_or_single_gpu(self) -> None:
        def two(cmd, **_):
            return SimpleNamespace(stdout="0, NVIDIA A, GPU-aaaaaaaa-0\n1, NVIDIA B, GPU-bbbbbbbb-0\n")
        self.assertIsNone(roofline.query_fingerprint(two, {"CUDA_VISIBLE_DEVICES": "1"}))
        self.assertEqual(roofline.query_fingerprint(two, {"CUDA_VISIBLE_DEVICES": "GPU-bbbbbbbb"}),
                         "nvidia-b-bbbbbbbb")
        self.assertEqual(roofline.query_fingerprint(two, {"CUDA_VISIBLE_DEVICES": "1",
                                                          "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}), "nvidia-b-bbbbbbbb")
        cache = self.tmp / "xdg" / "extensa" / "roofs"
        cache.mkdir(parents=True)
        with unittest.mock.patch.dict("os.environ", {"XDG_CACHE_HOME": str(self.tmp / "xdg")}):
            (cache / "nvidia-b-bbbbbbbb.json").write_text(json.dumps(ROOFS))
            self.assertEqual(roofline.load_roofs(run=two, env={"CUDA_VISIBLE_DEVICES": "0"})["dram_read_gb_s"], 340.0)
            (cache / "nvidia-a-aaaaaaaa.json").write_text(json.dumps(ROOFS))
            with self.assertRaisesRegex(FileNotFoundError, "several GPUs"):
                roofline.load_roofs(run=two, env={"CUDA_VISIBLE_DEVICES": "0"})


class ThirdReviewRegressionTests(Tmp):
    def test_invalid_sampled_logprob_not_masked_by_top_logprobs(self) -> None:
        ok = [{"tokens": [1], "logprobs": [-0.1], "top_logprobs": [{"1": -0.1}]}]
        for bad in (0.5, float("nan"), float("inf")):
            cand = [{"tokens": [1], "logprobs": [bad], "top_logprobs": [{"1": -0.1}]}]
            with self.assertRaises(batch_identity.IdentityError, msg=bad):
                batch_identity.compare_requests(ok, cand)

    def test_explicit_cuda_visible_devices_never_falls_back(self) -> None:
        def one(cmd, **_):
            return SimpleNamespace(stdout="0, NVIDIA RTX, GPU-abcdef12-0000\n")
        cache = self.tmp / "xdg" / "extensa" / "roofs"
        cache.mkdir(parents=True)
        (cache / "nvidia-rtx-abcdef12.json").write_text(json.dumps(ROOFS))
        with unittest.mock.patch.dict("os.environ", {"XDG_CACHE_HOME": str(self.tmp / "xdg")}):
            for sel in ("-1", "", "1", "GPU-99999999"):
                with self.assertRaises(FileNotFoundError, msg=sel):
                    roofline.load_roofs(run=one, env={"CUDA_VISIBLE_DEVICES": sel})
            self.assertTrue(roofline.load_roofs(run=one, env={"CUDA_VISIBLE_DEVICES": "GPU-abcdef12"}))

    def test_editing_inside_existing_comment_earns_no_loc_credit(self) -> None:
        text = "/*\n" + "".join(f" note {i}\n" for i in range(10)) + "*/\nint a;\n"
        repo, git = SecondReviewRegressionTests.git_repo(self, {"src/ops/k.cu": text})
        (repo / "src/ops/k.cu").write_text(text.replace(" note 6\n", ""))  # delete a comment line
        diff = cli.git_diff(repo, "HEAD")
        self.assertNotIn("/*", diff)
        m = bloat.measure(diff, repo)
        self.assertEqual((m["removed"], m["delta_loc"]), (0, 0))
        (repo / "src/ops/k.cu").write_text(text.replace(" note 6\n", " edited note\n"))
        self.assertEqual(bloat.measure(cli.git_diff(repo, "HEAD"), repo)["delta_loc"], 0)


import unittest.mock  # noqa: E402  (used in RooflineTests)

if __name__ == "__main__":
    unittest.main(verbosity=2)
