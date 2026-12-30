#!/usr/bin/env python3
"""Unit tests for Extensa v1.0.0 public proof harness & HF privacy sanitizer."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_suite  # noqa: E402
import check_hf_privacy  # noqa: E402
import niah_gen  # noqa: E402
import verify_v1  # noqa: E402


class TestCodingFreshSuite(unittest.TestCase):
    def test_schema_and_bench_suite_compat(self) -> None:
        path = TOOLS_DIR / "suites" / "coding_fresh_6prompt.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["name"], "coding_fresh_6prompt")
        self.assertFalse(data["suffix_cache"])
        self.assertFalse(data["spec_relaxed"])
        self.assertEqual(data["prefix_cache_disk_mib"], 0)
        # Also verify bench_suite.parse_prompts succeeds at 262144 (32 GB tier ctx).
        entries_262k, _ = bench_suite.parse_prompts(data, 262144)
        self.assertEqual(len(entries_262k), 6)
        entries, meta = bench_suite.parse_prompts(data, 131072)
        self.assertEqual(len(entries), 6)
        self.assertEqual(len({e["seed"] for e in entries}), 6)
        self.assertEqual(len({e["name"] for e in entries}), 6)
        cats = {p["category"] for p in meta["prompts"]}
        self.assertEqual(
            cats,
            {"cpp_cuda", "python", "rust", "typescript", "systems_sql", "refactor_debug"},
        )


class TestNiahGen(unittest.TestCase):
    def test_determinism_and_placements(self) -> None:
        t1, n1, m1 = niah_gen.generate_haystack(32_000, seed=20261225)
        t2, n2, m2 = niah_gen.generate_haystack(32_000, seed=20261225)
        self.assertEqual(t1, t2)
        self.assertEqual(m1["sha256"], m2["sha256"])
        self.assertEqual([n["depth"] for n in n1], [0.10, 0.50, 0.90])
        self.assertEqual(len({n["passkey"] for n in n1}), 3)
        for n in n1:
            pos = t1.index(str(n["passkey"])) / len(t1)
            self.assertAlmostEqual(pos, float(n["depth"]), delta=0.05)

        t3, n3, _ = niah_gen.generate_haystack(32_000, seed=20261226)
        self.assertNotEqual(t1, t3)
        self.assertNotEqual(n1[0]["passkey"], n3[0]["passkey"])

    def test_verifier_and_dry_run_targets(self) -> None:
        for tgt in ("32K", "128K", "470K", "650K"):
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "niah_gen.py"), "--target", tgt, "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            plan = json.loads(proc.stdout)
            self.assertTrue(plan["dry_run"])
            self.assertEqual(len(plan["needles"]), 3)
            self.assertEqual([x["depth"] for x in plan["needles"]], [0.10, 0.50, 0.90])

        needles = niah_gen.make_needles(20261225, 128_000)
        ok = niah_gen.check_response_passkeys("\n".join(str(n["passkey"]) for n in needles), needles)
        self.assertTrue(ok["all_passed"])
        miss = niah_gen.check_response_passkeys(str(needles[0]["passkey"]), needles)
        self.assertFalse(miss["all_passed"])
        self.assertEqual(miss["passed"], 1)

    def test_self_test_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "niah_gen.py"), "--self-test"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("PASS", proc.stdout)


class TestVerifyV1(unittest.TestCase):
    def _run_dry(self, tmp: Path, vram_mib: int, suite: str = "standard", extra: str = "") -> dict:
        out_stem = tmp / f"receipt_{vram_mib}"
        cmd = [
            sys.executable, str(TOOLS_DIR / "verify_v1.py"),
            "--dry-run",
            "--mock-vram-mib", str(vram_mib),
            "--suite", suite,
            "--model", "/models/base",
            "--dflash", "/models/dflash2",
            "--lora", "/models/lora",
            "--out", str(out_stem),
        ]
        if extra:
            cmd += ["--extra-args", extra]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertTrue(out_stem.with_suffix(".md").is_file())
        return json.loads(out_stem.with_suffix(".json").read_text(encoding="utf-8"))

    def test_dry_run_tiers_and_isolation(self) -> None:
        cases = [
            (8192, "8gb", False, "int4", 131_072),
            (24576, "24gb", True, "int8", 131_072),
            (32768, "32gb", True, "int8", 262_144),
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for vram, exp_tier, exp_all_vram, exp_kv, exp_ctx in cases:
                rep = self._run_dry(tmp, vram, suite="full")
                self.assertEqual(rep["mode"], "dry-run")
                tier = rep["provenance"]["tier"]
                self.assertEqual(tier["tier"], exp_tier)
                self.assertEqual(tier["all_vram_mode"], exp_all_vram)
                self.assertEqual(tier["expected_kv_mode"], exp_kv)
                self.assertEqual(tier["ctx"], exp_ctx)
                self.assertFalse(rep["provenance"]["spec_relaxed_enabled"])
                self.assertFalse(rep["provenance"]["suffix_cache_fresh_coding"])
                self.assertTrue(rep["provenance"]["suffix_cache_two_turn_edit"])

                tracks = {t["id"]: t for t in rep["plan"]}
                self.assertEqual(len(tracks), 6)

                # Track 1: plain B=1 decode must omit --dflash (no --no-dflash flag exists).
                t1_cmd = tracks["plain_b1_decode"]["command"]
                self.assertNotIn("--dflash", t1_cmd)
                self.assertNotIn("--no-dflash", t1_cmd)
                self.assertEqual(tracks["plain_b1_decode"]["env"]["EXTENSA_SUFFIX_CACHE"], "0")

                # Track 2: fresh sampled coding must have EXTENSA_SUFFIX_CACHE=0, disk cache 0, and no --spec-relaxed.
                t2 = tracks["fresh_sampled_coding"]
                self.assertFalse(t2["suffix_cache"])
                self.assertFalse(t2["spec_relaxed"])
                self.assertEqual(t2["env"]["EXTENSA_SUFFIX_CACHE"], "0")
                self.assertIn("--prefix-cache-disk-mib 0", " ".join(t2["command"]))
                self.assertNotIn("--spec-relaxed", " ".join(t2["command"]))

                # Track 3: separate warm suffix-cache track must be explicitly isolated.
                t3 = tracks["two_turn_code_edit_warm_suffix"]
                self.assertTrue(t3["suffix_cache"])
                self.assertEqual(t3["env"]["EXTENSA_SUFFIX_CACHE"], "1")

                # Track 4: greedy ABBA must set EXTENSA_SUFFIX_CACHE=0, disk cache 0, and omit --spec-relaxed.
                t4 = tracks["greedy_coding_abba"]
                self.assertFalse(t4["suffix_cache"])
                self.assertIn("EXTENSA_SUFFIX_CACHE=0", t4["command"])
                self.assertIn("--prefix-cache-disk-mib 0", " ".join(t4["command"]))
                self.assertNotIn("--spec-relaxed", " ".join(t4["command"]))

                # Track 5: full suite includes 128K, 470K, and 650K.
                t5_tgts = [x["target"] for x in tracks["long_context_niah"]["targets"]]
                self.assertEqual(t5_tgts, ["128K", "470K", "650K"])

                # Track 6: prefill repeatability gated strictly on all-VRAM tiers (exempt on hybrid 8 GB).
                t6 = tracks["exactness_kld_and_lora_gate"]
                self.assertEqual(t6["prefill_repeatability_required"], exp_all_vram)
                if exp_all_vram:
                    self.assertIsNotNone(t6["commands"]["eval_prefill_repeatability"])
                else:
                    self.assertIsNone(t6["commands"]["eval_prefill_repeatability"])

                # Confirm --spec-relaxed never appears in any planned command.
                self.assertNotIn("--spec-relaxed", json.dumps(rep["plan"]))

    def test_runtime_residency_parse_and_live_guards(self) -> None:
        line = ("[extensa] ready: dense=1.00s, experts=2.00s, vram_cache=120/320 slots (warm=0 in 0.00s) "
                "[KV=INT4] [LoRA ON]\n")
        rt = verify_v1.parse_runtime_residency(line)
        self.assertEqual(rt, {"vram_cache_slots": 120, "total_experts": 320, "all_vram": False, "kv_mode": "int4"})
        self.assertTrue(verify_v1.parse_runtime_residency(line.replace("120/320", "320/320"))["all_vram"])
        self.assertIsNone(verify_v1.parse_runtime_residency("no ready line"))
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "verify_v1.py"), "--mock-vram-mib", "32768",
                 "--out", str(Path(td) / "live")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("only allowed with --dry-run", proc.stderr)

    def test_dry_run_receipt_is_path_free(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            rep = self._run_dry(tmp, 32768)
            dumped = json.dumps(rep)
            for raw in ("/models/base", "/models/dflash2", "/models/lora", str(tmp), str(TOOLS_DIR)):
                self.assertNotIn(raw, dumped)
            self.assertIn("<model>", dumped)
            self.assertEqual(rep["status"], "plan")
            t3 = {t["id"]: t for t in rep["plan"]}["two_turn_code_edit_warm_suffix"]
            self.assertIn("serve", t3["command"])
            self.assertEqual(len(t3["turns"]), 2)

    def test_rejects_forbidden_extra_args(self) -> None:
        bad_cases = (
            ("--spec-relaxed 0.5", "forbidden"),
            ("--spec-relaxed=0.5", "forbidden"),
            ("--prefix-cache-disk-mib 64", "conflicts"),
            ("--prefix-cache-disk-mib=64", "conflicts"),
            ("--prefix-cache-dir /tmp/pcache", "conflicts"),
            ("--prefix-cache-dir=/tmp/pcache", "conflicts"),
        )
        with tempfile.TemporaryDirectory() as td:
            for extra, needle in bad_cases:
                with self.subTest(extra=extra):
                    proc = subprocess.run(
                        [
                            sys.executable, str(TOOLS_DIR / "verify_v1.py"),
                            "--dry-run", "--mock-vram-mib", "32768",
                            f"--extra-args={extra}",
                            "--out", str(Path(td) / "bad"),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(needle, proc.stderr)

    def test_execute_tracks_mocked_8gb_and_32gb(self) -> None:
        telemetry = (
            "[extensa] prefill: 64 tok in 0.01s (6400.0 tok/s)\n"
            "[extensa] decode: 256 tok in 0.50s (512.0 tok/s) | dflash2=4.00 tok/round (accept 60.0%, 64 rounds)\n"
        )
        for vram_mib, exp_repeat_called in ((8192, False), (32768, True)):
            with self.subTest(vram_mib=vram_mib), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                args = argparse.Namespace(
                    bin="./build/extensa",
                    model="/models/base",
                    dflash="/models/dflash2",
                    lora="/models/lora",
                    lora_manifest="",
                    suite="standard",
                    fresh_suite=TOOLS_DIR / "suites" / "coding_fresh_6prompt.json",
                    abba_pairs=2,
                    niah_url="",
                    version="v1.0.0",
                    quant="NVFP4",
                    extra_args="",
                )
                tier = verify_v1.classify_gpu_tier(vram_mib)
                plan = verify_v1.build_plan(args, tier, tmp)
                calls: list[tuple[list[str], dict | None]] = []

                def fake_run(cmd, env=None, stdout=None, stderr=None, text=None, errors=None):
                    calls.append((list(cmd), dict(env) if env is not None else None))
                    if cmd and Path(cmd[0]).name == "extensa" or (cmd and cmd[0] == "./build/extensa"):
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=telemetry)
                    if any("eval_kld.py" in str(c) for c in cmd):
                        return subprocess.CompletedProcess(
                            cmd, 0, stdout=json.dumps({"rows": 10, "kld": 0.01, "p95": 0.02, "max": 0.05}), stderr=""
                        )
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

                fake_session = {"status": "ok", "turn1_s": 1.0, "turn2_s": 0.4, "turn2_prompt_tokens": 300,
                                "turn2_cached_tokens": 240, "turn2_cache_reuse": 0.8, "runtime": None}
                with mock.patch("subprocess.run", side_effect=fake_run), \
                        mock.patch.object(verify_v1, "run_two_turn_session", return_value=fake_session) as sess:
                    res = verify_v1.execute_tracks(args, plan, tier, tmp)
                sess.assert_called_once()

                by_id = {r["id"]: r for r in res}
                self.assertEqual(by_id["two_turn_code_edit_warm_suffix"]["turn2_cached_tokens"], 240)
                self.assertIn("deployed_kv_kld", by_id["exactness_kld_and_lora_gate"])
                self.assertEqual(by_id["exactness_kld_and_lora_gate"]["gold_kv"], "int8")
                self.assertEqual(by_id["fresh_sampled_coding"]["status"], "ok")
                self.assertEqual(by_id["exactness_kld_and_lora_gate"]["status"], "ok")

                # Confirm Track 2 ran 7 calls (6 fresh + 1 long) with EXTENSA_SUFFIX_CACHE=0 and disk cache 0.
                t2_calls = [
                    (c, e) for c, e in calls
                    if c[:2] == ["./build/extensa", "generate"] and "--temp" in c and c[c.index("--temp") + 1] == "0.7"
                ]
                self.assertEqual(len(t2_calls), 7)
                for c, e in t2_calls:
                    self.assertEqual(e.get("EXTENSA_SUFFIX_CACHE"), "0")
                    self.assertEqual(c[c.index("--prefix-cache-disk-mib") + 1], "0")

                # Confirm prefill repeatability gating matches all_vram_mode.
                rep_eval_calls = [c for c, _ in calls if any("eval_kld.py" in str(x) for x in c) and "1e-6" in c]
                self.assertEqual(bool(rep_eval_calls), exp_repeat_called)
                if not exp_repeat_called:
                    self.assertEqual(
                        by_id["exactness_kld_and_lora_gate"]["prefill_repeatability"]["status"],
                        "exempt_hybrid",
                    )


class TestCheckHfPrivacy(unittest.TestCase):
    def test_catches_leaks_including_safetensors_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "adapter_config.json").write_text(
                json.dumps({
                    "base_model_name_or_path": "/home/fixture-user/extensa-lora/models/Qwen4-35B-A3B",
                    "run_id": "s1234567",
                }),
                encoding="utf-8",
            )
            (tmp / "notes.md").write_text(
                "Contact dev@example.org or check /Users/alice/work and 10.0.0.1\n",
                encoding="utf-8",
            )
            header_obj = {"__metadata__": {"src": "/home/fixture-user/run1"}}
            header_bytes = json.dumps(header_obj).encode("utf-8")
            st_path = tmp / "adapter_model.safetensors"
            st_path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)

            count, findings = check_hf_privacy.scan_path(tmp)
            self.assertEqual(count, 3)
            rules = {f["rule"] for f in findings}
            self.assertIn("unix_home_path", rules)
            self.assertIn("alice_user_id", rules)
            self.assertIn("macos_home_path", rules)
            self.assertIn("email_address", rules)
            self.assertIn("private_ipv4", rules)
            self.assertTrue(any("#__header__" in str(f["file"]) for f in findings))

            rc = check_hf_privacy.main([str(tmp)])
            self.assertNotEqual(rc, 0)
            # Findings never carry the matched secret or absolute paths.
            dumped = json.dumps(findings)
            self.assertNotIn("fixture-user", dumped)
            self.assertNotIn("s1234567", dumped)
            self.assertNotIn("dev@example.org", dumped)
            self.assertNotIn(str(tmp), dumped)

    def test_escaped_windows_path_and_empty_scan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "cfg.json").write_text(json.dumps({"p": "C:" + "\\" + "Users" + "\\" + "bob" + "\\" + "x"}),
                                          encoding="utf-8")
            (tmp / "run.json").write_text(json.dumps({"p": "/data/" + "jdoe" + "/runs"}), encoding="utf-8")
            _, findings = check_hf_privacy.scan_path(tmp)
            rules = {f["rule"] for f in findings}
            self.assertIn("windows_user_path", rules)
            self.assertIn("cluster_user_path", rules)
            (tmp / "empty").mkdir()
            self.assertNotEqual(check_hf_privacy.main([str(tmp / "empty")]), 0)

    def test_scans_source_and_scheduler_file_suffixes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for suffix in (".py", ".sh", ".slurm", ".cpp", ".hpp"):
                (root / f"fixture{suffix}").write_text("student=s1234567\n", encoding="utf-8")
            count, findings = check_hf_privacy.scan_path(root)
            self.assertEqual(count, 5)
            self.assertEqual(len(findings), 5)
            self.assertTrue(all(f["rule"] == "alice_user_id" for f in findings))

    def test_release_docs_are_clean_and_stale_cards_are_removed(self) -> None:
        targets = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "NOTICE",
            REPO_ROOT / "llms.txt",
            REPO_ROOT / "install.sh",
            REPO_ROOT / "docs",
            REPO_ROOT / ".github" / "workflows" / "release.yml",
        ]
        for target in targets:
            count, findings = check_hf_privacy.scan_path(target)
            self.assertGreater(count, 0)
            self.assertEqual(findings, [], f"unexpected privacy findings in {target}: {findings}")
        self.assertFalse((REPO_ROOT / "README.v1.0.0.md").exists())
        self.assertFalse((REPO_ROOT / "docs" / "launch-v1.0.0").exists())
        self.assertFalse((REPO_ROOT / "docs" / "v1.0.0-README-draft.md").exists())
        self.assertFalse((REPO_ROOT / "docs" / "hf-cards" / "extensa-coding-lora-README.md").exists())
        self.assertFalse((REPO_ROOT / "docs" / "hf-cards" / "extensa-dflash2-README.md").exists())

    def test_installer_rejects_owner_placeholder_repository(self) -> None:
        installer = REPO_ROOT / "install.sh"
        env = {**os.environ, "EXTENSA_BASE_REPO": "owner/model"}
        result = subprocess.run(
            ["bash", str(installer), "--fetch", "base"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("placeholder", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
