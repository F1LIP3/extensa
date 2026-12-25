#!/usr/bin/env python3
"""Unit tests for Extensa v1.0.0 public proof harness & HF privacy sanitizer."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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

                # Track 2: fresh sampled coding must have EXTENSA_SUFFIX_CACHE=0 and no --spec-relaxed.
                t2 = tracks["fresh_sampled_coding"]
                self.assertFalse(t2["suffix_cache"])
                self.assertFalse(t2["spec_relaxed"])
                self.assertEqual(t2["env"]["EXTENSA_SUFFIX_CACHE"], "0")
                self.assertNotIn("--spec-relaxed", " ".join(t2["command"]))

                # Track 3: separate warm suffix-cache track must be explicitly isolated.
                t3 = tracks["two_turn_code_edit_warm_suffix"]
                self.assertTrue(t3["suffix_cache"])
                self.assertEqual(t3["env"]["EXTENSA_SUFFIX_CACHE"], "1")

                # Track 4: greedy ABBA must set EXTENSA_SUFFIX_CACHE=0 and omit --spec-relaxed.
                t4 = tracks["greedy_coding_abba"]
                self.assertFalse(t4["suffix_cache"])
                self.assertIn("EXTENSA_SUFFIX_CACHE=0", t4["command"])
                self.assertNotIn("--spec-relaxed", " ".join(t4["command"]))

                # Track 5: full suite includes 128K, 470K, and 650K.
                t5_tgts = [x["target"] for x in tracks["long_context_niah"]["targets"]]
                self.assertEqual(t5_tgts, ["128K", "470K", "650K"])

                # Confirm --spec-relaxed never appears in any planned command.
                self.assertNotIn("--spec-relaxed", json.dumps(rep["plan"]))

    def test_rejects_spec_relaxed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable, str(TOOLS_DIR / "verify_v1.py"),
                    "--dry-run", "--mock-vram-mib", "32768",
                    "--extra-args", "--spec-relaxed 0.5",
                    "--out", str(Path(td) / "bad"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("forbidden", proc.stderr)


class TestCheckHfPrivacy(unittest.TestCase):
    def test_catches_leaks_including_safetensors_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "/home/s4225872/extensa-lora/models/Qwen4-35B-A3B"}),
                encoding="utf-8",
            )
            (tmp / "notes.md").write_text(
                "Contact dev@example.org or check /Users/alice/work and 192.168.68.10\n",
                encoding="utf-8",
            )
            header_obj = {"__metadata__": {"src": "/home/s4225872/run1"}}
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

    def test_repo_docs_and_hf_cards_clean(self) -> None:
        targets = [
            REPO_ROOT / "docs" / "hf-cards",
            REPO_ROOT / "docs" / "v1.0.0-README-draft.md",
        ]
        for target in targets:
            count, findings = check_hf_privacy.scan_path(target)
            self.assertGreater(count, 0)
            self.assertEqual(findings, [], f"unexpected privacy findings in {target}: {findings}")


if __name__ == "__main__":
    unittest.main()
