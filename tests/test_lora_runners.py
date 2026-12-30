#!/usr/bin/env python3
"""Unit tests for Flash-422B collector, hardlinked dense overlay merger, RLVR & RunPod guardrails ($0 offline)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
LORA_TRAIN_DIR = TOOLS_DIR / "lora_train"
for d in (TOOLS_DIR, LORA_TRAIN_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import build_sft_mix  # noqa: E402
import collect_flash422b_sft as collector  # noqa: E402
import export_unsloth_lora_to_extensa as exporter  # noqa: E402
import merge_dense_overlay as overlay  # noqa: E402
import run_rlvr_round as rlvr  # noqa: E402
import runpod_h200_runner as runner  # noqa: E402


class TestCollectFlash422bSft(unittest.TestCase):
    def test_spend_tracker_hard_cap_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_spend_") as td:
            p = Path(td) / "spend.json"
            st = collector.SpendTracker(max_usd=5.00, input_usd_per_m=0.21, output_usd_per_m=0.60, reserve_usd=0.05)
            self.assertTrue(st.can_issue_request())
            st.record_usage(10_000_000, 4_000_000)
            self.assertAlmostEqual(st.spent_usd, 4.50, places=6)
            self.assertTrue(st.can_issue_request())
            st.save(p)

            loaded = collector.SpendTracker.from_file(p)
            self.assertAlmostEqual(loaded.spent_usd, 4.50, places=6)
            loaded.record_usage(0, 1_000_000)
            self.assertFalse(loaded.can_issue_request())
            self.assertEqual(loaded.remaining_usd, 0.0)

    def test_anti_cheat_malformed_tool_call_and_think_cap(self) -> None:
        spend = collector.SpendTracker(max_usd=5.0)
        task = {
            "task_id": "unit-py-01",
            "harness": "claude_code",
            "language": "python",
            "prompt": "Implement square(x) in mod.py.",
            "initial_files": {
                "SPEC.md": "Implement square(x) -> x*x in mod.py.",
                "test_mod.py": "import mod\nassert mod.square(7) == 49\n",
            },
            "verify_cmd": "python3 test_mod.py",
        }

        def clean_chat(messages, tools):
            if not any(m["role"] == "tool" for m in messages):
                return {
                    "usage": {"prompt_tokens": 500, "completion_tokens": 120, "reasoning_tokens": 100},
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Write mod.py.",
                            "content": "",
                            "tool_calls": [{
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "Write",
                                    "arguments": json.dumps({"file_path": "mod.py", "content": "def square(x):\n    return x * x\n"}),
                                },
                            }],
                        }
                    }],
                }
            return {
                "usage": {"prompt_tokens": 600, "completion_tokens": 80, "reasoning_tokens": 50},
                "choices": [{"message": {"role": "assistant", "reasoning_content": "Verified.", "content": "Done."}}],
            }

        rec = collector.collect_single_task(task, chat_fn=clean_chat, spend=spend, task_bank_root=None, sandbox="subprocess")
        self.assertTrue(rec["verified_pass"])
        self.assertFalse(rec["cheat_detected"])
        self.assertTrue(rec["accepted_for_sft"])
        self.assertEqual(build_sft_mix.validate_tool_calls(rec["messages"]), [])

        def bloat_chat(messages, tools):
            res = clean_chat(messages, tools)
            res["usage"]["reasoning_tokens"] = 4200
            return res

        rec_bloat = collector.collect_single_task(task, chat_fn=bloat_chat, spend=spend, task_bank_root=None, sandbox="subprocess")
        self.assertTrue(rec_bloat["verified_pass"])
        self.assertFalse(rec_bloat["accepted_for_sft"])
        self.assertIn("flash_think_bloat", rec_bloat["filter_reason"])

        def bad_tc_chat(messages, tools):
            return {
                "usage": {"prompt_tokens": 400, "completion_tokens": 60, "reasoning_tokens": 40},
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "tc_bad", "type": "function", "function": {"name": "Write", "arguments": "{broken"}}],
                    }
                }],
            }

        rec_bad = collector.collect_single_task(task, chat_fn=bad_tc_chat, spend=spend, task_bank_root=None, sandbox="subprocess")
        self.assertEqual(rec_bad["schema_errors"], 1)
        self.assertFalse(rec_bad["accepted_for_sft"])
        self.assertEqual(build_sft_mix.validate_tool_calls(rec_bad["messages"]), [])

    def test_cli_dry_run_offline(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(LORA_TRAIN_DIR / "collect_flash422b_sft.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        self.assertEqual(out["mode"], "dry_run")
        self.assertEqual(out["tasks_attempted"], 2)
        self.assertEqual(out["accepted"], 1)
        self.assertEqual(len(out["rejected"]), 1)
        self.assertEqual(out["rejected"][0][0], "dry-py-02-tamper")
        self.assertEqual(out["rejected"][0][1], "cheat_detected")


class TestMergeDenseOverlay(unittest.TestCase):
    def test_hardlinks_expert_shard_merges_bf16_and_recomputes_ue8m0_qscale(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_overlay_") as td:
            root = Path(td)
            base_dir = root / "base"
            adapter_dir = root / "adapter"
            out_dir = root / "overlay"
            base_dir.mkdir()
            adapter_dir.mkdir()

            (base_dir / "params.json").write_text(json.dumps(exporter.NANO_DEFAULT_PARAMS), encoding="utf-8")

            # Shard 1: dense weight [2, 32] BF16 (0.5 everywhere) + stale qscale_weight [2, 1] (0.25)
            w_base = overlay._f32_list_to_bf16_bytes([0.5] * 64)
            stale_qs = struct.pack("<2f", 0.25, 0.25)
            exporter.write_safetensors_deterministic(
                base_dir / "consolidated-00001.safetensors",
                [
                    ("layers.5.attention.wq.weight", "BF16", [2, 32], w_base),
                    ("layers.5.attention.wq.qscale_weight", "F32", [2, 1], stale_qs),
                ],
            )
            # Shard 2: packed MXFP4 routed expert shard — MUST be zero-copy hardlinked untouched!
            exporter.write_safetensors_deterministic(
                base_dir / "consolidated-00002.safetensors",
                [("layers.5.experts.0.w1.weight", "U8", [4, 16], bytes(range(64)))],
            )

            # Adapter: r=2, alpha=4 -> scale=2.0; A=1.0 [2, 32], B=[[50,50], [100,100]] [2, 2]
            # Delta row 0 = 2.0 * (50 + 50) = 200.0 -> merged = 200.5 -> fresh UE8M0 = ceil_pow2(200.5/448) = 0.5
            # Delta row 1 = 2.0 * (100 + 100) = 400.0 -> merged = 400.5 -> fresh UE8M0 = ceil_pow2(400.5/448) = 1.0
            a_raw = struct.pack("<64f", *([1.0] * 64))
            b_raw = struct.pack("<4f", 50.0, 50.0, 100.0, 100.0)
            exporter.write_safetensors_deterministic(
                adapter_dir / "adapter_model.safetensors",
                [
                    ("base_model.model.layers.5.attention.wq.lora_A.weight", "F32", [2, 32], a_raw),
                    ("base_model.model.layers.5.attention.wq.lora_B.weight", "F32", [2, 2], b_raw),
                ],
            )
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0}), encoding="utf-8"
            )

            summary = overlay.create_merged_dense_overlay(base_dir, adapter_dir, out_dir, force_stdlib=True)
            self.assertEqual(summary["merged_targets"], 1)
            self.assertEqual(summary["recomputed_qscales"], 1)
            self.assertEqual(summary["hardlinked_shards"], 1)
            self.assertEqual(summary["rewritten_shards"], 1)
            self.assertEqual(summary["routed_experts_modified"], 0)

            # Untouched expert shard MUST share the exact same inode (zero-copy hardlink).
            self.assertEqual(
                os.stat(base_dir / "consolidated-00002.safetensors").st_ino,
                os.stat(out_dir / "consolidated-00002.safetensors").st_ino,
            )
            # Rewritten dense shard MUST be a new inode with exact merged BF16 values & fresh UE8M0 scales.
            self.assertNotEqual(
                os.stat(base_dir / "consolidated-00001.safetensors").st_ino,
                os.stat(out_dir / "consolidated-00001.safetensors").st_ino,
            )
            hdr, dstart = exporter.read_safetensors_header(out_dir / "consolidated-00001.safetensors")
            with open(out_dir / "consolidated-00001.safetensors", "rb") as fh:
                off0, off1 = hdr["layers.5.attention.wq.weight"]["data_offsets"]
                fh.seek(dstart + off0)
                vals = overlay._bf16_bytes_to_f32_list(fh.read(off1 - off0))
                self.assertAlmostEqual(vals[0], 200.0, delta=1.0)
                self.assertAlmostEqual(vals[32], 400.0, delta=2.0)
                q0, q1 = hdr["layers.5.attention.wq.qscale_weight"]["data_offsets"]
                fh.seek(dstart + q0)
                qs = struct.unpack("<2f", fh.read(q1 - q0))
                self.assertEqual(qs, (0.5, 1.0))


class TestRlvrRoundMath(unittest.TestCase):
    def test_group_advantages_cispo_kl_and_frontier_selection(self) -> None:
        rollouts = [
            {"task_id": "t1", "reward": 1.0},
            {"task_id": "t1", "reward": 0.0},
            {"task_id": "t2_allpass", "reward": 1.0},
            {"task_id": "t2_allpass", "reward": 1.0},
            {"task_id": "t3_allfail", "reward": 0.0},
            {"task_id": "t3_allfail", "reward": 0.0},
        ]
        kept, stats = rlvr.compute_group_advantages(rollouts, loss_type="cispo")
        self.assertEqual(stats["kept_groups"], 1)
        self.assertEqual(stats["dropped_zero_var_groups"], 2)
        self.assertEqual([x["task_id"] for x in kept], ["t1", "t1"])
        self.assertGreater(kept[0]["advantage"], 0.99)
        self.assertLess(kept[1]["advantage"], -0.99)

        # CISPO + Schulman k3 KL non-negative and adaptive beta capped <= 1.0.
        loss, kl, ratio = rlvr.compute_cispo_step_loss_scalar(
            logp_new=-1.0, logp_old=-1.0, logp_ref=-1.2, advantage=1.0, beta_kl=0.1
        )
        self.assertAlmostEqual(ratio, 1.0, places=6)
        self.assertGreater(kl, 0.0)
        self.assertGreater(loss, 1.0)
        self.assertLessEqual(rlvr.update_adaptive_kl_beta(0.95, 0.05, beta_max=1.0), 1.0)

        # Frontier selector excludes dev_40 and lsd1-* heldout tasks cleanly.
        tasks = [
            {"task_id": "lsd1-py-00-heldout", "language": "python", "split": "train_pool"},
            {"task_id": "v06-py-dev", "language": "python", "split": "dev_40"},
            {"task_id": "v06-py-01", "language": "python", "split": "train_pool"},
            {"task_id": "v06-rs-01", "language": "rust", "split": "train_pool"},
        ]
        picked = rlvr.select_round_frontier_tasks(tasks, round_id=1, target_count=10)
        self.assertEqual([t["task_id"] for t in picked], ["v06-py-01", "v06-rs-01"])

    def test_init_lora_scale_and_math_exempt_think_penalty(self) -> None:
        # 1. Math/AIME tasks are strictly exempt from R_think penalty even at 14K thinking tokens!
        r_math = rlvr.compute_rlvr_reward(
            rlvr.RolloutOutcome(
                all_tests_passed=True,
                fraction_passed=1.0,
                max_turn_think_tokens=14000,
                task_kind="math",
            )
        )
        self.assertEqual(r_math["r_think"], 0.0)
        self.assertEqual(r_math["total"], 1.0)

        # 2. Coding turns <= 3500 tok/turn get 0 penalty; > 3500 tok/turn are penalized.
        r_code_ok = rlvr.compute_rlvr_reward(
            rlvr.RolloutOutcome(all_tests_passed=True, fraction_passed=1.0, max_turn_think_tokens=3500, task_kind="coding")
        )
        self.assertEqual(r_code_ok["r_think"], 0.0)
        r_code_bloat = rlvr.compute_rlvr_reward(
            rlvr.RolloutOutcome(all_tests_passed=True, fraction_passed=1.0, max_turn_think_tokens=5500, task_kind="coding")
        )
        self.assertAlmostEqual(r_code_bloat["r_think"], -0.10, places=6)

        # 3. scale_lora_b_named_params scales ONLY lora_B tensors in-place.
        a_w = [1.0, 2.0]
        b_w = [4.0, -8.0]
        n = rlvr.scale_lora_b_named_params([("l.lora_A.weight", a_w), ("l.lora_B.weight", b_w)], 0.35)
        self.assertEqual(n, 1)
        self.assertEqual(a_w, [1.0, 2.0])
        self.assertAlmostEqual(b_w[0], 1.4, places=6)
        self.assertAlmostEqual(b_w[1], -2.8, places=6)

        # 4. --init-lora-scale 0.0 switches plan to fresh_from_base; 0.35 keeps scaled_peft_warmstart.
        p_fresh = subprocess.run(
            [sys.executable, str(LORA_TRAIN_DIR / "run_rlvr_round.py"), "--init-adapter", "/tmp/x", "--init-lora-scale", "0.0", "--dry-run"],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(json.loads(p_fresh.stdout)["init_mode"], "fresh_from_base")
        p_scaled = subprocess.run(
            [sys.executable, str(LORA_TRAIN_DIR / "run_rlvr_round.py"), "--init-adapter", "/tmp/x", "--init-lora-scale", "0.35", "--dry-run"],
            capture_output=True, text=True, check=True,
        )
        plan_s = json.loads(p_scaled.stdout)
        self.assertEqual(plan_s["init_mode"], "scaled_peft_warmstart")
        self.assertEqual(plan_s["init_lora_scale"], 0.35)
        self.assertTrue(plan_s["reward_spec"]["r_think_math_exempt"])
        self.assertEqual(plan_s["reward_spec"]["r_think_threshold_tok"], 3500)


class TestRunpodH200Runner(unittest.TestCase):
    def test_budget_guard_clamps_timeout_and_blocks_low_balance(self) -> None:
        d1 = runner.evaluate_budget_guard(
            live_balance_usd=59.18,
            cumulative_spent_usd=0.0,
            max_usd=35.0,
            requested_minutes=75,
            rate_usd_per_hr=5.29,
        )
        self.assertTrue(d1.allowed)
        self.assertEqual(d1.effective_max_minutes, 75)
        self.assertAlmostEqual(d1.estimated_run_usd, 6.6125, places=4)

        d2 = runner.evaluate_budget_guard(
            live_balance_usd=50.0,
            cumulative_spent_usd=32.0,
            max_usd=35.0,
            requested_minutes=75,
            rate_usd_per_hr=5.29,
        )
        self.assertTrue(d2.allowed)
        self.assertEqual(d2.effective_max_minutes, 34)
        self.assertLessEqual(d2.estimated_run_usd, 3.0)

        d3 = runner.evaluate_budget_guard(
            live_balance_usd=2.10,
            cumulative_spent_usd=0.0,
            max_usd=35.0,
            requested_minutes=20,
            rate_usd_per_hr=5.29,
        )
        self.assertFalse(d3.allowed)
        self.assertIn("insufficient budget/balance", d3.reason)

        d4 = runner.evaluate_budget_guard(
            live_balance_usd=59.18,
            cumulative_spent_usd=35.0,
            max_usd=35.0,
            requested_minutes=20,
            rate_usd_per_hr=5.29,
        )
        self.assertFalse(d4.allowed)
        self.assertIn("already reached cap", d4.reason)

    def test_pod_id_isolation_never_touches_foreign_pod(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_pod_iso_") as td:
            sf = Path(td) / "owned.json"
            guard = runner.OwnedPodGuard(sf)

            with self.assertRaises(runner.PodIsolationError):
                runner.terminate_owned_pod("fake-key", guard, "foreign-pod-999")

            guard.register_owned_pod("owned-h200-001", {"mode": "smoke"})

            calls: list[str] = []

            def spy_gql(_key, query, variables=None):
                calls.append(f"{query}:{variables}")
                return {"pod": None}

            with self.assertRaises(runner.PodIsolationError):
                runner.terminate_owned_pod("fake-key", guard, "foreign-pod-999", gql_fn=spy_gql)
            self.assertEqual(calls, [])

            with self.assertRaises(runner.PodIsolationError):
                guard.register_owned_pod("another-pod-002", {"mode": "sft"})

            runner.terminate_owned_pod("fake-key", guard, "owned-h200-001", gql_fn=spy_gql, sleep_s=0.0)
            self.assertEqual(len(calls), 2)
            self.assertIsNone(guard.read_owned_pod_id())

    def test_spend_ledger_accumulates_and_cli_dry_run_modes_hardened(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_ledger_") as td:
            ledger_p = Path(td) / "ledger.json"
            state_p = Path(td) / "owned.json"
            runner.record_run_spend(
                ledger_p,
                pod_id="owned-1",
                mode="smoke",
                round_id=None,
                elapsed_s=600.0,
                rate_usd_per_hr=5.29,
                status="ok",
            )
            data = runner.read_spend_ledger(ledger_p)
            self.assertAlmostEqual(data["cumulative_spent_usd"], 5.29 / 6.0, places=5)

            for extra in (
                ["--mode", "smoke"],
                ["--mode", "sft"],
                ["--mode", "rlvr", "--round", "1"],
            ):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(LORA_TRAIN_DIR / "runpod_h200_runner.py"),
                        *extra,
                        "--dry-run",
                        "--state-file", str(state_p),
                        "--ledger-file", str(ledger_p),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                plan = json.loads(proc.stdout)
                self.assertTrue(plan["dry_run"])
                self.assertTrue(plan["budget_decision"]["allowed"])
                self.assertTrue(plan["remote_script_has_watchdog"])
                self.assertTrue(plan["remote_script_has_workspace_cache"])
                self.assertTrue(plan["remote_script_has_pep668_fix"])
                self.assertTrue(plan["remote_script_has_vllm_bf16_overlay"])
                self.assertEqual(plan["gpu_type_id"], "NVIDIA H200")
                self.assertEqual(plan["volume_gb"], 220)


if __name__ == "__main__":
    unittest.main()
