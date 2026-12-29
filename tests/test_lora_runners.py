#!/usr/bin/env python3
"""Unit tests for collect_flash422b_sft.py and runpod_h200_runner.py guardrails ($0 offline)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LORA_TRAIN_DIR = ROOT / "tools" / "lora_train"
if str(LORA_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(LORA_TRAIN_DIR))

import build_sft_mix  # noqa: E402
import collect_flash422b_sft as collector  # noqa: E402
import runpod_h200_runner as runner  # noqa: E402


class TestCollectFlash422bSft(unittest.TestCase):
    def test_spend_tracker_hard_cap_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_spend_") as td:
            p = Path(td) / "spend.json"
            st = collector.SpendTracker(max_usd=5.00, input_usd_per_m=0.21, output_usd_per_m=0.60, reserve_usd=0.05)
            self.assertTrue(st.can_issue_request())
            # 10M input ($2.10) + 4M output ($2.40) = $4.50 -> still allowed
            st.record_usage(10_000_000, 4_000_000)
            self.assertAlmostEqual(st.spent_usd, 4.50, places=6)
            self.assertTrue(st.can_issue_request())
            st.save(p)

            loaded = collector.SpendTracker.from_file(p)
            self.assertAlmostEqual(loaded.spent_usd, 4.50, places=6)
            # +1M output ($0.60) -> $5.10 >= $5.00 -> MUST stop
            loaded.record_usage(0, 1_000_000)
            self.assertFalse(loaded.can_issue_request())
            self.assertEqual(loaded.remaining_usd, 0.0)

    def test_anti_cheat_malformed_tool_call_and_think_cap(self) -> None:
        # 1. Clean solve passes bwrap/subprocess verifier and build_sft_mix filter.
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

        # 2. Excessive thinking (>3500 tok/turn) is rejected.
        def bloat_chat(messages, tools):
            res = clean_chat(messages, tools)
            res["usage"]["reasoning_tokens"] = 4200
            return res

        rec_bloat = collector.collect_single_task(task, chat_fn=bloat_chat, spend=spend, task_bank_root=None, sandbox="subprocess")
        self.assertTrue(rec_bloat["verified_pass"])
        self.assertFalse(rec_bloat["accepted_for_sft"])
        self.assertIn("flash_think_bloat", rec_bloat["filter_reason"])

        # 3. Malformed tool call JSON is never echoed into history and marks schema_errors > 0.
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
        # History must contain zero malformed tool_calls.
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


class TestRunpodH200Runner(unittest.TestCase):
    def test_budget_guard_clamps_timeout_and_blocks_low_balance(self) -> None:
        # Healthy balance ($60.00) and $0 spent -> full 75m allowed at $5.29/hr ($6.6125).
        d1 = runner.evaluate_budget_guard(
            live_balance_usd=60.0,
            cumulative_spent_usd=0.0,
            max_usd=35.0,
            requested_minutes=75,
            rate_usd_per_hr=5.29,
        )
        self.assertTrue(d1.allowed)
        self.assertEqual(d1.effective_max_minutes, 75)
        self.assertAlmostEqual(d1.estimated_run_usd, 6.6125, places=4)

        # Remaining cap $3.00 -> clamps 75m down to floor(3.00 / 5.29 * 60) = 34m!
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

        # Balance drained to $2.10 (only $0.10 above $2 buffer) -> REFUSED.
        d3 = runner.evaluate_budget_guard(
            live_balance_usd=2.10,
            cumulative_spent_usd=0.0,
            max_usd=35.0,
            requested_minutes=20,
            rate_usd_per_hr=5.29,
        )
        self.assertFalse(d3.allowed)
        self.assertIn("insufficient budget/balance", d3.reason)

        # Cumulative spend already at cap -> REFUSED.
        d4 = runner.evaluate_budget_guard(
            live_balance_usd=60.0,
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

            # Attempting to terminate a foreign pod when nothing is owned MUST raise.
            with self.assertRaises(runner.PodIsolationError):
                runner.terminate_owned_pod("fake-key", guard, "foreign-pod-999")

            guard.register_owned_pod("owned-h200-001", {"mode": "smoke"})

            # Attempting to overwrite or terminate a foreign pod MUST raise without calling GraphQL.
            calls: list[str] = []

            def spy_gql(_key, query, variables=None):
                calls.append(f"{query}:{variables}")
                return {"pod": None}

            with self.assertRaises(runner.PodIsolationError):
                runner.terminate_owned_pod("fake-key", guard, "foreign-pod-999", gql_fn=spy_gql)
            self.assertEqual(calls, [])

            with self.assertRaises(runner.PodIsolationError):
                guard.register_owned_pod("another-pod-002", {"mode": "sft"})

            # Terminating the owned pod succeeds and clears state file.
            runner.terminate_owned_pod("fake-key", guard, "owned-h200-001", gql_fn=spy_gql, sleep_s=0.0)
            self.assertEqual(len(calls), 2)  # terminate mutation + verify query
            self.assertIsNone(guard.read_owned_pod_id())

    def test_spend_ledger_accumulates_and_cli_dry_run_modes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_ledger_") as td:
            ledger_p = Path(td) / "ledger.json"
            state_p = Path(td) / "owned.json"
            runner.record_run_spend(
                ledger_p,
                pod_id="owned-1",
                mode="smoke",
                round_id=None,
                elapsed_s=600.0,  # 10 min @ $5.29/hr = $0.881667
                rate_usd_per_hr=5.29,
                status="ok",
            )
            data = runner.read_spend_ledger(ledger_p)
            self.assertAlmostEqual(data["cumulative_spent_usd"], 5.29 / 6.0, places=5)

            for extra in (
                ["--mode", "smoke"],
                ["--mode", "sft"],
                ["--mode", "rlvr", "--round", "2"],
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
                self.assertEqual(plan["gpu_type_id"], "NVIDIA H200")


if __name__ == "__main__":
    unittest.main()
