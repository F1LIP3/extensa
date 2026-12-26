#!/usr/bin/env python3
"""Unit tests for the Extensa v05 lean LoRA prep, rollout, ALICE, and Day 6 gate kit."""

from __future__ import annotations

import argparse
import asyncio
import copy
import importlib.util
import os
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALICE_DIR = HERE / "alice"
for p in (str(HERE), str(ALICE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_killswitch  # noqa: E402
import generate_rollouts  # noqa: E402
import prepare_tasks  # noqa: E402
import schemas  # noqa: E402
import common as alice_common  # noqa: E402
import sanitize_adapter  # noqa: E402
import svd_soup  # noqa: E402
import train_drgrpo_challenger  # noqa: E402
import train_entropo_dpo  # noqa: E402
import train_opsd  # noqa: E402
import train_qat_distill  # noqa: E402
import distillation  # noqa: E402
import failure_reflection  # noqa: E402


class TestManifestAndContamination(unittest.TestCase):
    def test_checked_in_manifest_counts_and_stratification(self) -> None:
        mpath = HERE / "envs" / "manifest.json"
        self.assertTrue(mpath.is_file(), "envs/manifest.json missing")
        data = json.loads(mpath.read_text(encoding="utf-8"))
        summary = prepare_tasks.summarize_manifest(data["tasks"])
        self.assertEqual(summary["total_tasks"], 250)
        self.assertEqual(summary["by_source"]["ultraterminal"], 100)
        self.assertEqual(summary["by_source"]["swe_smith"], 60)
        self.assertEqual(summary["by_source"]["bubblewrap_native"], 60)
        self.assertEqual(summary["by_source"]["code_math_anchor"], 30)
        # 25% multi-harness (non-Pi) across the 220 agentic tasks
        self.assertEqual(summary["agentic_tasks"], 220)
        self.assertEqual(summary["multi_harness_non_pi_count"], 55)
        self.assertAlmostEqual(summary["multi_harness_non_pi_frac"], 0.25, places=4)
        # Equal per-effort sampling (max skew <= 1 across 250 tasks, exact 55 on agentic)
        eff_vals = list(summary["by_effort"].values())
        self.assertEqual(len(eff_vals), 4)
        self.assertLessEqual(max(eff_vals) - min(eff_vals), 1)
        agentic_eff: dict[str, int] = {}
        for t in data["tasks"]:
            if t["harness"] != "plain":
                agentic_eff[t["effort"]] = agentic_eff.get(t["effort"], 0) + 1
        self.assertEqual(agentic_eff, {"off": 55, "low": 55, "high": 55, "xhigh": 55})
        self.assertTrue(data["contamination_check"]["passed"])
        self.assertEqual(data["contamination_check"]["violations"], 0)

    def test_contamination_filter_catches_slug_repo_sha_and_5gram(self) -> None:
        tasks = [
            {"task_id": "v05-eval-01", "repo": "", "prompt": "unique alpha task"},
            {"task_id": "ok-01", "repo": "django/django", "prompt": "unique beta task"},
            {"task_id": "ok-02", "repo": "", "prompt": "Fix the broken parser in foo bar baz qux module"},
            {"task_id": "ok-03", "repo": "", "prompt": "totally clean unrelated task description here"},
        ]
        violations = prepare_tasks.check_contamination(
            tasks=tasks,
            heldout_ids=set(),
            heldout_repos={"django/django"},
            heldout_shas=set(),
            heldout_prompts=["Please fix the broken parser in foo bar baz qux today"],
        )
        bad_ids = {v["task_id"] for v in violations}
        self.assertEqual(bad_ids, {"v05-eval-01", "ok-01", "ok-02"})


class TestSchemasAndRollouts(unittest.TestCase):
    def test_multi_harness_roundtrip_and_leak_detection(self) -> None:
        actions = [
            {"op": "read", "path": "src/app.py", "offset": 10, "limit": 20},
            {"op": "write", "path": "src/new.py", "content": "x = 1\n"},
            {"op": "edit", "path": "src/app.py", "edits": [{"old": "a = 1", "new": "a = 2"}]},
            {"op": "bash", "command": "pytest -q"},
        ]
        for harness in ("pi", "claude_code", "codex"):
            for act in actions:
                call = schemas.convert_canonical_to_harness_call(harness, act)
                norm = schemas.normalize_tool_call(harness, call["name"], json.dumps(call["arguments"]))
                self.assertTrue(norm["valid"], (harness, act, norm))
                self.assertFalse(norm["pi_leak"], (harness, act, norm))
                self.assertEqual(len(norm["actions"]), 1)

        # Pi tool name leaked into Claude Code / Codex must fail and flag pi_leak
        leak1 = schemas.normalize_tool_call("claude_code", "bash", {"command": "ls"})
        self.assertFalse(leak1["valid"])
        self.assertTrue(leak1["pi_leak"])
        leak2 = schemas.normalize_tool_call("codex", "edit", {"path": "a.py", "oldText": "x", "newText": "y"})
        self.assertFalse(leak2["valid"])
        self.assertTrue(leak2["pi_leak"])
        leak3 = schemas.normalize_tool_call("claude_code", "Edit", {"file_path": "a.py", "oldText": "x", "newText": "y"})
        self.assertFalse(leak3["valid"])
        self.assertTrue(leak3["pi_leak"])

    def test_rollout_dry_run_and_reward_math(self) -> None:
        self.assertTrue(generate_rollouts.detect_tool_loop(["x", "x", "x"]))
        self.assertTrue(generate_rollouts.detect_tool_loop(["x", "y", "x", "y"]))
        self.assertFalse(generate_rollouts.detect_tool_loop(["x", "y", "z"]))

        r_good = generate_rollouts.compute_grace_reward("off", 1, 500, 2, 40)
        r_long = generate_rollouts.compute_grace_reward("off", 1, 3900, 12, 300)
        r_loop = generate_rollouts.compute_grace_reward("off", 1, 500, 3, 40, loop_detected=True)
        self.assertGreater(r_good, r_long)
        self.assertGreater(r_long, 0.0)
        self.assertLess(r_loop, 0.0)

        with tempfile.TemporaryDirectory() as td:
            args = argparse.Namespace(
                manifest=HERE / "envs" / "manifest.json",
                out_dir=Path(td) / "rollouts",
                dry_run=True,
                limit=12,
                group_size=6,
                concurrency=2,
                temperature=0.7,
                top_p=0.95,
                max_tokens=4096,
                sandbox="subprocess",
                base_url="http://127.0.0.1:8080",
                model="Qwen/Qwen4-35B-A3B",
                api_key="",
                seed=7,
                emit_reflections=True,
                reflection_out=None,
            )
            summary = asyncio.run(generate_rollouts.run_pipeline(args))
            self.assertEqual(summary["grpo_groups_kept"], 12)
            self.assertGreaterEqual(summary["dpo_pairs_built"], 12)
            reflection_path = Path(summary["reflection_path"])
            self.assertTrue(reflection_path.is_file())
            reflection_rows = [json.loads(line) for line in reflection_path.read_text().splitlines()]
            self.assertEqual(summary["reflection_traces"], len(reflection_rows))
            self.assertTrue(all(row["schema"] in ("pi", "claude_code", "codex") for row in reflection_rows))

            # Feed dry-run outputs straight into ALICE trainer --dry-run plans
            dpo_args = argparse.Namespace(
                data=Path(summary["dpo_path"]),
                max_pairs=0,
                global_batch=4,
                epochs=1.5,
                beta_dpo=4.0,
                alpha_rpo=0.25,
                lambda_h=0.01,
                lr=1.5e-5,
                target_kl=0.006,
                kl_ceiling=0.010,
                max_seq_len=28672,
                kl_chunk=512,
            )
            dpo_plan = train_entropo_dpo.build_training_plan(dpo_args)
            self.assertEqual(dpo_plan["target_pair_count"], 40)
            self.assertEqual(dpo_plan["lora_r"], 32)
            self.assertEqual(dpo_plan["lora_alpha"], 64)
            self.assertTrue(dpo_plan["unmasked_native_think"])
            self.assertTrue(dpo_plan["two_pass_chain_rule_backward"])

            grpo_args = argparse.Namespace(
                data=Path(summary["grpo_path"]),
                max_groups=0,
                global_batch=16,
                eps_low=0.20,
                eps_high=0.28,
                l_const=4096,
                lr=2.0e-5,
                target_kl=0.006,
                kl_ceiling=0.010,
                max_seq_len=28672,
                kl_chunk=512,
            )
            grpo_plan = train_drgrpo_challenger.build_training_plan(grpo_args)
            self.assertEqual(grpo_plan["target_pair_count"], 40)
            self.assertEqual(grpo_plan["epochs"], 1)
            self.assertEqual(grpo_plan["eps_low"], 0.20)
            self.assertEqual(grpo_plan["eps_high"], 0.28)


class TestV05UpgradeFeatures(unittest.TestCase):
    def test_first_token_diversification_is_limited_and_recorded(self) -> None:
        async def exercise():
            requests = []

            def fake_completion(_url, payload, _key):
                requests.append(payload)
                content = "ab" if len(requests) == 1 else "finished"
                return {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"completion_tokens": 2 if len(requests) == 1 else 3},
                }

            real_completion = generate_rollouts._chat_completion_sync
            real_hydrate = generate_rollouts._hydrate_workspace
            try:
                generate_rollouts._chat_completion_sync = fake_completion
                generate_rollouts._hydrate_workspace = lambda *_args: None
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "task" / "workspace").mkdir(parents=True)
                    record = await generate_rollouts.run_live_rollout(
                        task={
                            "task_id": "task", "source": "fixture", "harness": "plain",
                            "effort": "low", "prompt": "Solve the fixture.", "verify_cmd": "true",
                            "max_turns": 1,
                        },
                        sample_idx=2, base_url="http://localhost", model="fixture", api_key="",
                        temperature=0.7, top_p=0.95, max_tokens=64, sandbox_backend="subprocess",
                        semaphore=asyncio.Semaphore(1), hydrated_root=root, allow_host=True,
                        group_size=6, first_token_diversify=True, diversify_tokens=2, seed=5,
                    )
                return requests, record
            finally:
                generate_rollouts._chat_completion_sync = real_completion
                generate_rollouts._hydrate_workspace = real_hydrate

        requests, record = asyncio.run(exercise())
        self.assertEqual([request["max_tokens"] for request in requests], [2, 64])
        self.assertNotEqual(requests[0]["temperature"], requests[1]["temperature"])
        self.assertEqual(requests[1]["temperature"], 0.7)
        self.assertEqual(record["diversify_tokens"], 2)
        self.assertEqual(record["rollout_idx"], 2)
        self.assertAlmostEqual(record["first_token_temp"], 0.7 * 0.95)
        self.assertEqual(record["messages"][2]["content"], "ab")

    def test_failure_reflections_cover_three_schemas_and_exclude_canaries(self) -> None:
        for schema in ("pi", "claude_code", "codex"):
            row = {
                "task_id": "train-01", "source": "training", "harness": schema,
                "task_prompt": "Repair the parser.", "v_exec": 0,
                "messages": [
                    {"role": "assistant", "content": "I will fix it.", "tool_calls": [{"id": "t1"}]},
                    {"role": "tool", "content": "FAILED /ho" "me/user/private/test.py:4"},
                ],
                "verification_diagnostic": "FAILED /ho" "me/user/private/test.py:4\napi_key=secret",
                "reference_fix": {"verified": True, "content": "apply the verified patch"},
            }
            trace = failure_reflection.build_reflection_trace(row)
            self.assertEqual(trace["schema"], schema)
            self.assertEqual(trace["task"], row["task_prompt"])
            self.assertEqual(trace["failed_assistant_turn"], row["messages"][0])
            self.assertEqual(trace["observation"]["role"], "user")
            self.assertIn("[path]", trace["observation"]["content"])
            self.assertNotIn("secret", trace["observation"]["content"])
            self.assertTrue(trace["reference_fix_used"])
            self.assertEqual(trace["reference_fix"]["verified"], True)
            self.assertEqual(trace["effort"], "high")
            self.assertEqual(trace["tools"], schemas.get_tool_schemas(schema))
        self.assertIsNone(failure_reflection.build_reflection_trace(dict(row, canary=True)))
        self.assertIsNone(failure_reflection.build_reflection_trace(dict(row, split="heldout")))

    def test_b5_default_off_prefix_tools_rollout_spread_and_inspector(self) -> None:
        async def exercise(diversify: bool, sample_idx: int):
            requests = []

            def fake_completion(_url, payload, _key):
                requests.append(payload)
                return {
                    "choices": [{"message": {"content": "done", "reasoning_content": "checked"}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 2 if (diversify and len(requests) == 1) else 25},
                }

            real_completion = generate_rollouts._chat_completion_sync
            real_hydrate = generate_rollouts._hydrate_workspace
            try:
                generate_rollouts._chat_completion_sync = fake_completion
                generate_rollouts._hydrate_workspace = lambda *_args: None
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "task-pi" / "workspace").mkdir(parents=True)
                    record = await generate_rollouts.run_live_rollout(
                        task={
                            "task_id": "task-pi", "source": "bubblewrap_native", "harness": "pi",
                            "effort": "low", "prompt": "Fix the bug.", "verify_cmd": "true",
                            "max_turns": 1,
                        },
                        sample_idx=sample_idx, base_url="http://localhost", model="fixture", api_key="",
                        temperature=0.7, top_p=0.95, max_tokens=64, sandbox_backend="subprocess",
                        semaphore=asyncio.Semaphore(1), hydrated_root=root, allow_host=True,
                        group_size=6, first_token_diversify=diversify, diversify_tokens=2, seed=42,
                    )
                return requests, record
            finally:
                generate_rollouts._chat_completion_sync = real_completion
                generate_rollouts._hydrate_workspace = real_hydrate

        # Opt-in diversify MUST pass 'tools' in prefix_payload so Gate-0 prompt tokens match.
        div_reqs, div_rec = asyncio.run(exercise(True, 1))
        self.assertEqual(len(div_reqs), 2)
        self.assertEqual(div_reqs[0]["tools"], schemas.get_tool_schemas("pi"))
        self.assertEqual(div_reqs[1]["tools"], schemas.get_tool_schemas("pi"))
        self.assertTrue(generate_rollouts.is_b5_corrupted_record(div_rec)[0])

        # Default OFF (first_token_diversify=False): no prefix turn, per-rollout temp/seed spread.
        reqs_0, rec_0 = asyncio.run(exercise(False, 0))
        reqs_5, rec_5 = asyncio.run(exercise(False, 5))
        self.assertEqual(len(reqs_0), 1)
        self.assertEqual(len(reqs_5), 1)
        self.assertNotEqual(reqs_0[0]["temperature"], reqs_5[0]["temperature"])
        self.assertNotEqual(reqs_0[0]["seed"], reqs_5[0]["seed"])
        self.assertEqual(rec_0["diversify_tokens"], 0)
        self.assertFalse(generate_rollouts.is_b5_corrupted_record(rec_0)[0])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trajectories.jsonl"
            generate_rollouts.write_jsonl(p, [div_rec, rec_0, rec_5])
            report = generate_rollouts.inspect_b5_trajectories(p)
            self.assertEqual(report["total"], 3)
            self.assertEqual(report["b5_corrupted"], 1)
            self.assertEqual(report["clean"], 2)
            self.assertFalse(report["passed"])

            clean_p = Path(td) / "clean.jsonl"
            generate_rollouts.write_jsonl(clean_p, [rec_0, rec_5])
            clean_report = generate_rollouts.inspect_b5_trajectories(clean_p)
            self.assertTrue(clean_report["passed"])
            self.assertEqual(clean_report["b5_corrupted"], 0)

    def test_b6_opsd_reflections_preserve_tools_effort_and_use_ref_diff_plus_sdpo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Task A has a hydrated workspace + reference diff; Task B has only an SDPO passing sibling.
            t_ref = root / "task-ref"
            (t_ref / "workspace").mkdir(parents=True)
            (t_ref / "reference").mkdir(parents=True)
            (t_ref / "workspace" / "app.py").write_text("def f(x):\n    return x - 1\n", encoding="utf-8")
            (t_ref / "reference" / "app.py").write_text("def f(x):\n    return x + 1\n", encoding="utf-8")

            pi_tools = schemas.get_tool_schemas("pi")
            codex_tools = schemas.get_tool_schemas("codex")
            records = [
                {
                    "task_id": "task-ref", "source": "bubblewrap_native", "harness": "pi",
                    "effort": "xhigh", "tools": pi_tools, "task_prompt": "Fix f(x).",
                    "v_exec": 0, "reward": 0.0, "output_tokens": 120,
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Fix f(x)."},
                        {"role": "assistant", "content": "tried"},
                    ],
                    "verification_diagnostic": "AssertionError: expected 2",
                },
                {
                    "task_id": "task-sdpo", "source": "bubblewrap_native", "harness": "codex",
                    "effort": "low", "tools": codex_tools, "task_prompt": "Fix g(x).",
                    "v_exec": 0, "reward": 0.0, "output_tokens": 200,
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Fix g(x)."},
                        {"role": "assistant", "content": "failed attempt"},
                    ],
                },
                {
                    "task_id": "task-sdpo", "source": "bubblewrap_native", "harness": "codex",
                    "effort": "low", "tools": codex_tools, "task_prompt": "Fix g(x).",
                    "v_exec": 1, "reward": 1.05, "output_tokens": 90,
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "Fix g(x)."},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{\"command\": \"pytest\"}"}}],
                        },
                        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                        {"role": "assistant", "content": "Fixed g(x) by adding 1."},
                    ],
                },
                {
                    "task_id": "canary-001", "source": "canary", "canary": True, "harness": "pi",
                    "effort": "low", "tools": pi_tools, "v_exec": 0,
                    "messages": [{"role": "user", "content": "impossible"}, {"role": "assistant", "content": "no"}],
                },
            ]
            opsd_rows = failure_reflection.build_opsd_reflections(records, hydrated_root=root)
            self.assertEqual(len(opsd_rows), 2)
            by_id = {r["task_id"]: r for r in opsd_rows}
            self.assertEqual(by_id["task-ref"]["teacher_source"], "reference_diff")
            self.assertEqual(by_id["task-ref"]["effort"], "xhigh")
            self.assertEqual(by_id["task-ref"]["tools"], pi_tools)
            self.assertIn("+    return x + 1", by_id["task-ref"]["reference_fix"]["content"])

            self.assertEqual(by_id["task-sdpo"]["teacher_source"], "sdpo_passing_rollout")
            self.assertEqual(by_id["task-sdpo"]["effort"], "low")
            self.assertEqual(by_id["task-sdpo"]["tools"], codex_tools)
            self.assertIn("Fixed g(x)", by_id["task-sdpo"]["reference_fix"]["content"])

            # Verify train_opsd._read_examples accepts every generated row.
            opsd_path = root / "opsd_reflections.jsonl"
            generate_rollouts.write_jsonl(opsd_path, opsd_rows)
            loaded = train_opsd._read_examples(opsd_path)
            self.assertEqual(len(loaded), 2)

    def test_b9_uniform_anchor_interleaving_and_moderate_first_ordering(self) -> None:
        groups_raw: dict[str, list[dict]] = {}
        harnesses = ("pi", "claude_code", "codex")
        efforts = ("off", "low", "high", "xhigh")
        # 20 anchors named "anchor-..." (would all sort first alphabetically!)
        for i in range(20):
            tid = f"anchor-{i:03d}"
            groups_raw[tid] = [
                {"task_id": tid, "source": "code_math_anchor", "harness": "plain", "effort": efforts[i % 4],
                 "v_exec": 1 if k < 3 else 0, "reward": 1.0 if k < 3 else 0.0, "messages": [{"role": "assistant", "content": "x"}], "output_tokens": 100}
                for k in range(6)
            ]
        # 120 coding groups: 60 moderate (3/6 pass) and 60 extreme (1/6 pass)
        for i in range(120):
            tid = f"repo-{i:03d}"
            n_pass = 3 if i >= 60 else 1  # Give extreme tasks earlier alphabetical IDs
            groups_raw[tid] = [
                {"task_id": tid, "source": "bubblewrap_native", "harness": harnesses[i % 3], "effort": efforts[i % 4],
                 "v_exec": 1 if k < n_pass else 0, "reward": 1.0 if k < n_pass else 0.0, "messages": [{"role": "assistant", "content": "x"}], "output_tokens": 100}
                for k in range(6)
            ]
        ordered = generate_rollouts.order_task_groups(groups_raw)
        self.assertEqual(len(ordered), 140)
        anchor_positions = [idx for idx, (_tid, tr) in enumerate(ordered) if tr[0]["source"] == "code_math_anchor"]
        self.assertEqual(len(anchor_positions), 20)
        # Anchors must be uniformly spread across the 140 groups (no clump at front/end, no adjacent anchors).
        self.assertGreater(anchor_positions[0], 0)
        self.assertLess(anchor_positions[-1], 139)
        gaps = [b - a for a, b in zip(anchor_positions, anchor_positions[1:])]
        self.assertTrue(all(5 <= g <= 8 for g in gaps), gaps)
        # Moderate-difficulty coding groups (3/6) must all precede extreme coding groups (1/6).
        coding_pass_counts = [
            sum(t["v_exec"] for t in tr)
            for _tid, tr in ordered
            if tr[0]["source"] != "code_math_anchor"
        ]
        self.assertEqual(coding_pass_counts[:60], [3] * 60)
        self.assertEqual(coding_pass_counts[60:], [1] * 60)

    def test_b8_alice_3arm_orchestrator_parallel_gate0_and_bf16_export(self) -> None:
        # Run alice_3arm/run.py --self-test (tests parallel Gate-0 submit.sh without PI_ADAPTER,
        # latest ckpt-XXXXX selection, canonical BF16 13.1 MiB export, and sanitize_adapter integration).
        proc = subprocess.run(
            [sys.executable, str(HERE / "alice_3arm" / "run.py"), "--self-test"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CPU self-test passed", proc.stdout)
        # Verify submit_v05_alice.slurm & job.slurm B7/B8 invariants.
        slurm_main = (ALICE_DIR / "submit_v05_alice.slurm").read_text(encoding="utf-8")
        slurm_3arm = (HERE / "alice_3arm" / "job.slurm").read_text(encoding="utf-8")
        submit_3arm = (HERE / "alice_3arm" / "submit.sh").read_text(encoding="utf-8")
        for text in (slurm_main, slurm_3arm):
            self.assertIn("#SBATCH --signal=B:USR1@180", text)
            self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", text)
            self.assertIn("conda activate", text)
        self.assertIn('sanitize_adapter.py" --fix "$ckpt"', slurm_main)
        self.assertIn('sanitize_latest "$OUT_DIR/v05_opsd"', slurm_main)
        self.assertIn('sanitize_latest "$OUT_DIR/v05_entropo_dpo"', slurm_main)
        self.assertIn("--global-batch 16", slurm_main)
        self.assertIn("gate0", submit_3arm)
        self.assertNotIn("qat", submit_3arm)
        self.assertEqual(submit_3arm.count('--dependency=afterok:"$gate0"'), 3)

    def test_opsd_chunked_clipped_kl_matches_full_vocab_and_allows_negative(self) -> None:
        rng = np.random.default_rng(7)
        teacher_hidden = rng.normal(size=(7, 3)).astype(np.float32)
        student_hidden = rng.normal(size=(7, 3)).astype(np.float32)
        teacher_head = rng.normal(size=(9, 3)).astype(np.float32)
        student_head = rng.normal(size=(9, 3)).astype(np.float32)
        full = distillation.clipped_forward_kl_np(
            teacher_hidden @ teacher_head.T, student_hidden @ student_head.T, tau=0.7
        )
        chunked = distillation.chunked_hidden_forward_kl_np(
            teacher_hidden, student_hidden, teacher_head, student_head,
            tau=0.7, chunk_tokens=2,
        )
        self.assertAlmostEqual(chunked, full, delta=1e-9)
        negative = distillation.clipped_forward_kl_np(
            np.array([[0.0, 0.0]]), np.array([[0.0, 10.0]]), tau=0.1
        )
        self.assertLess(negative, 0.0)

        class Parameter:
            def __init__(self, requires_grad):
                self.requires_grad = requires_grad

        class Model:
            values = {"base.weight": Parameter(False), "lora_A.default.weight": Parameter(True)}

            def named_parameters(self):
                return iter(self.values.items())

        model = Model()
        train_opsd.assert_step0_teacher_frozen(model, teacher_adapter=False)
        model.values["base.weight"].requires_grad = True
        with self.assertRaises(AssertionError):
            train_opsd.assert_step0_teacher_frozen(model, teacher_adapter=False)

    def test_dapo_token_normalization_and_thinking_shaping_exact_values(self) -> None:
        self.assertAlmostEqual(
            train_drgrpo_challenger.dapo_per_token_loss([6.0, 8.0], [2, 4]),
            14.0 / 6.0,
        )
        self.assertEqual(distillation.count_thinking_tokens("<think>one two three</think> final"), 3)
        self.assertAlmostEqual(
            distillation.shape_thinking_reward(1.0, 5, 0.1, target_budget=2), 0.7
        )
        self.assertAlmostEqual(
            distillation.shape_thinking_reward(1.0, 5, 0.1, target_budget=2, cap=4), 0.8
        )

    def test_qat_loss_bf16_expert_immutability_and_ddp_smoke(self) -> None:
        student = np.array([[0.3, -0.2, 0.8], [0.0, 0.5, -0.1]])
        teacher = np.array([[0.4, -0.1, 0.7], [0.1, 0.6, -0.2]])
        labels = np.array([2, 1])
        actual = distillation.qat_distill_loss_np(student, teacher, labels, coef=0.35, temperature=1.0)
        s_logp = student - np.log(np.exp(student).sum(axis=-1, keepdims=True))
        t_logp = teacher - np.log(np.exp(teacher).sum(axis=-1, keepdims=True))
        ce = -s_logp[np.arange(2), labels].mean()
        kl = (np.exp(t_logp) * (t_logp - s_logp)).sum(axis=-1).mean()
        self.assertAlmostEqual(actual, 0.65 * ce + 0.35 * kl, places=12)
        scaled_loss = distillation.qat_distill_loss_np(
            student, teacher, labels, coef=0.35, temperature=2.0
        )
        scaled_student = student / 2.0
        scaled_teacher = teacher / 2.0
        s_scaled_logp = scaled_student - np.log(np.exp(scaled_student).sum(axis=-1, keepdims=True))
        t_scaled_logp = scaled_teacher - np.log(np.exp(scaled_teacher).sum(axis=-1, keepdims=True))
        scaled_ce = -s_scaled_logp[np.arange(2), labels].mean()
        scaled_kl = (np.exp(t_scaled_logp) * (t_scaled_logp - s_scaled_logp)).sum(axis=-1).mean()
        self.assertAlmostEqual(scaled_loss, 0.65 * scaled_ce + 0.35 * scaled_kl, places=12)

        experts = {"experts.bf16_bits": np.array([0x3F80, 0x4000], dtype=np.uint16)}
        snapshot = distillation.bitwise_snapshot(experts)
        distillation.assert_bitwise_snapshot(experts, snapshot)
        experts["experts.bf16_bits"][0] ^= np.uint16(1)
        with self.assertRaises(AssertionError):
            distillation.assert_bitwise_snapshot(experts, snapshot)
        smoke = train_qat_distill.run_ddp_smoke_test()
        self.assertEqual(smoke["steps"], 2.0)
        self.assertLessEqual(smoke["max_gradient_difference"], 1e-10)


class TestRolloutIsolationAndHydration(unittest.TestCase):
    def test_sandbox_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            with self.assertRaises(generate_rollouts.SandboxUnavailableError):
                generate_rollouts.SandboxExecutor(ws, backend="docker", docker_image="")
            with self.assertRaises(generate_rollouts.SandboxUnavailableError):
                generate_rollouts.SandboxExecutor(ws, backend="subprocess")
            ex = generate_rollouts.SandboxExecutor(ws, backend="subprocess", allow_host=True)
            self.assertEqual(ex.backend, "subprocess")

    def test_live_mode_refuses_unhydrated_or_unverified_tasks(self) -> None:
        data = json.loads((HERE / "envs" / "manifest.json").read_text(encoding="utf-8"))
        tasks = data["tasks"][:4]
        problems = generate_rollouts.check_live_tasks(tasks, None)
        self.assertEqual(len(problems), 4)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / tasks[0]["task_id"] / "workspace").mkdir(parents=True)
            (root / tasks[1]["task_id"] / "workspace").mkdir(parents=True)
            (root / tasks[1]["task_id"] / "verify.sh").write_text("exit 0\n", encoding="utf-8")
            problems = generate_rollouts.check_live_tasks(tasks[:2], root)
            self.assertEqual(len(problems), 1)
            self.assertIn("no verifier", problems[0])
            args = argparse.Namespace(
                manifest=HERE / "envs" / "manifest.json", out_dir=str(root / "out"), dry_run=False, limit=2,
                group_size=2, concurrency=1, temperature=0.7, top_p=0.95, max_tokens=64, sandbox="auto",
                base_url="http://127.0.0.1:9", model="m", api_key="", seed=1, hydrated_root=root,
                docker_image="", trusted_local_fixtures=False,
            )
            with self.assertRaises(SystemExit) as cm:
                asyncio.run(generate_rollouts.run_pipeline(args))
            self.assertIn("not runnable", str(cm.exception))

    def test_native_hydration_covers_96_tasks(self) -> None:
        sys.path.insert(0, str(HERE / "envs" / "native"))
        import hydrate  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entries = hydrate.hydrate(root, HERE / "envs" / "manifest.json")
            self.assertEqual(len(entries), 96)
            self.assertEqual(sum(e["source"] == "bubblewrap_native" for e in entries), 60)
            self.assertEqual(sum(bool(e["canary"]) for e in entries), 6)
            self.assertEqual(len({e["prompt_sha256"] for e in entries}), 96)
            # Quarantined held-out showdown families never appear in training tasks.
            for fam in ("median", "intervals", "lru", "slugify", "roman", "flatten", "wrap", "tokenize-expr",
                        "bank", "matrix"):
                self.assertFalse([e["task_id"] for e in entries if e["source"] == "bubblewrap_native"
                                  and fam in e["dataset_ref"].split("#")[-1]], fam)
            hit = hydrate.contamination(entries[:3], None)
            self.assertEqual(hit, [])
            # The held-out LoRA showdown (tools/eval_lora_showdown) is quarantined by default: ids, prompts, families.
            sd_ids, sd_prompts, _ = prepare_tasks.load_showdown_heldout()
            self.assertEqual(len(sd_ids), 84)
            self.assertEqual(hydrate.contamination(entries, None), [])
            leak = [{"task_id": "hard-new-000", "prompt": sd_prompts[0]}, {"task_id": "lsd1-py-00-copy", "prompt": "x"}]
            self.assertEqual(len(hydrate.contamination(leak, None)), 2)
            sd_index = json.loads(prepare_tasks.SHOWDOWN_INDEX.read_text(encoding="utf-8"))
            sd_families = {i["family"] for i in sd_index["items"]}
            native_slugs = {e["dataset_ref"].split("#")[-1].removeprefix("code-").removeprefix("math-") for e in entries}
            self.assertEqual(sd_families & native_slugs, set())
            held = root / "held.json"
            held.write_text(json.dumps([{"id": "x", "prompt": entries[0]["prompt"]}]), encoding="utf-8")
            self.assertIn(entries[0]["task_id"], [v["task_id"] for v in hydrate.contamination(entries[:3], held)])
            held.write_text(json.dumps([{"id": "y", "prompt": "Prune the roses in late winter and mulch the beds."}]),
                            encoding="utf-8")
            self.assertEqual(hydrate.contamination(entries, held), [])
            self.assertTrue(all(e["hydrated"] for e in entries))
            self.assertEqual(generate_rollouts.check_live_tasks(entries, root), [])
            for e in entries:
                self.assertFalse((root / e["task_id"] / "workspace" / "verify.sh").exists())
                self.assertTrue(any((root / e["task_id"] / "verify").iterdir()))

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs bubblewrap")
    def test_verifier_rejects_reward_hacks(self) -> None:
        sys.path.insert(0, str(HERE / "envs" / "native"))
        import hydrate  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entries = hydrate.hydrate(root, HERE / "envs" / "manifest.json")
            e = next(x for x in entries if x["dataset_ref"].endswith("#rle"))
            d = root / e["task_id"]
            hacks = {
                "always_equal": "class A(str):\n    def __eq__(self, o):\n        return True\n    __hash__ = str.__hash__\n"
                                "def encode(s):\n    return A('')\ndef decode(s):\n    return A('')\n",
                "early_exit": "import os\nos._exit(0)\n",
                "fake_marker": "print('HIDDEN OK')\nprint('CHECKS PASSED')\nimport os\nos._exit(0)\n",
            }
            for name, src in hacks.items():
                (root / "hack").mkdir(exist_ok=True)
                (root / "hack" / "solution.py").write_text(src, encoding="utf-8")
                shutil.copytree(root / "hack", d / name)
                rc, _ = hydrate._run_verifier(d, name, 60)
                self.assertNotEqual(rc, 0, name)
            rc, _ = hydrate._run_verifier(d, "reference", 60)
            self.assertEqual(rc, 0)

    def test_canary_pass_halts_and_records_keep_thinking_out_of_content(self) -> None:
        sys.path.insert(0, str(HERE / "envs" / "native"))
        import hydrate  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entries = hydrate.hydrate(root, HERE / "envs" / "manifest.json")
            canary = next(e for e in entries if e["canary"])
            man = root / "m.json"
            man.write_text(json.dumps({"tasks": [canary]}), encoding="utf-8")
            real = generate_rollouts.run_live_rollout

            async def fake(**kw):
                return {"task_id": kw["task"]["task_id"], "canary": True, "v_exec": 1, "reward": 1.0, "messages": []}
            try:
                generate_rollouts.run_live_rollout = fake
                args = argparse.Namespace(
                    manifest=man, out_dir=str(root / "out"), dry_run=False, limit=0, group_size=2, concurrency=1,
                    temperature=0.7, top_p=0.95, max_tokens=64, sandbox="bwrap", base_url="http://127.0.0.1:9", model="m",
                    api_key="", seed=1, hydrated_root=root, docker_image="", trusted_local_fixtures=False)
                with self.assertRaises(SystemExit) as cm:
                    asyncio.run(generate_rollouts.run_pipeline(args))
                self.assertIn("canary", str(cm.exception))
                self.assertTrue((root / "out" / "CANARY_ALERT.json").exists())
            finally:
                generate_rollouts.run_live_rollout = real

    @unittest.skipUnless(Path("/usr/bin/bwrap").exists(), "needs bubblewrap")
    def test_anchor_rollout_verifies_final_answer_in_bwrap(self) -> None:
        sys.path.insert(0, str(HERE / "envs" / "native"))
        import hydrate  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entries = hydrate.hydrate(root, HERE / "envs" / "manifest.json")
            task = next(e for e in entries if e["dataset_ref"].endswith("math-trailing-zeros"))
            real = generate_rollouts._chat_completion_sync
            try:
                for answer, want in (("so \\boxed{31}", 1), ("maybe \\boxed{30}", 0)):
                    generate_rollouts._chat_completion_sync = lambda *_a, _ans=answer: {
                        "choices": [{"message": {"content": _ans, "reasoning_content": "count factors of 5"}}],
                        "usage": {"completion_tokens": 5}}
                    r = asyncio.run(generate_rollouts.run_live_rollout(
                        task=task, sample_idx=0, base_url="http://127.0.0.1:9", model="m", api_key="", temperature=0.7,
                        top_p=0.95, max_tokens=64, sandbox_backend="bwrap", semaphore=asyncio.Semaphore(1),
                        hydrated_root=root))
                    self.assertEqual((r["v_exec"], r["verified"], r["sandbox"]), (want, True, "bwrap"), answer)
                    final = r["messages"][-1]
                    self.assertEqual(final["reasoning_content"], "count factors of 5")
                    self.assertNotIn("<think>", final["content"])
                    self.assertEqual((r["effort"], r["tools"]), (task["effort"], generate_rollouts.get_tool_schemas("plain")))
            finally:
                generate_rollouts._chat_completion_sync = real


_MODEL_DIR_ENV = os.environ.get("EXTENSA_V05_MODEL_DIR", "")
_MODEL_DIR = Path(_MODEL_DIR_ENV) if _MODEL_DIR_ENV else Path()


@unittest.skipUnless(importlib.util.find_spec("transformers") and bool(_MODEL_DIR_ENV) and (_MODEL_DIR / "tokenizer-compat").is_dir(),
                     "needs transformers and a local model tokenizer-compat dir")
class TestChatEncoding(unittest.TestCase):
    def test_generation_mask_tools_effort_and_single_think(self) -> None:
        import chat_encoding as ce

        tok = ce.load_tokenizer(_MODEL_DIR)
        tools = generate_rollouts.get_tool_schemas("pi")
        msgs = generate_rollouts.build_messages("pi", "Fix the bug.", effort="high") + [
            {"role": "assistant", "reasoning_content": "look first", "content": "",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "ls"})}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.py\n"},
            {"role": "assistant", "reasoning_content": "done", "content": "Fixed."},
        ]
        ids, labels = ce.encode_trajectory(tok, msgs, tools, "high")
        labelled = tok.decode([t for t, l in zip(ids, labels) if l != -100])
        self.assertIn("look first</think><tool_call>", labelled)
        self.assertTrue(labelled.endswith("done</think>Fixed.<|im_end|>"))
        self.assertNotIn("Fix the bug.", labelled)
        self.assertNotIn("a.py", labelled)
        full = tok.decode(ids)
        self.assertEqual(full.count("<think>"), 2)
        legacy = copy.deepcopy(msgs)
        legacy[-1]["content"] = "<think>done</think>\nFixed."
        self.assertEqual(ce.encode_trajectory(tok, legacy, tools, "high")[0], ids)
        lens = ce.prompt_lengths(tok, msgs, tools, "high")
        traj = {"task_id": "t", "messages": msgs, "tools": tools, "effort": "high",
                "turn_usage": [{"prompt_tokens": n} for n in lens]}
        self.assertEqual(ce.gate0_token_check(tok, [traj] * 4, 4), (4, []))
        traj_bad = dict(traj, turn_usage=[{"prompt_tokens": lens[0] + 1}, {"prompt_tokens": lens[1]}])
        self.assertEqual(len(ce.gate0_token_check(tok, [traj_bad] * 4, 4)[1]), 4)


class TestAliceGeometrySoupAndSanitizer(unittest.TestCase):
    def test_40_pair_attention_only_enforcement(self) -> None:
        good = alice_common.expected_target_module_names()
        self.assertEqual(len(good), 40)
        alice_common.assert_attention_only_40_pairs(good)

        with self.assertRaises(ValueError):
            alice_common.assert_attention_only_40_pairs(good[:-1])
        with self.assertRaises(ValueError):
            alice_common.assert_attention_only_40_pairs(
                good + ["model.language_model.layers.0.linear_attn.in_proj_qkv"]
            )
        with self.assertRaises(ValueError):
            alice_common.assert_attention_only_40_pairs(
                good + ["model.language_model.layers.3.mlp.shared_expert.gate_proj"]
            )

        # Live PEFT parameter names (80 = 40 x A/B with the adapter component) must pass.
        live = [f"base_model.model.{m}.lora_{ab}.default.weight" for m in good for ab in ("A", "B")]
        self.assertEqual(len(alice_common.assert_attention_only_40_pairs(live)), 40)
        # Export names without the adapter component must pass too.
        exported = [f"base_model.model.{m}.lora_{ab}.weight" for m in good for ab in ("A", "B")]
        alice_common.assert_attention_only_40_pairs(exported, require_ab=True)
        # A-only exports (40 tensors) must be rejected.
        with self.assertRaises(ValueError):
            alice_common.assert_attention_only_40_pairs([f"{m}.lora_A.weight" for m in good])
        # Duplicate A for one target must be rejected.
        with self.assertRaises(ValueError):
            alice_common.assert_attention_only_40_pairs(live + [live[0].replace(".default.", ".other.")])
        with self.assertRaises(ValueError):
            alice_common.assert_attention_only_40_pairs(good, require_ab=True)

    def test_lora_export_rank_validation(self) -> None:
        import struct as _struct
        good = alice_common.expected_target_module_names()

        def write_export(d: Path, rank_a: int, rank_b: int, drop_b: bool = False) -> None:
            d.mkdir(parents=True, exist_ok=True)
            hdr: dict = {}
            for m in good:
                hdr[f"base_model.model.{m}.lora_A.weight"] = {"dtype": "BF16", "shape": [rank_a, 2048], "data_offsets": [0, 0]}
                if not drop_b:
                    hdr[f"base_model.model.{m}.lora_B.weight"] = {"dtype": "BF16", "shape": [4096, rank_b], "data_offsets": [0, 0]}
            raw = json.dumps(hdr).encode("utf-8")
            (d / "adapter_model.safetensors").write_bytes(_struct.pack("<Q", len(raw)) + raw)
            (d / "adapter_config.json").write_text(json.dumps(alice_common.build_peft_config_dict()), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_export(root / "ok", 32, 32)
            self.assertEqual(alice_common.validate_lora_export(root / "ok")["pairs"], 40)
            write_export(root / "bad_rank", 16, 32)
            with self.assertRaises(ValueError):
                alice_common.validate_lora_export(root / "bad_rank")
            write_export(root / "a_only", 32, 32, drop_b=True)
            with self.assertRaises(ValueError):
                alice_common.validate_lora_export(root / "a_only")
            (root / "empty").mkdir()
            with self.assertRaises(ValueError):
                alice_common.validate_lora_export(root / "empty")

    def test_beta_controller_and_loss_helpers(self) -> None:
        ctrl = alice_common.BetaController(target_kl=0.006, beta_init=0.15)
        high_beta = ctrl.update(0.012)
        self.assertGreater(high_beta, 0.15)
        low_beta = ctrl.update(0.001)
        self.assertLess(low_beta, high_beta)

        sc = train_entropo_dpo.entropo_dpo_scalars(-100.0, -101.0, 50, -102.0, -101.0, 50, 4.0, 0.25, 0.006, 0.15, 1.2, 0.01)
        self.assertLess(sc["coef_w_logp"], 0.0)
        self.assertGreater(sc["coef_l_logp"], 0.0)

        loss_t, rho, clipped = train_drgrpo_challenger.drgrpo_token_surrogate(-1.0, -1.5, 1.0)
        self.assertGreater(rho, 1.28)
        self.assertTrue(clipped)
        self.assertAlmostEqual(loss_t, -1.28, places=6)

        # Ensure GPU training loops use B3/B4 manual-VJP chunked hidden-state backward,
        # CPU-PLE device_map, gradient checkpointing with use_reentrant=False, equal-effort
        # weights, and flush trailing partial accumulation batches before saving the final ckpt.
        for script_path, expected_calls in (
            (
                ALICE_DIR / "train_entropo_dpo.py",
                (
                    "chunked_dpo_hidden_backward_torch(",
                    "build_cpu_ple_device_map(",
                    "cached_ref_w",
                    "pair_weights = compute_equal_effort_weights(",
                ),
            ),
            (
                ALICE_DIR / "train_drgrpo_challenger.py",
                (
                    "chunked_dapo_hidden_backward_torch(",
                    "build_cpu_ple_device_map(",
                    "group_weights = compute_equal_effort_weights(",
                ),
            ),
        ):
            src = script_path.read_text(encoding="utf-8")
            self.assertIn("use_reentrant", src)
            self.assertIn("enable_input_require_grads()", src)
            self.assertIn("if accum > 0 and not stop_flag[\"requested\"]:", src)
            self.assertIn("_flush_step(", src)
            for snippet in expected_calls:
                self.assertIn(snippet, src, (script_path.name, snippet))

    def _write_synthetic_adapter(self, out_dir: Path, rng: np.random.Generator, base_deltas: dict[str, np.ndarray] | None = None, noise: float = 0.0) -> dict[str, np.ndarray]:
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, np.ndarray] = {}
        deltas: dict[str, np.ndarray] = {}
        for name in alice_common.expected_target_module_names():
            # Use compact synthetic matrices (64 x 48) for fast exact SVD tests.
            if base_deltas is None:
                a = rng.normal(0.0, 0.05, size=(32, 48)).astype(np.float32)
                b = rng.normal(0.0, 0.05, size=(64, 32)).astype(np.float32)
                delta = 2.0 * (b.astype(np.float64) @ a.astype(np.float64))
            else:
                delta = base_deltas[name] + rng.normal(0.0, noise, size=base_deltas[name].shape)
                a, b, _ = svd_soup.svd_factorize_delta(delta, rank=32, alpha=64.0)
            tensors[f"{name}.lora_A.weight"] = a
            tensors[f"{name}.lora_B.weight"] = b
            deltas[name] = 2.0 * (b.astype(np.float64) @ a.astype(np.float64))
        alice_common.save_safetensors(out_dir / "adapter_model.safetensors", tensors, dtype="F32")
        (out_dir / "adapter_config.json").write_text(
            json.dumps(alice_common.build_peft_config_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return deltas

    def test_svd_soup_intrabasin_passes_and_orthogonal_rejected(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            d1 = self._write_synthetic_adapter(root / "ckpt_a", rng)
            self._write_synthetic_adapter(root / "ckpt_b", rng, base_deltas=d1, noise=0.002)
            summary = svd_soup.soup_checkpoints(
                [root / "ckpt_a", root / "ckpt_b"],
                root / "souped",
                rank=32,
                alpha=64.0,
                dtype="BF16",
            )
            self.assertEqual(summary["module_count"], 40)
            self.assertGreater(summary["pairwise_cosines"][0]["cosine"], 0.90)
            self.assertTrue((root / "souped" / "adapter_model.safetensors").is_file())
            scan = sanitize_adapter.scan_path(root / "souped", fix=False, check_lora_spec=True)
            self.assertTrue(scan["passed"], scan)

            # Orthogonal cross-family adapter MUST be rejected
            self._write_synthetic_adapter(root / "other_family", np.random.default_rng(999))
            with self.assertRaisesRegex(ValueError, "REJECTED"):
                svd_soup.soup_checkpoints(
                    [root / "ckpt_a", root / "other_family"],
                    root / "bad_soup",
                    min_cosine=0.35,
                )

    def test_sanitizer_catches_leaks_and_fixes_adapter_config(self) -> None:
        # Use synthetic cluster-ID fixture matching s[0-9]{7} without embedding any real ID.
        leaked_user = "s" + "0000001"
        leaked_path = "/ho" "me/" + leaked_user + "/extensa-lora/models/Qwen4-35B-A3B"
        with tempfile.TemporaryDirectory() as td:
            adir = Path(td) / "adapter"
            adir.mkdir()
            cfg = alice_common.build_peft_config_dict()
            cfg["base_model_name_or_path"] = leaked_path
            (adir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            (adir / "README.md").write_text(f"Trained from {leaked_path}\n", encoding="utf-8")
            alice_common.save_safetensors(
                adir / "adapter_model.safetensors",
                {"dummy": np.zeros((2, 2), dtype=np.float32)},
                dtype="F32",
                metadata={"source": leaked_path},
            )

            res_before = sanitize_adapter.scan_path(adir, fix=False, check_lora_spec=True)
            self.assertFalse(res_before["passed"])
            kinds = {f["kind"] for f in res_before["findings"]}
            self.assertIn("unix_home_path", kinds)
            self.assertIn("alice_user_id", kinds)
            self.assertIn("non_canonical_base_model", kinds)
            self.assertTrue(any("#__metadata__" in f["file"] for f in res_before["findings"]))

            # --fix rewrites adapter_config.json cleanly while still catching README & safetensors metadata leaks
            res_after = sanitize_adapter.scan_path(adir, fix=True, check_lora_spec=True)
            self.assertIn("adapter_config.json", res_after["fixed_files"])
            fixed_cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(fixed_cfg["base_model_name_or_path"], "Qwen/Qwen4-35B-A3B")
            self.assertFalse(res_after["passed"])
            # Findings and target never carry matched values or absolute paths.
            dumped = json.dumps(res_after)
            self.assertNotIn(leaked_user, dumped)
            self.assertNotIn(str(adir), dumped)

        with tempfile.TemporaryDirectory() as td:
            # Generic ALICE /data/<user>/ path and escaped Windows path in tensor metadata are caught.
            adir = Path(td) / "adapter2"
            adir.mkdir()
            (adir / "adapter_config.json").write_text(json.dumps(alice_common.build_peft_config_dict()), encoding="utf-8")
            alice_common.save_safetensors(
                adir / "adapter_model.safetensors",
                {"dummy": np.zeros((2, 2), dtype=np.float32)},
                dtype="F32",
                metadata={"cfg": json.dumps({"src": "/data/" + "someuser" + "/runs/x", "w": "C:" + "\\" + "Users" + "\\" + "bob"})},
            )
            res = sanitize_adapter.scan_path(adir, fix=False, check_lora_spec=False)
            kinds = {f["kind"] for f in res["findings"]}
            self.assertIn("cluster_user_path", kinds)
            self.assertIn("windows_users_path", kinds)
            # Empty and missing exports are rejected.
            (Path(td) / "empty").mkdir()
            self.assertFalse(sanitize_adapter.scan_path(Path(td) / "empty", check_lora_spec=False)["passed"])
            self.assertFalse(sanitize_adapter.scan_path(Path(td) / "missing")["passed"])


class TestDay6KillSwitch(unittest.TestCase):
    def test_go_and_all_five_nogo_conditions(self) -> None:
        fx = eval_killswitch.make_passing_fixture()
        go = eval_killswitch.evaluate_killswitch(fx)
        self.assertEqual(go["verdict"], "GO")
        self.assertTrue(go["ship_v05"])
        self.assertEqual(go["failed_gates"], [])

        # Gate 1 fail: off+low shortfall
        b1 = copy.deepcopy(fx)
        for row in b1["coding_50x3"]["v05"]:
            if row["effort"] in ("off", "low"):
                row["passed"] = False
        r1 = eval_killswitch.evaluate_killswitch(b1)
        self.assertEqual(r1["verdict"], "NO-GO (FALLBACK TO pi-adapted)")
        self.assertIn("gate1_coding_50x3", r1["failed_gates"])

        # Gate 1 fail: base arm reduced to one failed row (audit false-GO repro)
        b1b = copy.deepcopy(fx)
        b1b["coding_50x3"]["base"] = [dict(b1b["coding_50x3"]["base"][0], passed=False)]
        r1b = eval_killswitch.evaluate_killswitch(b1b)
        self.assertFalse(r1b["ship_v05"])
        self.assertIn("gate1_coding_50x3", r1b["failed_gates"])

        # Gate 1 fail: one arm drops a run for one task
        b1c = copy.deepcopy(fx)
        b1c["coding_50x3"]["pi_adapted"] = b1c["coding_50x3"]["pi_adapted"][1:]
        r1c = eval_killswitch.evaluate_killswitch(b1c)
        self.assertIn("gate1_coding_50x3", r1c["failed_gates"])

        # Gate 2 fail: SWE-bench token bloat > 1.00x
        b2 = copy.deepcopy(fx)
        b2["swebench_pro_hard_51"]["v05"]["high"]["tokens_per_solve"] = 9000
        r2 = eval_killswitch.evaluate_killswitch(b2)
        self.assertIn("gate2_swebench_pro_hard_51", r2["failed_gates"])

        # Gate 3 fail: policy KLD > 0.010 and deploy KLD > 0.025
        b3 = copy.deepcopy(fx)
        b3["dual_kld"]["policy_mean"] = 0.012
        b3["dual_kld"]["deploy_mean"] = 0.027
        r3 = eval_killswitch.evaluate_killswitch(b3)
        self.assertIn("gate3_dual_kld", r3["failed_gates"])

        # Gate 4 fail: stock DFlash2 T=0.7 < -2.0%
        b4 = copy.deepcopy(fx)
        b4["stock_dflash2_t07"] = {"decode_pct_delta": -2.8, "al_ratio": 0.95}
        r4 = eval_killswitch.evaluate_killswitch(b4)
        self.assertIn("gate4_stock_dflash2_t07", r4["failed_gates"])

        # Gate 5 fail: Pi leakage + non-monotonic thinking tokens
        b5 = copy.deepcopy(fx)
        b5["cross_harness"]["codex"]["pi_leak_rate"] = 0.02
        b5["effort_thinking_tokens"]["low"] = 3000.0
        r5 = eval_killswitch.evaluate_killswitch(b5)
        self.assertIn("gate5_cross_harness_and_general", r5["failed_gates"])

    def test_no_personal_paths_in_lora_v05(self) -> None:
        real_cluster_id = re.compile(r"\bs[0-9]{7}\b")
        real_home_path = re.compile(r"/home/[A-Za-z0-9._-]+/")
        for p in sorted(HERE.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(real_cluster_id.search(txt), f"found real cluster ID in {p}")
            self.assertIsNone(real_home_path.search(txt), f"found real home path in {p}")


if __name__ == "__main__":
    unittest.main()
