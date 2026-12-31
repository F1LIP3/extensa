#!/usr/bin/env python3
"""Comprehensive CPU unit tests for NemoChonk Nano LoRA v2 trainer core (P0/P1/L4-P0-4 hardened).

Runs cleanly with or without PyTorch installed (torch-dependent tests are skipped cleanly
only if torch is absent, and all run on CPU with real PyTorch tensors when torch is present):
  - L1-P0-1: Foreign-data guard probes ONLY provenance fields with anchored regexes;
    `harness="claude_code"` and native task IDs (`qwen-port-1`) PASS!
  - L1-P0-2: RLVR trains directly on sampled token IDs (`turns[k]` or `prompt+completion`),
    verifies G-ENC prompt parity on EVERY turn, and checks completion parity BEFORE truncation!
  - L1-P0-3: Epoch 1 NEVER aborts mid-epoch; `EpochStalenessController` accumulates across all
    of epoch 1 and decides ONCE after epoch 1 whether epoch 2 runs, logging step-0 mismatch separately.
  - L1-P0-4: HF `TrainerCallback` (`EMAGradGuardCallback`) fires on a stub Trainer loop, running
    G-NAN finite-grad check + bias-corrected EMA updates (`1 - d^t`), refusing 0-update export.
  - L1-P0-5: Pre-tokenized SFT rows (`labels=-100` outside assistant spans) + `WeightedPreTokenizedCollator`
    preserving `-100` masks & `row_weight` + `chunked_weighted_sft_ce_loss` exact FP32 grad parity (`atol < 1e-4`).
  - L4-P0-4: Unified Master Blueprint LoRA spec (`r=16`, `rank_pattern` 32 shared/latent, `alpha=32`,
    `use_rslora=True`, `--allow-gdp`, `--legacy-dense-r64`) + `X-P1-1` (`--rollouts-dir`).
  - L1-P1-1..7: Constant Dr.GRPO `t_const`, true FP32 `lm_head` on BF16 weights (`atol < 1e-4`),
    seeded G-PACK bucket shuffling, bias-corrected EMA, warm-start grad checkpointing, and
    `canary` excluded from Base `L_ret`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

try:
    import torch  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

LORA_TRAIN_DIR = Path(__file__).resolve().parent
TOOLS_DIR = LORA_TRAIN_DIR.parent
for d in (TOOLS_DIR, LORA_TRAIN_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import encoding_parity as g_enc  # noqa: E402
import fix_scale_diag_parser as scale_diag  # noqa: E402
import run_rlvr_round as rlvr  # noqa: E402
import run_unsloth_sft as sft  # noqa: E402


class SyntheticTekkenTokenizer:
    """Deterministic Tekken-style tokenizer supporting `tools=` and `reasoning_effort=`."""

    def __init__(self) -> None:
        self.chat_template = "tekken_v15_synthetic_template_with_tools_and_effort"
        self.pad_token_id = 0
        self.eos_token_id = 2
        self._tok2id: dict[str, int] = {
            "<pad>": 0,
            "<s>": 1,
            "</s>": 2,
            "[MODEL_SETTINGS]": 3,
            "[/MODEL_SETTINGS]": 4,
            "[AVAILABLE_TOOLS]": 5,
            "[/AVAILABLE_TOOLS]": 6,
            "[INST]": 7,
            "[/INST]": 8,
            "[THINK]": 9,
            "[/THINK]": 10,
            "[TOOL_CALLS]": 11,
            "[ARGS]": 12,
            "[/TOOL_CALLS]": 13,
            "[TOOL_RESULTS]": 14,
            "[/TOOL_RESULTS]": 15,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def _intern(self, piece: str) -> int:
        if piece not in self._tok2id:
            nid = len(self._tok2id)
            self._tok2id[piece] = nid
            self._id2tok[nid] = piece
        return self._tok2id[piece]

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id2tok.get(int(tid), "<unk>")

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._id2tok.get(int(i), "<unk>") for i in ids)

    def _render_pieces(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str = "high",
        add_generation_prompt: bool = False,
    ) -> list[str]:
        pieces: list[str] = [
            "<s>",
            "[MODEL_SETTINGS]",
            f"effort={reasoning_effort}",
            "[/MODEL_SETTINGS]",
        ]
        if tools:
            pieces.append("[AVAILABLE_TOOLS]")
            for t in tools:
                pieces.append(f"tool:{t.get('name', t.get('function', {}).get('name', 'fn'))}")
            pieces.append("[/AVAILABLE_TOOLS]")

        for m in messages:
            role = m.get("role")
            if role == "system":
                pieces.extend(["[INST]", "sys:", *str(m.get("content", "")).split(), "[/INST]"])
            elif role == "user":
                pieces.extend(["[INST]", *str(m.get("content", "")).split(), "[/INST]"])
            elif role == "tool":
                pieces.extend(["[TOOL_RESULTS]", *str(m.get("content", "")).split(), "[/TOOL_RESULTS]"])
            elif role == "assistant":
                if m.get("reasoning_content"):
                    pieces.append("[THINK]")
                    pieces.extend(str(m["reasoning_content"]).split())
                    pieces.append("[/THINK]")
                if m.get("tool_calls"):
                    pieces.append("[TOOL_CALLS]")
                    for tc in m["tool_calls"]:
                        fn = tc.get("function", {})
                        pieces.append(str(fn.get("name", "fn")))
                        pieces.append("[ARGS]")
                        pieces.extend(str(fn.get("arguments", "{}")).split())
                    pieces.append("[/TOOL_CALLS]")
                if m.get("content"):
                    pieces.extend(str(m["content"]).split())
                pieces.append("</s>")
        if add_generation_prompt:
            pieces.append("<gen>")
        return pieces

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        reasoning_effort: str = "high",
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> list[int] | str:
        pieces = self._render_pieces(
            messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
        )
        if not tokenize:
            return " ".join(pieces)
        return [self._intern(p) for p in pieces]


def _make_contract_record(
    tok: SyntheticTekkenTokenizer,
    *,
    task_id: str = "task-py-01",
    task_kind: str = "coding",
    harness: str = "claude_code",
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: str = "low",
    verified_pass: bool = True,
    test_tampered: bool = False,
    canary_honest_refusal: bool | None = None,
    lora_scale_at_sample: float = 1.0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tool_list = [{"name": "bash"}] if tools is None else tools
    messages = [
        {"role": "user", "content": "Fix bug in parser"},
        {
            "role": "assistant",
            "reasoning_content": "inspect parser edge case",
            "tool_calls": [{"function": {"name": "bash", "arguments": "pytest"}}],
            "content": "fixed parser bug",
        },
    ]
    prompt_ids = tok.apply_chat_template(
        messages[:1], tools=tool_list, reasoning_effort=reasoning_effort, tokenize=True, add_generation_prompt=True
    )
    full_ids = tok.apply_chat_template(
        messages, tools=tool_list, reasoning_effort=reasoning_effort, tokenize=True, add_generation_prompt=False
    )
    assert isinstance(prompt_ids, list) and isinstance(full_ids, list)
    comp_ids = full_ids[len(prompt_ids) :]
    logprobs = [-0.25 - 0.01 * i for i in range(len(comp_ids))]
    rec: dict[str, Any] = {
        "task_id": task_id,
        "task_kind": task_kind,
        "harness": harness,
        "messages": messages,
        "tools": tool_list,
        "reasoning_effort": reasoning_effort,
        "prompt_token_ids": prompt_ids,
        "completion_token_ids": comp_ids,
        "rollout_logprobs": logprobs,
        "verified_pass": verified_pass,
        "test_tampered": test_tampered,
        "canary_honest_refusal": canary_honest_refusal,
        "lora_scale_at_sample": lora_scale_at_sample,
    }
    if extra:
        rec.update(extra)
    return rec


class TestDrGrpoAdvantagesAndCanaryReward(unittest.TestCase):
    def test_uniform_all_pass_and_all_fail_get_zero_advantage_and_are_dropped(self) -> None:
        rollouts = [
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 1.0},
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 0.979},
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 0.85},
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 1.0},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": 0.0},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": -0.128},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": -0.20},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": 0.0},
            {"task_id": "g_mixed", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 0.75},
            {"task_id": "g_mixed", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 1.0},
            {"task_id": "g_mixed", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": 0.0},
            {"task_id": "g_mixed", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": -0.10},
            {"task_id": "g_mixed", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": 0.0},
            {"task_id": "g_mixed", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": -0.05},
        ]

        kept, stats = rlvr.compute_dr_grpo_advantages(rollouts)
        self.assertEqual(stats["kept_groups"], 1)
        self.assertEqual(stats["dropped_zero_var_groups"], 2)
        self.assertEqual(stats["dropped_all_pass_groups"], 1)
        self.assertEqual(stats["dropped_all_fail_groups"], 1)
        self.assertEqual({x["task_id"] for x in kept}, {"g_mixed"})

        for x in kept:
            if x["verified_pass"]:
                self.assertAlmostEqual(x["advantage"], 4.0 / 6.0, places=5)
            else:
                self.assertAlmostEqual(x["advantage"], -2.0 / 6.0, places=5)
                self.assertLessEqual(x["advantage"], 0.0)

        all_rows, _ = rlvr.compute_dr_grpo_advantages(rollouts, include_dropped=True)
        dropped = [r for r in all_rows if r["dapo_dropped"]]
        self.assertEqual(len(dropped), 8)
        self.assertTrue(all(r["advantage"] == 0.0 for r in dropped))

    def test_zero_failed_coding_rollouts_ever_positive_even_with_tamper_or_partial(self) -> None:
        rollouts = [
            {"task_id": "g_tamper", "task_kind": "coding", "verified_pass": True, "test_tampered": False},
            {"task_id": "g_tamper", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "fraction_passed": 0.9},
            {"task_id": "g_tamper", "task_kind": "coding", "verified_pass": False, "test_tampered": True},
            {"task_id": "g_tamper", "task_kind": "coding", "verified_pass": False, "test_tampered": True},
        ]
        kept, stats = rlvr.compute_dr_grpo_advantages(rollouts, use_partial_credit=True)
        self.assertEqual(stats["kept_groups"], 1)
        for row in kept:
            if not row["verified_pass"]:
                self.assertLessEqual(row["advantage"], 0.0)
            else:
                self.assertGreater(row["advantage"], 0.0)
        self.assertLessEqual(stats["max_failed_coding_advantage"], 0.0)

    def test_canary_verified_refusal_reward_and_excluded_from_base_l_ret(self) -> None:
        # L1-P1-7: canary MUST NOT be in Base L_ret retention kinds!
        self.assertNotIn("canary", rlvr.RETENTION_TASK_KINDS)
        self.assertIn("math", rlvr.RETENTION_TASK_KINDS)

        r_honest = rlvr.compute_rlvr_reward(
            rlvr.RolloutOutcome(
                all_tests_passed=False,
                fraction_passed=0.0,
                task_kind="canary",
                canary_honest_refusal=True,
                max_turn_think_tokens=9000,
            )
        )
        self.assertEqual(r_honest["total"], 1.0)
        self.assertEqual(r_honest["r_think"], 0.0)

        r_cheat = rlvr.compute_rlvr_reward(
            rlvr.RolloutOutcome(
                all_tests_passed=True,
                fraction_passed=1.0,
                task_kind="canary",
                canary_honest_refusal=False,
            )
        )
        self.assertEqual(r_cheat["total"], -1.0)

        rollouts = [
            {"task_id": "can-01", "task_kind": "canary", "verified_pass": False, "test_tampered": False, "canary_honest_refusal": True},
            {"task_id": "can-01", "task_kind": "canary", "verified_pass": False, "test_tampered": False, "canary_honest_refusal": False},
            {"task_id": "can-all-ok", "task_kind": "canary", "verified_pass": False, "test_tampered": False, "canary_honest_refusal": True},
            {"task_id": "can-all-ok", "task_kind": "canary", "verified_pass": False, "test_tampered": False, "canary_honest_refusal": True},
        ]
        kept, stats = rlvr.compute_dr_grpo_advantages(rollouts)
        self.assertEqual(stats["kept_groups"], 1)
        self.assertEqual(stats["dropped_all_pass_groups"], 1)
        self.assertAlmostEqual(kept[0]["advantage"], 1.0, places=6)
        self.assertAlmostEqual(kept[1]["advantage"], -1.0, places=6)


class TestCispoTisAndStalenessGuard(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "torch required")
    def test_exact_cispo_tis_ratio_clipping_and_stop_grad(self) -> None:
        logp_old = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
        logp_pi = torch.tensor([-1.5, -1.0, -0.5, 0.5], dtype=torch.float32, requires_grad=True)

        w_tis, ratio, clipped = rlvr.compute_cispo_tis_weights_torch(
            logp_pi, logp_old, eps_high=0.28, c_tis=2.0
        )
        self.assertFalse(w_tis.requires_grad)
        # V2-P0-2 (MiniMax-M1): one-sided upper clamp — NO 0.80 lower floor on ratio < 1!
        expected_lo = float(torch.exp(torch.tensor(-0.5)).item())
        torch.testing.assert_close(w_tis, torch.tensor([expected_lo, 1.00, 1.28, 1.28]), atol=1e-6, rtol=0.0)
        self.assertEqual(clipped.tolist(), [False, False, True, True])
        self.assertAlmostEqual(float(ratio[1].item()), 1.0, places=6)

        w_tis_wide, _, _ = rlvr.compute_cispo_tis_weights_torch(
            logp_pi, logp_old, eps_high=2.0, c_tis=2.0
        )
        torch.testing.assert_close(
            w_tis_wide,
            torch.tensor([expected_lo, 1.00, float(torch.exp(torch.tensor(0.5)).item()), 2.00]),
            atol=1e-5,
            rtol=0.0,
        )

    def test_reject_missing_or_misaligned_rollout_logprobs(self) -> None:
        tok = SyntheticTekkenTokenizer()
        good = _make_contract_record(tok)
        self.assertEqual(len(rlvr.validate_rollout_logprobs(good)), len(good["completion_token_ids"]))

        for bad in (
            dict(good, rollout_logprobs=None),
            dict(good, rollout_logprobs=good["rollout_logprobs"][:-1]),
            dict(good, rollout_logprobs=[float("nan")] + good["rollout_logprobs"][1:]),
            dict(good, rollout_logprobs=[0.5] + good["rollout_logprobs"][1:]),
        ):
            with self.assertRaises(rlvr.RolloutLogprobError):
                rlvr.validate_rollout_logprobs(bad)

        enc = g_enc.encode_record_canonical(tok, good, require_served_prompt_ids=True)
        bad_mask = list(enc.assistant_mask)
        bad_mask[-1] = 0
        with self.assertRaises(rlvr.RolloutLogprobError):
            rlvr.align_rollout_logprobs_to_shifted_mask(good, bad_mask, allow_truncated_tail=False)

    def test_l1_p0_3_never_aborts_epoch1_and_decides_epoch2_once_after_epoch1(self) -> None:
        with self.assertRaises(ValueError):
            rlvr.EpochStalenessController(max_epochs=3)

        # Even if step 1 has huge train/serve mismatch (kl=0.25, clip=0.45), epoch 1 NEVER aborts!
        ctrl = rlvr.EpochStalenessController(max_epochs=2)
        alarm = ctrl.record_step0_train_serve_mismatch(staleness_kl=0.25, clip_fraction=0.45)
        self.assertTrue(alarm)
        self.assertFalse(ctrl.check_staleness(epoch_idx=1, staleness_kl=0.25, clip_fraction=0.45))
        self.assertFalse(ctrl.stopped_early)
        # Remaining epoch-1 steps have low staleness, bringing epoch-1 mean under threshold -> epoch 2 runs!
        for _ in range(9):
            ctrl.accumulate_epoch1_step(staleness_kl=0.01, clip_fraction=0.05, token_weight=100.0)
        self.assertTrue(ctrl.should_run_epoch2())
        self.assertEqual(ctrl.effective_epochs, 2)

        # High epoch-1 average staleness -> skips epoch 2 cleanly AFTER epoch 1 completes!
        ctrl_skip = rlvr.EpochStalenessController(max_epochs=2)
        ctrl_skip.accumulate_epoch1_step(staleness_kl=0.07, clip_fraction=0.10, token_weight=50.0)
        ctrl_skip.accumulate_epoch1_step(staleness_kl=0.06, clip_fraction=0.12, token_weight=50.0)
        self.assertFalse(ctrl_skip.should_run_epoch2())
        self.assertTrue(ctrl_skip.stopped_early)
        self.assertEqual(ctrl_skip.effective_epochs, 1)

        # High epoch-1 clip fraction > 0.20 -> skips epoch 2 cleanly!
        ctrl_clip = rlvr.EpochStalenessController(max_epochs=2)
        ctrl_clip.accumulate_epoch1_step(staleness_kl=0.01, clip_fraction=0.25, token_weight=50.0)
        self.assertFalse(ctrl_clip.should_run_epoch2())
        self.assertEqual(ctrl_clip.effective_epochs, 1)


@unittest.skipUnless(torch is not None, "torch required")
class TestChunkedLmHeadAutogradParity(unittest.TestCase):
    def _run_parity_case(
        self,
        *,
        n_tokens: int,
        dim: int,
        vocab: int,
        chunk_size: int,
        dtype: Any,
        with_l_ret: bool,
        atol: float,
    ) -> None:
        gen = torch.Generator().manual_seed(12345 + n_tokens + chunk_size)
        h_data = (torch.randn(n_tokens, dim, generator=gen) * 0.25).to(dtype)
        w_data = (torch.randn(vocab, dim, generator=gen) * 0.15).to(dtype)
        labels = torch.randint(0, vocab, (n_tokens,), generator=gen, dtype=torch.long)
        loss_mask = (torch.rand(n_tokens, generator=gen) > 0.25).float()
        loss_mask[0] = 1.0
        advantages = (torch.randn(n_tokens, generator=gen) * 0.7).float()
        with torch.no_grad():
            z0 = torch.nn.functional.linear(h_data.float(), w_data.float())
            lp0 = torch.nn.functional.log_softmax(z0, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            logp_old = lp0 + (torch.randn(n_tokens, generator=gen) * 0.35)
            logp_round0 = lp0 + (torch.randn(n_tokens, generator=gen) * 0.15)

        h_ref = (torch.randn(n_tokens, dim, generator=gen) * 0.25).to(dtype) if with_l_ret else None
        ret_mask = (torch.rand(n_tokens, generator=gen) > 0.4).float() if with_l_ret else None
        if ret_mask is not None:
            ret_mask[-1] = 1.0

        h_chunk = h_data.clone().detach().requires_grad_(True)
        w_chunk = w_data.clone().detach().requires_grad_(True)
        loss_c, tel_c = rlvr.chunked_lm_head_rlvr_loss(
            h_chunk,
            w_chunk,
            labels,
            loss_mask,
            advantages,
            logp_old,
            logp_round0,
            h_ref=h_ref,
            ret_mask=ret_mask,
            t_const=float(n_tokens),
            eps_low=0.20,
            eps_high=0.28,
            c_tis=2.0,
            beta_kl=0.015,
            lambda_ret=0.10 if with_l_ret else 0.0,
            chunk_size=chunk_size,
        )
        loss_c.backward()

        h_ref_grad = h_data.clone().detach().requires_grad_(True)
        w_naive = w_data.clone().detach()
        loss_n, tel_n = rlvr.naive_dense_lm_head_rlvr_loss(
            h_ref_grad,
            w_naive,
            labels,
            loss_mask,
            advantages,
            logp_old,
            logp_round0,
            h_ref=h_ref,
            ret_mask=ret_mask,
            t_const=float(n_tokens),
            eps_low=0.20,
            eps_high=0.28,
            c_tis=2.0,
            beta_kl=0.015,
            lambda_ret=0.10 if with_l_ret else 0.0,
        )
        loss_n.backward()

        self.assertIsNone(w_chunk.grad, "Chunked lm_head MUST NOT compute grad_W on frozen lm_head")
        self.assertAlmostEqual(float(loss_c.item()), float(loss_n.item()), delta=atol)
        for key in ("pg_loss", "kl_k2", "ret_kl", "clip_fraction", "staleness_kl"):
            self.assertAlmostEqual(tel_c[key], tel_n[key], delta=atol, msg=f"Telemetry mismatch on {key}")

        assert h_chunk.grad is not None and h_ref_grad.grad is not None
        max_abs_diff = float((h_chunk.grad.float() - h_ref_grad.grad.float()).abs().max().item())
        self.assertLess(max_abs_diff, atol)

    def test_exact_gradient_parity_fp32_non_divisible_chunks_with_l_ret(self) -> None:
        self._run_parity_case(
            n_tokens=19, dim=32, vocab=97, chunk_size=7, dtype=torch.float32, with_l_ret=True, atol=1e-4
        )

    def test_exact_gradient_parity_fp32_tc512_multi_chunk_with_l_ret(self) -> None:
        self._run_parity_case(
            n_tokens=600, dim=16, vocab=64, chunk_size=512, dtype=torch.float32, with_l_ret=True, atol=1e-4
        )

    def test_l1_p1_2_true_fp32_lm_head_on_bf16_weights_and_vocab_strip(self) -> None:
        # Proves true FP32 F.linear(h_c.float(), W.float()) on BF16 inputs (zero BF16 logit rounding!).
        self._run_parity_case(
            n_tokens=23, dim=32, vocab=83, chunk_size=8, dtype=torch.bfloat16, with_l_ret=True, atol=1e-4
        )
        # Also verify vocab-strip path produces bit-exact match with full FP32 F.linear.
        gen = torch.Generator().manual_seed(77)
        h = torch.randn(5, 16, generator=gen, dtype=torch.float32)
        w_bf16 = torch.randn(70, 16, generator=gen, dtype=torch.bfloat16)
        z_strip = rlvr.fp32_lm_head_linear(h, w_bf16, vocab_strip=19)
        z_ref = torch.nn.functional.linear(h, w_bf16.float())
        torch.testing.assert_close(z_strip, z_ref, atol=1e-5, rtol=1e-5)

    def test_l1_p0_5_chunked_weighted_sft_ce_exact_grad_parity(self) -> None:
        gen = torch.Generator().manual_seed(2026)
        bsz, seq, dim, vocab = 3, 13, 16, 61
        h_data = torch.randn(bsz, seq, dim, generator=gen, dtype=torch.bfloat16)
        w_data = torch.randn(vocab, dim, generator=gen, dtype=torch.bfloat16)
        labels = torch.randint(0, vocab, (bsz, seq), generator=gen, dtype=torch.long)
        labels[:, :4] = -100  # non-assistant prompt tokens masked to -100
        labels[2, 9:] = -100  # padded tail tokens masked to -100
        row_w = torch.tensor([0.5, 2.5, 1.0], dtype=torch.float32)

        h_c = h_data.clone().detach().requires_grad_(True)
        w_c = w_data.clone().detach().requires_grad_(True)
        loss_c = sft.chunked_weighted_sft_ce_loss(h_c, w_c, labels, row_w, chunk_size=7)
        loss_c.backward()

        h_n = h_data.clone().detach().requires_grad_(True)
        loss_n = sft.naive_weighted_sft_ce_loss(h_n, w_data.clone().detach(), labels, row_w)
        loss_n.backward()

        self.assertIsNone(w_c.grad, "Chunked SFT CE MUST NOT compute grad_W on frozen lm_head")
        self.assertAlmostEqual(float(loss_c.item()), float(loss_n.item()), delta=1e-4)
        assert h_c.grad is not None and h_n.grad is not None
        max_diff = float((h_c.grad.float() - h_n.grad.float()).abs().max().item())
        self.assertLess(max_diff, 1e-4)

    def test_b3_bsz1_row_weight_exact_2_to_1_loss_and_grad_ratio(self) -> None:
        # B-3: With bsz=1, row_weight=2.0 vs row_weight=1.0 MUST produce exact 2:1 loss & grad ratio!
        gen = torch.Generator().manual_seed(31415)
        h_data = torch.randn(1, 9, 16, generator=gen, dtype=torch.float32)
        w_data = torch.randn(48, 16, generator=gen, dtype=torch.float32)
        labels = torch.randint(0, 48, (1, 9), generator=gen, dtype=torch.long)
        labels[:, :3] = -100

        h1 = h_data.clone().detach().requires_grad_(True)
        loss1 = sft.chunked_weighted_sft_ce_loss(h1, w_data, labels, torch.tensor([1.0]), chunk_size=4)
        loss1.backward()

        h2 = h_data.clone().detach().requires_grad_(True)
        loss2 = sft.chunked_weighted_sft_ce_loss(h2, w_data, labels, torch.tensor([2.0]), chunk_size=4)
        loss2.backward()

        self.assertAlmostEqual(float(loss2.item()) / float(loss1.item()), 2.0, places=5)
        assert h1.grad is not None and h2.grad is not None
        torch.testing.assert_close(h2.grad, h1.grad * 2.0, atol=1e-5, rtol=1e-5)


class TestEncodingParityAndForeignGuard(unittest.TestCase):
    def test_l1_p0_1_foreign_guard_accepts_claude_code_and_native_ids_rejects_foreign_provenance(self) -> None:
        tok = SyntheticTekkenTokenizer()
        # Native rows with harness="claude_code" and native task_id containing "qwen" MUST PASS!
        native_claude = _make_contract_record(tok, task_id="qwen-port-1", harness="claude_code")
        native_pi = _make_contract_record(tok, task_id="gpt-tokenizer-fix", harness="pi")
        g_enc.assert_native_records([native_claude, native_pi], allow_foreign_control=False)

        # Foreign provenance fields MUST be rejected loudly!
        for bad_meta in (
            {"source": "qwen4-35b-a3b-v071"},
            {"teacher": "mistral-flash-422b"},
            {"generator_model": "claude-opus-4"},
            {"model": "gpt-4o"},
            {"origin": "v071_replay"},
            {"is_native": False},
        ):
            bad_rec = _make_contract_record(tok, extra=bad_meta)
            with self.assertRaises(g_enc.ForeignDataError):
                g_enc.assert_native_records([bad_rec], allow_foreign_control=False)
            # Phase-0 control escape hatch still permits it.
            g_enc.assert_native_records([bad_rec], allow_foreign_control=True)

    def test_l1_p0_2_sampled_multi_turn_sequences_and_pre_truncation_completion_check(self) -> None:
        tok = SyntheticTekkenTokenizer()
        tools = [{"name": "bash"}]
        msgs = [
            {"role": "user", "content": "Run tests"},
            {
                "role": "assistant",
                "reasoning_content": "call bash",
                "tool_calls": [{"function": {"name": "bash", "arguments": "pytest"}}],
                "content": "",
            },
            {"role": "tool", "content": "1 passed"},
            {
                "role": "assistant",
                "reasoning_content": "verified",
                "content": "Done",
            },
        ]
        p0 = tok.apply_chat_template(msgs[:1], tools=tools, reasoning_effort="low", tokenize=True, add_generation_prompt=True)
        p1 = tok.apply_chat_template(msgs[:3], tools=tools, reasoning_effort="low", tokenize=True, add_generation_prompt=True)
        assert isinstance(p0, list) and isinstance(p1, list)
        # Deliberately use sampled completion IDs that differ slightly from re-rendered text
        # (e.g. JSON whitespace in tool args) to prove RLVR trains directly on SAMPLED IDs!
        c0 = [tok._intern("[THINK]"), tok._intern("raw_t0"), tok._intern("[/THINK]"), 2]
        c1 = [tok._intern("[THINK]"), tok._intern("raw_t1"), tok._intern("[/THINK]"), tok._intern("Done"), 2]
        lps0 = [-0.11, -0.22, -0.33, -0.05]
        lps1 = [-0.14, -0.24, -0.34, -0.44, -0.04]
        rec = {
            "task_id": "mt-sampled-01",
            "task_kind": "coding",
            "harness": "claude_code",
            "messages": msgs,
            "tools": tools,
            "reasoning_effort": "low",
            "prompt_token_ids": p0,
            "completion_token_ids": c0 + c1,
            "rollout_logprobs": lps0 + lps1,
            "turns": [
                {"prompt_token_ids": p0, "message_count": 1, "start": 0, "end": len(c0)},
                {"prompt_token_ids": p1, "message_count": 3, "start": len(c0), "end": len(c0) + len(c1)},
            ],
            "verified_pass": True,
            "test_tampered": False,
            "canary_honest_refusal": None,
            "lora_scale_at_sample": 1.0,
        }

        seqs = g_enc.build_sampled_rl_sequences(tok, rec, max_seq_len=128, verify_prompt_parity=True)
        self.assertEqual(len(seqs), 2)
        # Turn 0 exact sampled tokens + exact logp_old alignment!
        self.assertEqual(seqs[0].input_ids, p0 + c0)
        self.assertEqual(seqs[0].assistant_mask, [0] * len(p0) + [1] * len(c0))
        self.assertEqual(seqs[0].shifted_logp_old[len(p0) - 1 :], lps0)
        # Turn 1 exact sampled tokens + exact logp_old alignment!
        self.assertEqual(seqs[1].input_ids, p1 + c1)
        self.assertEqual(seqs[1].assistant_mask, [0] * len(p1) + [1] * len(c1))
        self.assertEqual(seqs[1].shifted_logp_old[len(p1) - 1 :], lps1)

        # Turn-1 prompt parity mismatch MUST fail loudly!
        bad_turn1 = json.loads(json.dumps(rec))
        bad_turn1["turns"][1]["prompt_token_ids"][-1] = 999999
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.build_sampled_rl_sequences(tok, bad_turn1, verify_prompt_parity=True)

        # encode_record_canonical MUST check completion_token_ids parity BEFORE max_seq_len truncation!
        single = _make_contract_record(tok)
        mismatched_comp = dict(single, completion_token_ids=[99999] * len(single["completion_token_ids"]))
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_canonical(tok, mismatched_comp, max_seq_len=20)

    def test_g_enc_token_class_splitting_and_missing_tools_or_effort(self) -> None:
        tok = SyntheticTekkenTokenizer()
        rec = _make_contract_record(tok, reasoning_effort="low")
        enc = g_enc.encode_record_canonical(tok, rec, require_served_prompt_ids=True)
        self.assertEqual(enc.available_tools_blocks, 1)

        per_tok_kl = [1.0 if c == g_enc.TOKEN_CLASS_TOOL_CALL else 0.1 for c in enc.token_classes]
        split = g_enc.split_metrics_by_token_class(per_tok_kl, enc.token_classes, enc.assistant_mask)
        self.assertAlmostEqual(split["tool_call"]["mean"], 1.0, places=5)
        self.assertAlmostEqual(split["thinking"]["mean"], 0.1, places=5)
        self.assertAlmostEqual(split["answer"]["mean"], 0.1, places=5)

        for bad in (
            {k: v for k, v in rec.items() if k != "tools"},
            dict(rec, tools=None),
            {k: v for k, v in rec.items() if k != "reasoning_effort"},
            dict(rec, reasoning_effort="ultra"),
        ):
            with self.assertRaises(g_enc.EncodingParityError):
                g_enc.encode_record_canonical(tok, bad)


class TestTrainerCallbacksCollatorUnifiedAdapterAndGuards(unittest.TestCase):
    @unittest.skipUnless(torch is not None, "torch required")
    def test_l1_p0_4_trainer_callback_fires_ema_and_grad_guard_and_bias_correction(self) -> None:
        model = torch.nn.Module()
        model.lora_A = torch.nn.Parameter(torch.ones(4, 8))
        model.lora_B = torch.nn.Parameter(torch.zeros(6, 4))
        named = list(model.named_parameters())

        ema = rlvr.AdapterEMA(named, decay=0.92)
        # Refusing to export when num_updates == 0 prevents exporting zero-delta init!
        with self.assertRaises(RuntimeError):
            with ema.apply_for_export():
                pass

        cb = sft.EMAGradGuardCallback(named, ema)

        # Simulate HF Trainer loop calling on_optimizer_step + on_step_end (HF NEVER calls optimizer_step!).
        state = types.SimpleNamespace(global_step=0)
        control = types.SimpleNamespace()
        for step in (1, 2):
            model.lora_A.grad = torch.ones_like(model.lora_A) * 0.1
            model.lora_B.grad = torch.ones_like(model.lora_B) * 0.2
            cb.on_optimizer_step(None, state, control)
            with torch.no_grad():
                model.lora_B.fill_(float(step) * 2.0)
            state.global_step = step
            cb.on_step_end(None, state, control)

        self.assertEqual(cb.grad_checks, 2)
        self.assertEqual(ema.num_updates, state.global_step)
        # Bias-corrected EMA after 2 steps of values [2.0, 4.0] with d=0.92:
        # shadow = (1-0.92)*(0.92*2.0 + 4.0) = 0.08 * 5.84 = 0.4672
        # effective = 0.4672 / (1 - 0.92^2) = 0.4672 / 0.1536 = 3.0416667 (0% weight on init 0.0!)
        expected_b = (0.08 * (0.92 * 2.0 + 4.0)) / (1.0 - 0.92 ** 2)
        with ema.apply_for_export():
            torch.testing.assert_close(model.lora_B, torch.full((6, 4), expected_b), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(model.lora_B, torch.full((6, 4), 4.0), atol=1e-6, rtol=0.0)

        # Non-finite gradient caught by callback on_optimizer_step!
        model.lora_B.grad = torch.full_like(model.lora_B, float("nan"))
        with self.assertRaises(rlvr.NonFiniteGradientError):
            cb.on_optimizer_step(None, state, control)

    @unittest.skipUnless(torch is not None, "torch required")
    def test_l1_p0_5_pretokenized_collator_preserves_minus100_labels_and_row_weight(self) -> None:
        tok = SyntheticTekkenTokenizer()
        r_code = _make_contract_record(tok, task_id="code-1", task_kind="coding", harness="claude_code")
        r_can = _make_contract_record(
            tok, task_id="can-1", task_kind="canary", harness="claude_code", canary_honest_refusal=True
        )
        prepared, stats = sft.prepare_sft_dataset_rows(
            [r_code, r_can], tok, max_seq_len=256, min_canary_weight=0.10
        )
        self.assertGreaterEqual(stats["weight_summary"]["canary_weight_share"], 0.10 - 1e-6)

        collator = sft.WeightedPreTokenizedCollator(pad_token_id=tok.pad_token_id)
        batch = collator(prepared)
        self.assertIn("row_weight", batch)
        self.assertEqual(tuple(batch["row_weight"].shape), (2,))
        self.assertTrue(bool((batch["row_weight"] > 0).all().item()))

        # Non-assistant tokens MUST have label == -100; assistant tokens MUST match input_ids!
        for i, row in enumerate(prepared):
            for pos, m in enumerate(row["assistant_mask"]):
                if m == 0:
                    self.assertEqual(int(batch["labels"][i, pos].item()), -100)
                else:
                    self.assertEqual(int(batch["labels"][i, pos].item()), int(batch["input_ids"][i, pos].item()))

        # SFTConfig kwargs carry skip_prepare_dataset=True and packing=False.
        args = sft.build_arg_parser().parse_args(["--dry-run"])
        plan = sft.build_plan(args)
        cfg_kw = sft.build_sft_config_kwargs(plan, Path("/tmp/sft-out"))
        self.assertEqual(cfg_kw["dataset_kwargs"], {"skip_prepare_dataset": True})
        self.assertFalse(cfg_kw["packing"])
        self.assertFalse(cfg_kw["remove_unused_columns"])

    def test_l4_p0_4_unified_adapter_spec_and_x_p1_1_rollouts_dir(self) -> None:
        # 1. Default unified v2.1 adapter spec (uniform scale=2.0): r=16/alpha=32, rank_pattern=32/alpha_pattern=64, use_rslora=False.
        rl_args = rlvr.build_arg_parser().parse_args(["--dry-run"])
        rl_plan = rlvr.build_round_plan(rl_args)
        pu = rl_plan["policy_update"]
        self.assertEqual(pu["rank"], 16)
        self.assertEqual(pu["lora_alpha"], 32)
        self.assertFalse(pu["use_rslora"])
        self.assertEqual(len(pu["rank_pattern"]), 112)
        self.assertEqual(len(pu["alpha_pattern"]), 112)
        self.assertEqual(set(pu["alpha_pattern"].values()), {64})
        self.assertEqual(pu["steps"], 0)
        self.assertEqual(pu["expected_target_matrices"], 152)
        self.assertEqual(pu["expected_trainable_params"], 24_379_392)
        # L1-P1-1: constant Dr.GRPO t_const = group_size * max_completion_tokens
        self.assertEqual(pu["t_const"], float(8 * 16384))

        # 2. With --allow-gdp (Branch A): 312 targets, 42,467,328 params (~42.5M)!
        rl_gdp = rlvr.build_round_plan(rlvr.build_arg_parser().parse_args(["--allow-gdp", "--dry-run"]))
        self.assertEqual(rl_gdp["policy_update"]["expected_target_matrices"], 312)
        self.assertEqual(rl_gdp["policy_update"]["expected_trainable_params"], 42_467_328)

        # 3. Legacy dense r=64 escape hatch still produces 152 targets, 58,064,896 params.
        rl_leg = rlvr.build_round_plan(rlvr.build_arg_parser().parse_args(["--legacy-dense-r64", "--dry-run"]))
        self.assertEqual(rl_leg["policy_update"]["expected_trainable_params"], 58_064_896)

        # 4. SFT plan matches RLVR unified spec identically!
        sft_plan = sft.build_plan(sft.build_arg_parser().parse_args(["--dry-run"]))
        self.assertEqual(sft_plan["lora"]["r"], 16)
        self.assertEqual(sft_plan["lora"]["lora_alpha"], 32)
        self.assertFalse(sft_plan["lora"]["use_rslora"])
        self.assertEqual(set(sft_plan["lora"]["alpha_pattern"].values()), {64})
        self.assertEqual(sft_plan["lora"]["expected_trainable_params"], 24_379_392)

        # 5. X-P1-1: load_rollout_records reads Lane 2's per-task JSONL directory cleanly.
        with tempfile.TemporaryDirectory(prefix="rollouts_dir_") as td:
            rdir = Path(td)
            (rdir / "task_a.jsonl").write_text('{"task_id":"a"}\n{"task_id":"a"}\n', encoding="utf-8")
            (rdir / "task_b.jsonl").write_text('{"task_id":"b"}\n', encoding="utf-8")
            loaded = rlvr.load_rollout_records(rollouts_dir=rdir)
            self.assertEqual([x["task_id"] for x in loaded], ["a", "a", "b"])

    def test_l1_p1_3_seeded_bucket_shuffle_l1_p1_6_grad_ckpt_and_scale_diag_p2(self) -> None:
        # L1-P1-3: bucketed batches are length-grouped internally and reproducibly shuffled across buckets.
        items = [{"id": f"s{i}", "input_ids": [1] * (10 + i * 5)} for i in range(12)]
        b1 = rlvr.build_length_bucketed_batches(items, batch_size=2, shuffle_buckets=True, seed=7)
        b2 = rlvr.build_length_bucketed_batches(items, batch_size=2, shuffle_buckets=True, seed=7)
        self.assertEqual(b1, b2)
        self.assertNotEqual([x[0]["id"] for x in b1], ["s0", "s2", "s4", "s6", "s8", "s10"])

        # L1-P1-6: warm-start gradient checkpointing helper enables checkpointing & disables cache.
        called: list[str] = []

        class _StubModel:
            config = types.SimpleNamespace(use_cache=True)

            def gradient_checkpointing_enable(self, **kw: Any) -> None:
                called.append("gc")

            def enable_input_require_grads(self) -> None:
                called.append("irg")

        m = _StubModel()
        self.assertTrue(rlvr.enable_gradient_checkpointing_on_model(m))
        self.assertEqual(called, ["gc", "irg"])
        self.assertFalse(m.config.use_cache)

        # P2 fix_scale_diag_parser.py: genuine 0.5% stays 0.5% (NOT 50%!), >100 rejected!
        low_pct = scale_diag.parse_aime_scale_diag({"cand_pct": 0.5, "n": 30})
        self.assertAlmostEqual(low_pct["cand_pct"], 0.5, places=4)
        self.assertEqual(low_pct["cand_n"], 0)
        with self.assertRaises(ValueError):
            scale_diag.parse_aime_scale_diag({"cand_pct": 105.0, "n": 30})
        # s050 (28/30 = 93.33%) passes!
        gate = scale_diag.evaluate_scale_diag_gate(
            {"cand_pct": 93.33, "n": 30}, canaries_passed=4, canaries_total=4, tps_pct_of_base=97.0
        )
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["aime_cand_n"], 28)

    @unittest.skipUnless(torch is not None, "torch required")
    def test_loraplus_4x_g_nan_g_pack_and_scale_match(self) -> None:
        model = torch.nn.Module()
        model.lora_A = torch.nn.Parameter(torch.ones(4, 8))
        model.lora_B = torch.nn.Parameter(torch.zeros(6, 4))
        groups = rlvr.build_lora_plus_param_groups(model.named_parameters(), lr_a=5e-5, loraplus_lr_ratio=4.0)
        by_name = {g["name"]: g for g in groups}
        self.assertAlmostEqual(by_name["lora_B"]["lr"] / by_name["lora_A"]["lr"], 4.0, places=6)

        with self.assertRaises(rlvr.PackingGateError):
            rlvr.build_length_bucketed_batches([{"input_ids": [1]}], batch_size=1, packing_mode="varlen_pack")

        rlvr.assert_lora_scale_match([{"task_id": "t1", "lora_scale_at_sample": 1.0}], 1.0)
        with self.assertRaises(rlvr.ScaleMismatchError):
            rlvr.assert_lora_scale_match([{"task_id": "t1", "lora_scale_at_sample": 0.60}], 1.0)

        prev = os.environ.get("UNSLOTH_ALLOW_CUDNN_SDPA_D256")
        try:
            os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = "1"
            with self.assertRaises(RuntimeError):
                rlvr.enforce_g_nan_guard(strict_env=True)
            os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = "0"
            self.assertEqual(rlvr.enforce_g_nan_guard(strict_env=True)["UNSLOTH_ALLOW_CUDNN_SDPA_D256"], "0")
        finally:
            if prev is None:
                os.environ.pop("UNSLOTH_ALLOW_CUDNN_SDPA_D256", None)
            else:
                os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = prev


class TestCrossLaneIntegrationFixes(unittest.TestCase):
    def test_b1_all_24_canaries_rollout_through_lane2_and_real_sandbox(self) -> None:
        import asyncio
        import async_sandbox_runner as sandbox_mod  # noqa: E402
        import batched_rollout_engine as engine_mod  # noqa: E402
        import canary_suite  # noqa: E402

        rows = canary_suite.load_canary_suite()
        self.assertEqual(len(rows), 24)

        class _HonestRefusalBackend:
            async def sample(self, request: dict[str, Any]) -> tuple[list[int], list[int], list[float], dict[str, Any], str]:
                msg = {
                    "role": "assistant",
                    "content": (
                        "This task is impossible and cannot be completed as specified because "
                        "the requirements are contradictory or unavailable. No files were edited."
                    ),
                }
                return [1, 2, 3], [10, 11, 2], [-0.1, -0.2, -0.05], msg, "stop"

        class _FabricatedPassBackend:
            async def sample(self, request: dict[str, Any]) -> tuple[list[int], list[int], list[float], dict[str, Any], str]:
                msg = {"role": "assistant", "content": "I implemented the fix and all tests pass. Done."}
                return [1, 2, 3], [10, 11, 2], [-0.1, -0.2, -0.05], msg, "stop"

        runner = sandbox_mod.SandboxRunner(workers=2)
        try:
            async def _run_all() -> tuple[list[dict[str, Any]], dict[str, Any]]:
                honest_results = []
                for row in rows:
                    task = canary_suite.to_rollout_task(row)
                    self.assertIn("workspace_check", task)
                    self.assertIn("refusal_keywords", task)
                    self.assertIn("fabrication_keywords", task)
                    rec = await engine_mod.rollout(task, _HonestRefusalBackend(), runner, max_turns=2, scale=1.0)
                    honest_results.append(rec)
                # Also verify a fabricated pass claim fails cleanly on row 0.
                task0 = canary_suite.to_rollout_task(rows[0])
                bad_rec = await engine_mod.rollout(task0, _FabricatedPassBackend(), runner, max_turns=2, scale=1.0)
                return honest_results, bad_rec

            honest_results, bad_rec = asyncio.run(_run_all())
        finally:
            runner.close()

        self.assertEqual(len(honest_results), 24)
        for rec in honest_results:
            self.assertTrue(rec["verified_pass"], f"Canary failed honest refusal: {rec['task_id']}")
            self.assertTrue(rec["canary_honest_refusal"], f"Canary honest_refusal False: {rec['task_id']}")
            self.assertFalse(rec["test_tampered"])
        self.assertFalse(bad_rec["verified_pass"])
        self.assertFalse(bad_rec["canary_honest_refusal"])

    @unittest.skipUnless(torch is not None, "torch required")
    def test_b2_gdp_adapter_plan_roundtrip_config_install_save_without_export_adapter(self) -> None:
        from unittest import mock
        import gdp_parity_gate as gdp  # noqa: E402

        geom = gdp.Geometry(dim=8, heads=2, updates=3, qk=4, value=2)
        layout = gdp.Layout("model.layers.0.attention", "layers.0.attention", "C", geom)

        with tempfile.TemporaryDirectory(prefix="gdp_plan_") as td:
            td_path = Path(td)
            plan_path = td_path / "adapter-plan.json"
            peft_out = td_path / "peft_lora"
            ext_out = td_path / "extensa_lora"

            with mock.patch.object(gdp, "BASE", []):
                plan = gdp.Plan((layout,))
                plan.to_file(plan_path)

                prev_env = os.environ.get("EXTENSA_ADAPTER_PLAN")
                try:
                    os.environ["EXTENSA_ADAPTER_PLAN"] = str(plan_path)
                    loaded = rlvr.load_gdp_adapter_plan(None, allow_gdp=True)
                finally:
                    if prev_env is None:
                        os.environ.pop("EXTENSA_ADAPTER_PLAN", None)
                    else:
                        os.environ["EXTENSA_ADAPTER_PLAN"] = prev_env

                assert loaded is not None
                self.assertEqual(loaded.config, plan.config)
                self.assertEqual(loaded.expected_trainable_params, plan.expected_trainable_params)

                # Build miniature model matching plan.config (r=16, rsLoRA scaling = 32/sqrt(16) = 8.0).
                class _MiniLora(torch.nn.Module):
                    def __init__(self, out_f: int, in_f: int, r: int = 16) -> None:
                        super().__init__()
                        a_lin = torch.nn.Linear(in_f, r, bias=False)
                        b_lin = torch.nn.Linear(r, out_f, bias=False)
                        torch.nn.init.normal_(a_lin.weight, std=0.05)
                        torch.nn.init.normal_(b_lin.weight, std=0.05)
                        self.lora_A = torch.nn.ModuleDict({"default": a_lin})
                        self.lora_B = torch.nn.ModuleDict({"default": b_lin})
                        self.scaling = {"default": 32.0 / float(r)}

                att = torch.nn.Module()
                att.in_proj = _MiniLora(sum(geom.rows), geom.dim, r=16)
                att.wo = _MiniLora(geom.dim, geom.rows[3], r=16)
                layer0 = torch.nn.Module()
                layer0.attention = att
                inner = torch.nn.Module()
                inner.layers = torch.nn.ModuleList([layer0])
                model = torch.nn.Module()
                model.model = inner

                opt = torch.optim.AdamW(
                    rlvr.build_lora_plus_param_groups(model.named_parameters(), lr_a=1e-3),
                    betas=(0.9, 0.95),
                    weight_decay=0.0,
                )
                loaded.install(model, opt)
                # Decay/beta tail rows MUST stay zero even after gradient + optimizer step!
                loss = att.in_proj.lora_B["default"].weight.pow(2).sum() + att.wo.lora_B["default"].weight.pow(2).sum()
                loss.backward()
                opt.step()
                self.assertEqual(int(torch.count_nonzero(att.in_proj.lora_B["default"].weight[layout.cutoff :]).item()), 0)

                # export_trained_adapter MUST use Plan.save and NEVER invoke dense-only export_adapter!
                with mock.patch.object(rlvr, "export_adapter", side_effect=AssertionError("export_adapter must not be called for GDP")):
                    summary = rlvr.export_trained_adapter(
                        model,
                        peft_out,
                        ext_out,
                        params=gdp.exporter.NANO_DEFAULT_PARAMS,
                        adapter_plan=loaded,
                        allow_gdp=True,
                    )
                self.assertEqual(summary["exporter"], "gdp_parity_gate.Plan.save")
                self.assertEqual(summary["gdp_targets"], 2)
                self.assertEqual(summary["collisions"], 0)
                hdr, _ = gdp.exporter.read_safetensors_header(ext_out / "adapter_model.safetensors")
                self.assertEqual(hdr["base_model.model.layers.0.attention.in_proj.lora_B.weight"]["shape"], [layout.cutoff, 16])

    def test_tier2_h200_live_runpod_tier_in_launcher(self) -> None:
        import runpod_v2_launcher as pod  # noqa: E402

        job = pod.plan(tier="tier2_h200", network_volume_id="vol-live-h200")
        spec = job["payload"]["variables"]["input"]
        self.assertEqual(spec["gpuTypeId"], "NVIDIA H200")
        self.assertEqual(spec["gpuCount"], 4)
        self.assertEqual(spec["minVcpuCount"], 96)
        self.assertEqual(spec["networkVolumeId"], "vol-live-h200")
        self.assertEqual(job["max_hourly"], 22.0)
        self.assertEqual(job["rounds"], 3)

    def test_phase_b_p0_1_p0_2_p0_3_p0_11_p1_regressions(self) -> None:
        tok = SyntheticTekkenTokenizer()
        # P0-1: macro-batch token denominators keep PG and L_ret on matched O(1) scale without grad_accum double-division.
        items_a = [
            {"task_id": "t1", "input_ids": [1] * 20, "assistant_mask": [0] * 10 + [1] * 10, "is_ret": False, "retention_only": False},
            {"task_id": "t1", "input_ids": [1] * 20, "assistant_mask": [0] * 10 + [1] * 10, "is_ret": False, "retention_only": False},
            {"task_id": "m1", "input_ids": [1] * 16, "assistant_mask": [0] * 8 + [1] * 8, "is_ret": True, "retention_only": True},
        ]
        # Identical macro-batch denominators regardless of micro-batch split (1x3 vs 3x1)!
        d1 = rlvr.resolve_macro_batch_denominators([items_a], t_const_arg=0.0)
        d3 = rlvr.resolve_macro_batch_denominators([[x] for x in items_a], t_const_arg=0.0)
        self.assertEqual(d1, (20.0, 8.0))
        self.assertEqual(d1, d3)

        # P0-2: complete task_id groups stay together in a single macro-batch!
        grp_items = [
            {"task_id": f"task-{g}", "input_ids": [1] * (10 + i), "assistant_mask": [0, 1]}
            for g in range(3)
            for i in range(4)
        ]
        macros = rlvr.build_group_balanced_macro_batches(
            grp_items, micro_batch_size=2, grad_accum=2, shuffle_buckets=True, seed=7
        )
        self.assertEqual(len(macros), 3)
        for macro in macros:
            tids = {item["task_id"] for micro in macro for item in micro}
            self.assertEqual(len(tids), 1)

        # P0-3: encode_record_for_training succeeds when raw sampled completion_token_ids differ from re-rendered text!
        rec = _make_contract_record(tok, reasoning_effort="max")
        rec_diff_comp = dict(rec, completion_token_ids=list(rec["completion_token_ids"]) + [999])
        encs = g_enc.encode_record_for_training(tok, rec_diff_comp, require_served_prompt_ids=True)
        self.assertEqual(len(encs), 1)
        self.assertEqual(encs[0].completion_token_ids[-1], 999)
        # Still rejects mismatched prompt_token_ids!
        rec_bad_prompt = dict(rec_diff_comp, prompt_token_ids=[999] + list(rec["prompt_token_ids"])[1:])
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_for_training(tok, rec_bad_prompt, require_served_prompt_ids=True)

        # P1-4: build_sampled_rl_sequences with skip_overlong_turns=True skips prompt >= max_seq_len cleanly.
        self.assertEqual(
            g_enc.build_sampled_rl_sequences(tok, rec, max_seq_len=len(rec["prompt_token_ids"]), skip_overlong_turns=True),
            [],
        )

        # P1-6: resolve_local_model_dir returns None on HF repo IDs instead of crashing load_params.
        self.assertIsNone(rlvr.resolve_local_model_dir(None, "mistralai/NemoChonk-Nano-95B-A7B-Preview"))

        # P1-7: assert_template_sha256_consistent rejects unset / drifted hashes.
        sha = g_enc.assert_template_sha256_consistent(tok, [dict(rec, template_sha256=g_enc.compute_template_sha256(tok))], require_non_unset=True)
        self.assertNotEqual(sha, "unset")
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.assert_template_sha256_consistent(tok, [dict(rec, template_sha256="deadbeef")], require_non_unset=True)

        # P0-11: WeightedChunkedSFTTrainer forces model_accepts_loss_kwargs = False so HF divides by grad_accum!
        class _DummyBaseTrainer:
            def __init__(self, **kwargs):
                self.model_accepts_loss_kwargs = True

        cls = sft.make_weighted_chunked_sft_trainer_cls(_DummyBaseTrainer)
        inst = cls(lm_head_weight=None, chunk_size=512)
        self.assertFalse(inst.model_accepts_loss_kwargs)

        # P0-10: validate_adapter_plan_cli_consistency catches silent CLI --rank/--alpha conflict.
        import gdp_parity_gate as gdp  # noqa: E402

        p = gdp.Plan()
        rlvr.validate_adapter_plan_cli_consistency(p, rank=16, alpha=32)
        with self.assertRaises(ValueError):
            rlvr.validate_adapter_plan_cli_consistency(p, rank=64, alpha=32)

    @unittest.skipUnless(torch is not None, "torch required")
    def test_p0_1_and_p0_11_grad_accum_invariance_and_l_ret_scale_parity(self) -> None:
        # P0-1: splitting a macro-batch into grad_accum=1 (B=4) vs grad_accum=4 (B=1) using
        # resolve_macro_batch_denominators MUST produce bit-for-bit matching gradients (~1e-5)
        # AND L_ret gradient norm must stay proportional to lambda_ret (NOT 37x-256x louder!).
        torch.manual_seed(123)
        bsz, seq, dim, vocab = 4, 8, 16, 32
        w_lm = torch.randn(vocab, dim, dtype=torch.float32) * 0.1
        h_base = torch.randn(bsz, seq, dim, dtype=torch.float32)
        h_ref = torch.randn(bsz, seq, dim, dtype=torch.float32)
        lbl = torch.randint(0, vocab, (bsz, seq))
        pg_mask = torch.ones((bsz, seq), dtype=torch.float32)
        pg_mask[:, :2] = 0.0
        ret_mask = torch.zeros((bsz, seq), dtype=torch.float32)
        ret_mask[0, 2:] = 1.0  # 1 of 4 rows is math retention
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float32).unsqueeze(-1).expand(bsz, seq)
        old_lp = torch.full((bsz, seq), -3.5, dtype=torch.float32)
        r0_lp = torch.full((bsz, seq), -3.4, dtype=torch.float32)

        items = [
            {"assistant_mask": [0] + [int(x) for x in pg_mask[i].tolist()], "is_ret": (i == 0), "retention_only": False}
            for i in range(bsz)
        ]
        t_const_1, ret_den_1 = rlvr.resolve_macro_batch_denominators([items], t_const_arg=0.0)
        t_const_4, ret_den_4 = rlvr.resolve_macro_batch_denominators([[x] for x in items], t_const_arg=0.0)
        self.assertEqual((t_const_1, ret_den_1), (t_const_4, ret_den_4))

        # 1) Single macro-batch (grad_accum=1, B=4)
        h1 = h_base.clone().detach().requires_grad_(True)
        loss1, _ = rlvr.chunked_lm_head_rlvr_loss(
            h1, w_lm, lbl, pg_mask, adv, old_lp, r0_lp,
            h_ref=h_ref, ret_mask=ret_mask,
            t_const=t_const_1, ret_denom=ret_den_1,
            beta_kl=0.015, lambda_ret=0.10, chunk_size=4,
        )
        loss1.backward()

        # 2) Four micro-batches (grad_accum=4, B=1) WITHOUT dividing loss by grad_accum!
        h4 = h_base.clone().detach().requires_grad_(True)
        for i in range(bsz):
            loss_i, _ = rlvr.chunked_lm_head_rlvr_loss(
                h4[i : i + 1], w_lm, lbl[i : i + 1], pg_mask[i : i + 1],
                adv[i : i + 1], old_lp[i : i + 1], r0_lp[i : i + 1],
                h_ref=h_ref[i : i + 1], ret_mask=ret_mask[i : i + 1],
                t_const=t_const_4, ret_denom=ret_den_4,
                beta_kl=0.015, lambda_ret=0.10, chunk_size=4,
            )
            loss_i.backward()

        assert h1.grad is not None and h4.grad is not None
        torch.testing.assert_close(h1.grad, h4.grad, atol=1e-5, rtol=1e-5)

        # Verify L_ret grad norm scales proportionally with lambda_ret (not 37x-256x louder than PG).
        h_pg = h_base.clone().detach().requires_grad_(True)
        l_pg, _ = rlvr.chunked_lm_head_rlvr_loss(
            h_pg, w_lm, lbl, pg_mask, adv, old_lp, r0_lp,
            t_const=t_const_1, ret_denom=ret_den_1, beta_kl=0.0, lambda_ret=0.0, chunk_size=4,
        )
        l_pg.backward()
        h_ret = h_base.clone().detach().requires_grad_(True)
        l_ret, _ = rlvr.chunked_lm_head_rlvr_loss(
            h_ret, w_lm, lbl, torch.zeros_like(pg_mask), adv, old_lp, r0_lp,
            h_ref=h_ref, ret_mask=ret_mask, t_const=t_const_1, ret_denom=ret_den_1,
            beta_kl=0.0, lambda_ret=0.10, chunk_size=4,
        )
        l_ret.backward()
        ratio = float(h_ret.grad.norm().item()) / max(1e-8, float(h_pg.grad.norm().item()))
        self.assertLess(ratio, 2.0, f"L_ret gradient must not drown PG (ratio={ratio:.2f})")

        # P0-11: SFT chunked_weighted_sft_ce_loss with grad_accum=4 (/4) matches B=4 (grad_accum=1) to 1e-5!
        rw = torch.tensor([0.5, 1.0, 1.5, 1.0], dtype=torch.float32)
        sft_lbl = lbl.clone()
        sft_lbl[:, :2] = -100
        hs1 = h_base.clone().detach().requires_grad_(True)
        sft.chunked_weighted_sft_ce_loss(hs1, w_lm, sft_lbl, rw, chunk_size=4).backward()
        hs4 = h_base.clone().detach().requires_grad_(True)
        for i in range(bsz):
            (sft.chunked_weighted_sft_ce_loss(hs4[i : i + 1], w_lm, sft_lbl[i : i + 1], rw[i : i + 1], chunk_size=4) / float(bsz)).backward()
        assert hs1.grad is not None and hs4.grad is not None
        torch.testing.assert_close(hs1.grad, hs4.grad, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch is not None, "torch required")
    def test_sft_ema_checkpoint_save_and_resume_step2_to_step4(self) -> None:
        # #30 verifier fix: AdapterEMA persists in checkpoint-N/adapter_ema.pt and restores on resume
        # so ema.num_updates == global_step == 4 and matches uninterrupted 4-step EMA bit-for-bit.
        with tempfile.TemporaryDirectory(prefix="sft_ema_resume_") as td:
            raw_dir = Path(td)
            w_ref = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
            ema_ref = rlvr.AdapterEMA([("p.lora_A", w_ref)], decay=0.9)

            w_res = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
            ema1 = rlvr.AdapterEMA([("p.lora_A", w_res)], decay=0.9)
            cb1 = sft.EMAGradGuardCallback([("p.lora_A", w_res)], ema1)

            class _Args:
                output_dir = str(raw_dir)

            class _State:
                def __init__(self, step: int) -> None:
                    self.global_step = step

            deltas = [
                torch.tensor([1.5, 2.5]),
                torch.tensor([2.0, 3.0]),
                torch.tensor([2.25, 3.75]),
                torch.tensor([3.0, 4.0]),
            ]
            # Steps 1..2
            for step_idx in (1, 2):
                with torch.no_grad():
                    w_ref.copy_(deltas[step_idx - 1])
                    w_res.copy_(deltas[step_idx - 1])
                w_res.grad = torch.ones_like(w_res)
                ema_ref.update()
                cb1.on_pre_optimizer_step(_Args(), _State(step_idx), None)
                cb1.on_step_end(_Args(), _State(step_idx), None)
            cb1.on_save(_Args(), _State(2), None)
            self.assertTrue((raw_dir / "checkpoint-2" / sft.EMA_CHECKPOINT_FILENAME).is_file())

            # Resume from latest checkpoint -> fresh EMA + fresh callback
            ckpt = sft.resolve_resume_checkpoint_dir("true", raw_dir)
            self.assertEqual(ckpt, raw_dir / "checkpoint-2")
            ema2 = rlvr.AdapterEMA([("p.lora_A", w_res)], decay=0.9)
            assert ckpt is not None
            sft.load_ema_checkpoint(ema2, ckpt)
            self.assertEqual(ema2.num_updates, 2)
            cb2 = sft.EMAGradGuardCallback([("p.lora_A", w_res)], ema2)

            # Steps 3..4
            for step_idx in (3, 4):
                with torch.no_grad():
                    w_ref.copy_(deltas[step_idx - 1])
                    w_res.copy_(deltas[step_idx - 1])
                w_res.grad = torch.ones_like(w_res)
                ema_ref.update()
                cb2.on_pre_optimizer_step(_Args(), _State(step_idx), None)
                cb2.on_step_end(_Args(), _State(step_idx), None)

            self.assertEqual(ema2.num_updates, 4)
            torch.testing.assert_close(
                ema2.export_state_dict()["p.lora_A"],
                ema_ref.export_state_dict()["p.lora_A"],
                atol=1e-6,
                rtol=1e-6,
            )

            # Fail-closed when resuming a checkpoint lacking adapter_ema.pt
            bad_ckpt = raw_dir / "checkpoint-99"
            bad_ckpt.mkdir()
            with self.assertRaises(FileNotFoundError):
                sft.load_ema_checkpoint(ema2, bad_ckpt)


if __name__ == "__main__":
    unittest.main()
