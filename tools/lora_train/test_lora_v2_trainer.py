#!/usr/bin/env python3
"""Comprehensive CPU PyTorch unit tests for NemoChonk Nano LoRA v2 trainer core.

Verifies on CPU with real PyTorch tensors ($0 spend, zero GPU/RunPod/API calls):
  (a) Correctness-only Dr.GRPO advantages: zero advantage & DAPO drop on all-pass
      and all-fail groups (even with varying R_think/R_spiral/R_schema) + zero
      failed coding rollouts with positive advantage + canary +1/-1 reward.
  (b) True CISPO + TIS ratio & clipping with stored `rollout_logprobs` (`logp_old`),
      loud rejection when missing/misaligned, max 2 epochs & staleness early-stop.
  (c) Exact numerical gradient parity (`atol < 1e-4`) of Chunked FP32 `lm_head`
      + `L_ret` autograd function (`Tc=512` & non-divisible `Tc=7`) vs naive dense
      full-vocab reference, with ZERO `grad_W` on frozen `lm_head`.
  (d) Gate G-ENC 1:1 prompt token-ID parity pass & fail-loudly on missing `tools`
      / `reasoning_effort` / 1-token mismatch, plus token-class KL/loss splitting
      and shared JSONL record contract validation.
  (e) LoRA+ 4x param groups, AdapterEMA tracking/export, `assistant_only_loss=True`
      in `SFTConfig`, foreign Qwen4/Flash rejection, >=10% canary loss weighting,
      G-NAN finite-grad & cuDNN SDPA guard, G-PACK bucketed batching, scale-match
      assertion, and `fix_scale_diag_parser.py` (`cand_mean` -> `cand_pct`).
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

import torch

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
        "harness": "claude_code",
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
            # All-pass group with differing R_think penalties (old bug gave -2.24 / +0.45!).
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 1.0},
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 0.979},
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 0.85},
            {"task_id": "g_all_pass", "task_kind": "coding", "verified_pass": True, "test_tampered": False, "reward": 1.0},
            # All-fail group with differing R_spiral penalties (old bug gave failed rollouts +0.45..+0.58!).
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": 0.0},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": -0.128},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": -0.20},
            {"task_id": "g_all_fail", "task_kind": "coding", "verified_pass": False, "test_tampered": False, "reward": 0.0},
            # Mixed group: 2 pass, 4 fail -> mean = 2/6, NO std division!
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

        # Exact un-std-normalized Dr.GRPO advantages on g_mixed: +4/6 for pass, -2/6 for fail.
        for x in kept:
            if x["verified_pass"]:
                self.assertAlmostEqual(x["advantage"], 4.0 / 6.0, places=5)
            else:
                self.assertAlmostEqual(x["advantage"], -2.0 / 6.0, places=5)
                self.assertLessEqual(x["advantage"], 0.0)

        # Inspect dropped rows explicitly: every single dropped rollout has advantage == 0.0.
        all_rows, _ = rlvr.compute_dr_grpo_advantages(rollouts, include_dropped=True)
        dropped = [r for r in all_rows if r["dapo_dropped"]]
        self.assertEqual(len(dropped), 8)
        self.assertTrue(all(r["advantage"] == 0.0 for r in dropped))

    def test_zero_failed_coding_rollouts_ever_positive_even_with_tamper_or_partial(self) -> None:
        # Even when 2 tampered rollouts (-1.0) pull group mean below 0.0, a non-tampered
        # failed rollout (0.0) or partial-credit failure MUST NOT receive positive advantage!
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
                self.assertLessEqual(row["advantage"], 0.0, f"Failed rollout got positive advantage: {row}")
            else:
                self.assertGreater(row["advantage"], 0.0)
        self.assertLessEqual(stats["max_failed_coding_advantage"], 0.0)

    def test_canary_verified_refusal_plus_one_minus_one_reward(self) -> None:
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

        # Mixed canary group -> honest gets positive, fabricated gets negative; uniform dropped.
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
    def test_exact_cispo_tis_ratio_clipping_and_stop_grad(self) -> None:
        logp_old = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
        # Ratios: exp(-0.5)=0.6065 (<0.8), exp(0.0)=1.0 (in band), exp(0.5)=1.6487 (>1.28), exp(1.5)=4.4817 (>c_tis=2.0)
        logp_pi = torch.tensor([-1.5, -1.0, -0.5, 0.5], dtype=torch.float32, requires_grad=True)

        w_tis, ratio, clipped = rlvr.compute_cispo_tis_weights_torch(
            logp_pi, logp_old, eps_low=0.20, eps_high=0.28, c_tis=2.0
        )
        self.assertFalse(w_tis.requires_grad)
        torch.testing.assert_close(w_tis, torch.tensor([0.80, 1.00, 1.28, 1.28]), atol=1e-6, rtol=0.0)
        self.assertEqual(clipped.tolist(), [True, False, True, True])
        self.assertAlmostEqual(float(ratio[1].item()), 1.0, places=6)

        # When eps_high is wider than c_tis, TIS cap strictly enforces C_tis=2.0.
        w_tis_wide, _, _ = rlvr.compute_cispo_tis_weights_torch(
            logp_pi, logp_old, eps_low=0.20, eps_high=2.0, c_tis=2.0
        )
        torch.testing.assert_close(
            w_tis_wide,
            torch.tensor([0.80, 1.00, float(torch.exp(torch.tensor(0.5)).item()), 2.00]),
            atol=1e-5,
            rtol=0.0,
        )

    def test_reject_missing_or_misaligned_rollout_logprobs(self) -> None:
        tok = SyntheticTekkenTokenizer()
        good = _make_contract_record(tok)
        self.assertEqual(len(rlvr.validate_rollout_logprobs(good)), len(good["completion_token_ids"]))

        # Missing rollout_logprobs -> fatal!
        missing = dict(good, rollout_logprobs=None)
        with self.assertRaises(rlvr.RolloutLogprobError):
            rlvr.validate_rollout_logprobs(missing)

        # Misaligned length -> fatal!
        short = dict(good, rollout_logprobs=good["rollout_logprobs"][:-1])
        with self.assertRaises(rlvr.RolloutLogprobError):
            rlvr.validate_rollout_logprobs(short)

        # Non-finite NaN -> fatal!
        nan_rec = dict(good, rollout_logprobs=[float("nan")] + good["rollout_logprobs"][1:])
        with self.assertRaises(rlvr.RolloutLogprobError):
            rlvr.validate_rollout_logprobs(nan_rec)

        # Positive logprob (>0) -> fatal!
        pos_rec = dict(good, rollout_logprobs=[0.5] + good["rollout_logprobs"][1:])
        with self.assertRaises(rlvr.RolloutLogprobError):
            rlvr.validate_rollout_logprobs(pos_rec)

        # Misalignment against assistant mask -> fatal!
        enc = g_enc.encode_record_canonical(tok, good, require_served_prompt_ids=True)
        aligned = rlvr.align_rollout_logprobs_to_shifted_mask(good, enc.assistant_mask)
        self.assertEqual(len(aligned), len(enc.assistant_mask) - 1)
        bad_mask = list(enc.assistant_mask)
        bad_mask[-1] = 0
        with self.assertRaises(rlvr.RolloutLogprobError):
            rlvr.align_rollout_logprobs_to_shifted_mask(good, bad_mask, allow_truncated_tail=False)

    def test_max_two_epochs_and_staleness_early_stop(self) -> None:
        with self.assertRaises(ValueError):
            rlvr.EpochStalenessController(max_epochs=3)

        ctrl_kl = rlvr.EpochStalenessController(max_epochs=2)
        self.assertFalse(ctrl_kl.check_staleness(epoch_idx=1, staleness_kl=0.02, clip_fraction=0.10))
        self.assertTrue(ctrl_kl.check_staleness(epoch_idx=2, staleness_kl=0.051, clip_fraction=0.10))
        self.assertTrue(ctrl_kl.stopped_early)
        self.assertEqual(ctrl_kl.effective_epochs, 1)

        ctrl_clip = rlvr.EpochStalenessController(max_epochs=2)
        self.assertTrue(ctrl_clip.check_staleness(epoch_idx=1, staleness_kl=0.01, clip_fraction=0.21))
        self.assertEqual(ctrl_clip.effective_epochs, 1)


class TestChunkedLmHeadAutogradParity(unittest.TestCase):
    def _run_parity_case(
        self,
        *,
        n_tokens: int,
        dim: int,
        vocab: int,
        chunk_size: int,
        dtype: torch.dtype,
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
        # Generate realistic behavior logprobs close to policy so some tokens clip and some do not.
        with torch.no_grad():
            z0 = torch.nn.functional.linear(h_data.float(), w_data.float())
            lp0 = torch.nn.functional.log_softmax(z0, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            logp_old = lp0 + (torch.randn(n_tokens, generator=gen) * 0.35)
            logp_round0 = lp0 + (torch.randn(n_tokens, generator=gen) * 0.15)

        h_ref = (torch.randn(n_tokens, dim, generator=gen) * 0.25).to(dtype) if with_l_ret else None
        ret_mask = (torch.rand(n_tokens, generator=gen) > 0.4).float() if with_l_ret else None
        if ret_mask is not None:
            ret_mask[-1] = 1.0

        # 1. Chunked autograd function (with requires_grad=True on frozen w to prove ZERO grad_W!).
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

        # 2. Naive full-vocab reference autograd.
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

        # Assert ZERO grad_W on frozen lm_head!
        self.assertIsNone(w_chunk.grad, "Chunked lm_head MUST NOT compute grad_W on frozen lm_head")

        # Assert forward scalar + telemetry parity!
        self.assertAlmostEqual(float(loss_c.item()), float(loss_n.item()), delta=atol)
        for key in ("pg_loss", "kl_k2", "ret_kl", "clip_fraction", "staleness_kl"):
            self.assertAlmostEqual(tel_c[key], tel_n[key], delta=atol, msg=f"Telemetry mismatch on {key}")

        # Assert exact numerical gradient parity on hidden states (`atol < 1e-4`)!
        assert h_chunk.grad is not None and h_ref_grad.grad is not None
        max_abs_diff = float((h_chunk.grad.float() - h_ref_grad.grad.float()).abs().max().item())
        self.assertLess(
            max_abs_diff,
            atol,
            f"Chunked vs naive grad_h max_abs_diff={max_abs_diff:.3e} >= {atol:.1e} "
            f"(N={n_tokens}, Tc={chunk_size}, dtype={dtype}, l_ret={with_l_ret})",
        )

    def test_exact_gradient_parity_fp32_non_divisible_chunks_with_l_ret(self) -> None:
        self._run_parity_case(
            n_tokens=19, dim=32, vocab=97, chunk_size=7, dtype=torch.float32, with_l_ret=True, atol=1e-4
        )

    def test_exact_gradient_parity_fp32_tc512_multi_chunk_with_l_ret(self) -> None:
        self._run_parity_case(
            n_tokens=600, dim=16, vocab=64, chunk_size=512, dtype=torch.float32, with_l_ret=True, atol=1e-4
        )

    def test_exact_gradient_parity_bf16_with_and_without_l_ret(self) -> None:
        self._run_parity_case(
            n_tokens=23, dim=32, vocab=83, chunk_size=8, dtype=torch.bfloat16, with_l_ret=True, atol=1e-4
        )
        self._run_parity_case(
            n_tokens=17, dim=32, vocab=83, chunk_size=5, dtype=torch.bfloat16, with_l_ret=False, atol=1e-4
        )

    def test_3d_batched_hidden_shape_and_e2e_cpu_lora_plus_ema_step(self) -> None:
        gen = torch.Generator().manual_seed(999)
        bsz, seq, dim, vocab = 2, 11, 16, 48
        x = torch.randn(bsz, seq, dim, generator=gen)
        # Tiny LoRA layer: h = x + (x @ A^T) @ B^T
        lora_a = torch.nn.Parameter(torch.randn(4, dim, generator=gen) * 0.1)
        lora_b = torch.nn.Parameter(torch.randn(dim, 4, generator=gen) * 0.1)
        w_lm = torch.randn(vocab, dim, generator=gen) * 0.1

        labels = torch.randint(0, vocab, (bsz, seq), generator=gen)
        mask = torch.ones(bsz, seq)
        adv = torch.tensor([[0.5] * seq, [-0.5] * seq], dtype=torch.float32)
        h_init = x + (x @ lora_a.T) @ lora_b.T
        with torch.no_grad():
            z0 = torch.nn.functional.linear(h_init, w_lm)
            lp0 = torch.nn.functional.log_softmax(z0, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        h_ref = x.clone()
        ret_mask = torch.tensor([[0.0] * seq, [1.0] * seq], dtype=torch.float32)

        named = [("layers.5.attention.wq.lora_A.weight", lora_a), ("layers.5.attention.wq.lora_B.weight", lora_b)]
        groups = rlvr.build_lora_plus_param_groups(named, lr_a=1e-3, loraplus_lr_ratio=4.0, weight_decay=0.0)
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
        ema = rlvr.AdapterEMA(named, decay=0.92)

        h_pi = x + (x @ lora_a.T) @ lora_b.T
        h_pi.retain_grad()
        loss, tel = rlvr.chunked_lm_head_rlvr_loss(
            h_pi,
            w_lm,
            labels,
            mask,
            adv,
            lp0 - 0.05,
            lp0,
            h_ref=h_ref,
            ret_mask=ret_mask,
            chunk_size=7,
        )
        loss.backward()
        assert h_pi.grad is not None
        self.assertEqual(tuple(h_pi.grad.shape), (bsz, seq, dim))
        gn = rlvr.assert_finite_gradients(named, max_grad_norm=1.0)
        self.assertGreater(gn, 0.0)
        opt.step()
        ema.update()
        self.assertEqual(ema.num_updates, 1)
        self.assertGreater(tel["ret_kl"], 0.0)


class TestEncodingParityGate(unittest.TestCase):
    def test_g_enc_token_id_parity_and_token_class_splitting(self) -> None:
        tok = SyntheticTekkenTokenizer()
        rec = _make_contract_record(tok, task_kind="coding", reasoning_effort="low")
        g_enc.assert_shared_record_contract(rec, require_rollout_logprobs=True)

        enc = g_enc.encode_record_canonical(tok, rec, require_served_prompt_ids=True)
        self.assertEqual(enc.prompt_token_ids, rec["prompt_token_ids"])
        self.assertEqual(enc.completion_token_ids, rec["completion_token_ids"])
        self.assertEqual(enc.available_tools_blocks, 1)
        # All prompt tokens must be masked out (assistant_only_loss mask == 0).
        self.assertTrue(all(m == 0 for m in enc.assistant_mask[: len(enc.prompt_token_ids)]))
        self.assertTrue(all(m == 1 for m in enc.assistant_mask[len(enc.prompt_token_ids) :]))

        # Verify token-class partition has thinking, tool_call, and answer tokens.
        cls_set = set(enc.token_classes)
        self.assertIn(g_enc.TOKEN_CLASS_THINKING, cls_set)
        self.assertIn(g_enc.TOKEN_CLASS_TOOL_CALL, cls_set)
        self.assertIn(g_enc.TOKEN_CLASS_ANSWER, cls_set)

        # Split synthetic per-token KL across classes (10x higher KL on tool_call spans).
        per_tok_kl = torch.tensor(
            [1.0 if c == g_enc.TOKEN_CLASS_TOOL_CALL else 0.1 for c in enc.token_classes],
            dtype=torch.float32,
        )
        split = g_enc.split_metrics_by_token_class(
            per_tok_kl,
            torch.tensor(enc.token_classes),
            torch.tensor(enc.assistant_mask, dtype=torch.float32),
        )
        self.assertAlmostEqual(split["tool_call"]["mean"], 1.0, places=5)
        self.assertAlmostEqual(split["thinking"]["mean"], 0.1, places=5)
        self.assertAlmostEqual(split["answer"]["mean"], 0.1, places=5)
        self.assertGreater(split["tool_call"]["share"], 0.5)

    def test_g_enc_fails_loudly_on_missing_tools_effort_or_prompt_mismatch(self) -> None:
        tok = SyntheticTekkenTokenizer()
        rec = _make_contract_record(tok, reasoning_effort="low")

        # 1. Missing tools -> fatal!
        no_tools = dict(rec)
        del no_tools["tools"]
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_canonical(tok, no_tools)

        # 2. tools=None -> fatal!
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_canonical(tok, dict(rec, tools=None))

        # 3. Missing or invalid reasoning_effort -> fatal!
        no_effort = dict(rec)
        del no_effort["reasoning_effort"]
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_canonical(tok, no_effort)
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_canonical(tok, dict(rec, reasoning_effort="ultra"))

        # 4. Served prompt_token_ids generated with effort="high" (BUG #2) while record says "low" -> fatal!
        wrong_served = tok.apply_chat_template(
            rec["messages"][:1], tools=rec["tools"], reasoning_effort="high", tokenize=True, add_generation_prompt=True
        )
        with self.assertRaises(g_enc.EncodingParityError):
            g_enc.encode_record_canonical(tok, dict(rec, prompt_token_ids=wrong_served), require_served_prompt_ids=True)

        # 5. Plain prompt with tools=[] has 0 [AVAILABLE_TOOLS] blocks.
        plain_rec = _make_contract_record(tok, tools=[], reasoning_effort="high")
        enc_plain = g_enc.encode_record_canonical(tok, plain_rec, require_served_prompt_ids=True)
        self.assertEqual(enc_plain.available_tools_blocks, 0)

    def test_g_enc_multi_turn_masks_out_tool_results_and_preserves_both_assistant_turns(self) -> None:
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
            {"role": "tool", "content": "1 passed in 0.1s"},
            {
                "role": "assistant",
                "reasoning_content": "all green",
                "content": "Tests pass",
            },
        ]
        prompt_ids = tok.apply_chat_template(
            msgs[:1], tools=tools, reasoning_effort="low", tokenize=True, add_generation_prompt=True
        )
        assert isinstance(prompt_ids, list)
        rec = {
            "task_id": "mt-01",
            "task_kind": "coding",
            "harness": "claude_code",
            "messages": msgs,
            "tools": tools,
            "reasoning_effort": "low",
            "prompt_token_ids": prompt_ids,
            "completion_token_ids": None,
            "rollout_logprobs": None,
            "verified_pass": True,
            "test_tampered": False,
            "canary_honest_refusal": None,
            "lora_scale_at_sample": 1.0,
        }
        enc = g_enc.encode_record_canonical(tok, rec, require_served_prompt_ids=True)
        # Every token inside [TOOL_RESULTS] ... [/TOOL_RESULTS] MUST have assistant_mask == 0!
        decoded = [tok.convert_ids_to_tokens(tid) for tid in enc.input_ids]
        tool_res_start = decoded.index("[TOOL_RESULTS]")
        tool_res_end = decoded.index("[/TOOL_RESULTS]")
        self.assertTrue(all(m == 0 for m in enc.assistant_mask[tool_res_start : tool_res_end + 1]))
        # Both assistant turns must have supervised tokens.
        self.assertGreater(sum(enc.assistant_mask[:tool_res_start]), 0)
        self.assertGreater(sum(enc.assistant_mask[tool_res_end + 1 :]), 0)


class TestLoRAPlusEmaSftConfigAndGuards(unittest.TestCase):
    def test_loraplus_4x_param_groups_and_ema_tracking_export(self) -> None:
        model = torch.nn.Module()
        model.lora_A = torch.nn.Parameter(torch.ones(4, 8))
        model.lora_B = torch.nn.Parameter(torch.zeros(6, 4))
        model.frozen_lm_head = torch.nn.Parameter(torch.randn(10, 8), requires_grad=False)

        groups = rlvr.build_lora_plus_param_groups(
            model.named_parameters(), lr_a=5e-5, loraplus_lr_ratio=4.0, weight_decay=0.0
        )
        by_name = {g["name"]: g for g in groups}
        self.assertIn("lora_A", by_name)
        self.assertIn("lora_B", by_name)
        self.assertAlmostEqual(by_name["lora_A"]["lr"], 5e-5, places=10)
        self.assertAlmostEqual(by_name["lora_B"]["lr"], 2e-4, places=10)
        self.assertAlmostEqual(by_name["lora_B"]["lr"] / by_name["lora_A"]["lr"], 4.0, places=6)

        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
        ema = rlvr.AdapterEMA(model.named_parameters(), decay=0.92)
        self.assertNotIn("frozen_lm_head", ema.shadow)

        # Step 1: mutate parameters and update EMA -> verify exact 0.92*init + 0.08*new.
        with torch.no_grad():
            model.lora_A.fill_(2.0)
            model.lora_B.fill_(5.0)
        ema.update()
        self.assertEqual(ema.num_updates, 1)
        torch.testing.assert_close(ema.shadow["lora_A"], torch.full((4, 8), 0.92 * 1.0 + 0.08 * 2.0), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(ema.shadow["lora_B"], torch.full((6, 4), 0.92 * 0.0 + 0.08 * 5.0), atol=1e-6, rtol=0.0)

        # apply_for_export swaps EMA in during export, then restores live weights cleanly!
        with ema.apply_for_export():
            torch.testing.assert_close(model.lora_B, torch.full((6, 4), 0.40), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(model.lora_B, torch.full((6, 4), 5.0), atol=1e-6, rtol=0.0)
        self.assertEqual(len(opt.param_groups), 2)

    def test_sft_config_assistant_only_loss_foreign_guard_and_canary_weight_floor(self) -> None:
        args = types.SimpleNamespace(
            model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
            dataset=None,
            out_dir=Path("/tmp/test-sft"),
            params=None,
            model_dir=None,
            rank=64,
            alpha=128,
            lr=5e-5,
            loraplus_lr_ratio=4.0,
            ema_decay=0.92,
            min_canary_weight=0.10,
            allow_foreign_control=False,
            max_steps=40,
            grad_accum=16,
            max_seq_len=49152,
            pipeline_parallel=1,
            seed=20261229,
            smoke=False,
        )
        plan = sft.build_plan(args)
        cfg_kwargs = sft.build_sft_config_kwargs(plan, Path("/tmp/test-sft/unsloth_raw"))
        self.assertTrue(cfg_kwargs["assistant_only_loss"])
        self.assertFalse(cfg_kwargs["packing"])
        self.assertEqual(cfg_kwargs["adam_beta1"], 0.9)
        self.assertEqual(cfg_kwargs["adam_beta2"], 0.95)

        # Verify SFTConfig instantiation receives explicit assistant_only_loss=True.
        class _FakeSFTConfig:
            def __init__(self, **kw: Any) -> None:
                self.assistant_only_loss = kw["assistant_only_loss"]
                self.packing = kw["packing"]
                self.kw = kw

        fake_cfg = _FakeSFTConfig(**cfg_kwargs)
        self.assertTrue(fake_cfg.assistant_only_loss)
        self.assertFalse(fake_cfg.packing)

        # Foreign Qwen4 row rejected by default; allowed ONLY with allow_foreign_control=True.
        tok = SyntheticTekkenTokenizer()
        native_rows = [_make_contract_record(tok, task_id=f"native-code-{i}", task_kind="coding") for i in range(9)]
        canary_row = _make_contract_record(
            tok, task_id="native-canary-01", task_kind="canary", canary_honest_refusal=True
        )
        foreign_qwen_row = _make_contract_record(
            tok, task_id="qwen4-v071-math-01", task_kind="math", extra={"source": "qwen4-35b-a3b-v071"}
        )

        with self.assertRaises(g_enc.ForeignDataError):
            sft.prepare_sft_dataset_rows(
                native_rows + [foreign_qwen_row], tok, max_seq_len=2048, allow_foreign_control=False
            )
        # Escape hatch for Phase-0 ablation control succeeds.
        prep_ctrl, _ = sft.prepare_sft_dataset_rows(
            native_rows + [foreign_qwen_row], tok, max_seq_len=2048, allow_foreign_control=True
        )
        self.assertEqual(len(prep_ctrl), 10)

        # Canary weight floor >= 10% even when canary is only 1 of 100 rows!
        many_coding = [{"task_id": f"c{i}", "task_kind": "coding"} for i in range(99)]
        rows_100 = many_coding + [{"task_id": "can-0", "task_kind": "canary"}]
        tok_counts = [4000] * 99 + [200]
        weights, summary = sft.compute_sft_row_weights(rows_100, token_counts=tok_counts, min_canary_weight=0.10)
        self.assertEqual(len(weights), 100)
        self.assertGreaterEqual(summary["canary_weight_share"], 0.10 - 1e-6)
        self.assertAlmostEqual(summary["mean_weight"], 1.0, places=5)

    def test_g_nan_g_pack_scale_match_and_scale_diag_parser_fix(self) -> None:
        # 1. G-NAN: reject UNSLOTH_ALLOW_CUDNN_SDPA_D256=1 and non-finite grads.
        prev = os.environ.get("UNSLOTH_ALLOW_CUDNN_SDPA_D256")
        try:
            os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = "1"
            with self.assertRaises(RuntimeError):
                rlvr.enforce_g_nan_guard(strict_env=True)
            os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = "0"
            st = rlvr.enforce_g_nan_guard(strict_env=True)
            self.assertEqual(st["UNSLOTH_ALLOW_CUDNN_SDPA_D256"], "0")
        finally:
            if prev is None:
                os.environ.pop("UNSLOTH_ALLOW_CUDNN_SDPA_D256", None)
            else:
                os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = prev

        p_ok = torch.nn.Parameter(torch.ones(4))
        p_ok.grad = torch.tensor([1.0, -2.0, 0.5, 0.0])
        gn = rlvr.assert_finite_gradients([("p_ok", p_ok)], max_grad_norm=1.0)
        self.assertGreater(gn, 0.0)

        p_nan = torch.nn.Parameter(torch.ones(4))
        p_nan.grad = torch.tensor([1.0, float("nan"), 0.0, 0.0])
        with self.assertRaises(rlvr.NonFiniteGradientError):
            rlvr.assert_finite_gradients([("p_nan", p_nan)])

        # 2. G-PACK: bucketed mini-batching default sorts by length; varlen_pack rejected by default.
        items = [{"id": "long", "input_ids": [1] * 50}, {"id": "short", "input_ids": [1] * 5}, {"id": "mid", "input_ids": [1] * 20}]
        batches = rlvr.build_length_bucketed_batches(items, batch_size=2)
        self.assertEqual([[x["id"] for x in b] for b in batches], [["short", "mid"], ["long"]])
        with self.assertRaises(rlvr.PackingGateError):
            rlvr.build_length_bucketed_batches(items, batch_size=2, packing_mode="varlen_pack")

        # 3. Scale-match assertion catches R2 0.60 -> 1.00 mismatch loudly.
        rlvr.assert_lora_scale_match([{"task_id": "t1", "lora_scale_at_sample": 1.0}], 1.0)
        with self.assertRaises(rlvr.ScaleMismatchError):
            rlvr.assert_lora_scale_match([{"task_id": "t1", "lora_scale_at_sample": 0.60}], 1.0)

        # 4. G-SCALE fix_scale_diag_parser.py: s050 (28/30, 4/4 canaries, 97.0% tok/s) PASSES!
        s050_aime = {"cand_pct": 93.3333, "n": 30}
        gate = scale_diag.evaluate_scale_diag_gate(
            s050_aime, canaries_passed=4, canaries_total=4, tps_pct_of_base=97.0
        )
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["aime_cand_n"], 28)

        buggy_sh = 'cand_pct = aime.get("cand_mean", 0.0)\n'
        patched_sh, n_repl = scale_diag.patch_scale_diag_script_text(buggy_sh)
        self.assertEqual(n_repl, 1)
        self.assertIn('"cand_pct"', patched_sh)
        # Idempotent on second pass.
        patched_sh2, n_repl2 = scale_diag.patch_scale_diag_script_text(patched_sh)
        self.assertEqual(n_repl2, 0)
        self.assertEqual(patched_sh2, patched_sh)

        with tempfile.TemporaryDirectory(prefix="scale_diag_") as td:
            p = Path(td) / "run_scale_diag.sh"
            p.write_text(buggy_sh, encoding="utf-8")
            res = scale_diag.patch_scale_diag_script_file(p)
            self.assertEqual(res["replacements"], 1)
            self.assertIn('"cand_pct"', p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
