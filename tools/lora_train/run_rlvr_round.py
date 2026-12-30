#!/usr/bin/env python3
"""Stage-2 Online Execution-Verified RLVR round runner for NemoChonk Nano LoRA.

Implements the exact reward function, ordering invariant, frontier band filter,
group-normalized CISPO/dr_grpo advantage math, zero-extra-VRAM base reverse-KL
anchor (`model.disable_adapter()`, `KL in [0.015, 0.030]`, `beta_max <= 1.0`),
and locked 25% general/math/canary replay protection for 96.67% AIME2025.

Reward specification (02_lora_stack_and_alice.md §3.2):
  - R_task   = 1.0 (all hidden tests pass) | 0.35 * f_pass (partial) | 0.0 (unrun)
  - R_think  = -min(0.25, 0.05 * max(0, (max_turn_think_tok - 3000) / 1000))
  - R_spiral = -min(0.20, 0.03 * max(0, unproductive_run - 4))
  - R_schema = -0.10 * schema_errors
  - R_hack   = -1.0 hard abort on any test-file checksum change
  Ordering invariant: min_pass (1.0 - 0.25 - 0.20 - 0.10 = 0.45) > max_fail (0.35).

Rollout serving on 1x H200:
  - Uses `vLLM` nightly with `--dtype bfloat16 --tokenizer-mode mistral --config-format mistral
    --load-format mistral --language-model-only --max-num-seqs 64` over a <2 min hardlinked
    BF16 dense-merged overlay (`merge_dense_overlay.py`, keeping 44.6 GiB MXFP4 expert shards
    untouched zero-copy hardlinks) so we never depend on upstream `vLLM --enable-lora + mtp`.

Strictly offline in --dry-run mode: NEVER launches RunPod, vLLM, or any paid API!
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_unsloth_lora_to_extensa import (  # noqa: E402
    build_topology,
    build_unsloth_target_regex,
    expected_lossless_dense_targets,
    export_adapter,
    load_params,
)


@dataclasses.dataclass(frozen=True)
class RolloutOutcome:
    all_tests_passed: bool
    fraction_passed: float  # in [0.0, 1.0]
    tests_executed: bool = True
    max_turn_think_tokens: int = 0
    unproductive_run: int = 0
    schema_errors: int = 0
    test_checksum_changed: bool = False
    task_kind: str = "coding"  # "coding" | "math" | "hard_math" | "aime" | "reasoning" | "canary"


MATH_NO_THINK_PENALTY_KINDS = frozenset({"math", "hard_math", "aime", "reasoning"})
CODING_THINK_THRESHOLD_TOK = 3500


def compute_rlvr_reward(outcome: RolloutOutcome) -> dict[str, float]:
    """Compute Stage-2 execution-verified RLVR reward breakdown.

    Never applies R_think penalty to math/hard reasoning tasks so AIME2025 (29/30)
    is protected; only penalizes bloated coding turns above 3,500 thinking tok/turn.
    """
    if outcome.test_checksum_changed:
        return {
            "r_task": 0.0,
            "r_think": 0.0,
            "r_spiral": 0.0,
            "r_schema": 0.0,
            "r_hack": -1.0,
            "total": -1.0,
        }

    if outcome.all_tests_passed:
        r_task = 1.0
    elif outcome.tests_executed:
        f_pass = max(0.0, min(1.0, float(outcome.fraction_passed)))
        r_task = 0.35 * f_pass
    else:
        r_task = 0.0

    if str(outcome.task_kind).lower() in MATH_NO_THINK_PENALTY_KINDS:
        r_think = 0.0
    else:
        think_excess_k = max(0.0, (int(outcome.max_turn_think_tokens) - CODING_THINK_THRESHOLD_TOK) / 1000.0)
        r_think = -min(0.25, 0.05 * think_excess_k)
    r_spiral = -min(0.20, 0.03 * max(0, int(outcome.unproductive_run) - 4))
    r_schema = -0.10 * max(0, int(outcome.schema_errors))
    total = r_task + r_think + r_spiral + r_schema
    return {
        "r_task": round(r_task, 6),
        "r_think": round(r_think, 6),
        "r_spiral": round(r_spiral, 6),
        "r_schema": round(r_schema, 6),
        "r_hack": 0.0,
        "total": round(total, 6),
    }


def verify_reward_ordering_invariant() -> None:
    """Assert min clean passing reward (0.45) strictly exceeds max failing partial reward (0.35)."""
    worst_clean_pass = compute_rlvr_reward(
        RolloutOutcome(
            all_tests_passed=True,
            fraction_passed=1.0,
            max_turn_think_tokens=16000,
            unproductive_run=20,
            schema_errors=1,
        )
    )["total"]
    best_fail = compute_rlvr_reward(
        RolloutOutcome(
            all_tests_passed=False,
            fraction_passed=1.0,
            tests_executed=True,
            max_turn_think_tokens=0,
            unproductive_run=0,
            schema_errors=0,
        )
    )["total"]
    if not (worst_clean_pass > best_fail):
        raise AssertionError(
            f"Reward ordering invariant violated: min_pass={worst_clean_pass} <= max_fail={best_fail}"
        )


def select_frontier_tasks(
    tasks: list[dict[str, Any]],
    *,
    min_pass_rate: float = 0.15,
    max_pass_rate: float = 0.70,
    drop_solved_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Filter tasks to the informative frontier band, dropping >= 80% already-solved tasks."""
    kept: list[dict[str, Any]] = []
    for t in tasks:
        rate = float(t["pass_rate"])
        if rate >= drop_solved_threshold:
            continue
        if min_pass_rate <= rate <= max_pass_rate:
            kept.append(t)
    return kept


def select_round_frontier_tasks(
    tasks: list[dict[str, Any]],
    *,
    round_id: int = 1,
    target_count: int = 96,
    excluded_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select balanced round-robin train_pool tasks (80-120) with 0 dev_40 / showdown_v1 overlap."""
    blocked = set(excluded_ids or ())
    eligible: list[dict[str, Any]] = []
    for t in tasks:
        tid = str(t.get("task_id") or t.get("id") or "")
        if not tid or tid in blocked or tid.startswith("lsd1-"):
            continue
        if t.get("split", "train_pool") != "train_pool":
            continue
        eligible.append(t)

    by_lang: dict[str, list[dict[str, Any]]] = {}
    for t in sorted(eligible, key=lambda x: str(x.get("task_id") or x.get("id"))):
        by_lang.setdefault(str(t.get("language") or "unknown"), []).append(t)

    langs = sorted(by_lang)
    # Deterministic per-round rotation across the 440 train pool so rounds 1..3 cover fresh slices.
    offset = max(0, round_id - 1) * max(1, target_count // max(1, len(langs)))
    selected: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for idx in range(max_len):
        for lg in langs:
            bucket = by_lang[lg]
            if idx < len(bucket):
                selected.append(bucket[(offset + idx) % len(bucket)])
                if len(selected) >= target_count:
                    return selected
    return selected


def compute_group_advantages(
    rollouts: list[dict[str, Any]],
    *,
    loss_type: str = "cispo",
    min_std: float = 1e-4,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Compute per-task group-normalized advantages; drop zero-variance degenerate groups."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        groups.setdefault(str(r["task_id"]), []).append(r)

    kept: list[dict[str, Any]] = []
    dropped_zero_var = 0
    kept_groups = 0
    for tid in sorted(groups):
        grp = groups[tid]
        rewards = [float(x["reward"]) for x in grp]
        if len(rewards) < 2:
            dropped_zero_var += 1
            continue
        mean_r = statistics.fmean(rewards)
        std_r = statistics.pstdev(rewards)
        if std_r < min_std:
            dropped_zero_var += 1
            continue
        kept_groups += 1
        for x, rew in zip(grp, rewards):
            # dr_grpo omits std division (unbiased length/difficulty scaling); cispo normalizes by std.
            adv = (rew - mean_r) if loss_type == "dr_grpo" else (rew - mean_r) / (std_r + 1e-6)
            item = dict(x)
            item["advantage"] = round(adv, 6)
            kept.append(item)

    return kept, {
        "total_groups": len(groups),
        "kept_groups": kept_groups,
        "dropped_zero_var_groups": dropped_zero_var,
        "kept_rollouts": len(kept),
    }


def compute_cispo_step_loss_scalar(
    *,
    logp_new: float,
    logp_old: float,
    logp_ref: float,
    advantage: float,
    beta_kl: float,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
) -> tuple[float, float, float]:
    """Reference scalar CISPO + base reverse-KL objective for unit tests and telemetry."""
    ratio = math.exp(max(-20.0, min(20.0, logp_new - logp_old)))
    clipped_weight = max(1.0 - eps_low, min(1.0 + eps_high, ratio))
    pg_loss = -(clipped_weight * advantage * logp_new)
    # Non-negative Schulman k3 reverse-KL estimator: exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1
    delta = max(-20.0, min(20.0, logp_ref - logp_new))
    kl_k3 = math.exp(delta) - delta - 1.0
    total_loss = pg_loss + beta_kl * kl_k3
    return total_loss, kl_k3, ratio


def update_adaptive_kl_beta(
    current_beta: float,
    observed_kl: float,
    *,
    kl_low: float = 0.015,
    kl_high: float = 0.030,
    beta_min: float = 0.02,
    beta_max: float = 1.0,
) -> float:
    """Keep KL inside [0.015, 0.030] while strictly respecting anti-Qwen4 ceiling beta_max <= 1.0."""
    if observed_kl > kl_high:
        return min(beta_max, current_beta * 1.25)
    if observed_kl < kl_low:
        return max(beta_min, current_beta * 0.85)
    return min(beta_max, max(beta_min, current_beta))


def build_vllm_serve_command(
    model_dir: str,
    *,
    port: int = 8000,
    max_model_len: int = 32768,
    max_num_seqs: int = 64,
    enable_mtp: bool = True,
) -> list[str]:
    """Build exact H200 vLLM nightly serve command with #78 --dtype bfloat16 fix."""
    cmd = [
        "vllm", "serve", model_dir,
        "--dtype", "bfloat16",
        "--tokenizer-mode", "mistral",
        "--config-format", "mistral",
        "--load-format", "mistral",
        "--language-model-only",
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--reasoning-parser", "mistral",
        "--tool-call-parser", "mistral",
        "--enable-auto-tool-choice",
        "--port", str(port),
    ]
    if enable_mtp:
        cmd += ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}']
    return cmd


def scale_lora_b_named_params(named_params: list[tuple[str, Any]], scale: float) -> int:
    """Scale every trainable lora_B tensor in-place by `scale` (returns number of tensors scaled)."""
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"init_lora_scale must be finite and >= 0.0, got {scale}")
    scaled = 0
    for name, param in named_params:
        if "lora_B" in name:
            if hasattr(param, "mul_"):
                param.mul_(scale)
            else:
                for i in range(len(param)):
                    param[i] *= scale
            scaled += 1
    return scaled


def build_round_plan(args: argparse.Namespace) -> dict[str, Any]:
    verify_reward_ordering_invariant()
    if args.beta_max > 1.0:
        raise ValueError(f"beta_max={args.beta_max} violates anti-Qwen4 ceiling (<= 1.0)")
    if not (0.20 <= args.replay_ratio <= 0.30):
        raise ValueError(f"replay_ratio={args.replay_ratio} violates locked [0.20, 0.30] band")
    if args.round_id < 1 or args.round_id > 3:
        raise ValueError(f"round_id must be in 1..3, got {args.round_id}")
    if not math.isfinite(args.init_lora_scale) or args.init_lora_scale < 0.0:
        raise ValueError(f"init_lora_scale must be finite and >= 0.0, got {args.init_lora_scale}")

    params = load_params(params_path=args.params, model_dir=args.model_dir)
    blocks = build_topology(params)
    targets = expected_lossless_dense_targets(params, blocks)
    target_re = build_unsloth_target_regex(params, blocks)
    total_params = sum(args.rank * (s.out_features + s.in_features) for s in targets.values())
    opsd_weight = args.opsd_weight if args.round_id >= 2 else 0.0
    use_warmstart = bool(args.init_adapter) and args.init_lora_scale > 0.0

    return {
        "stage": f"stage2_online_rlvr_round_{args.round_id}",
        "model": str(args.model),
        "init_adapter": str(args.init_adapter) if use_warmstart else None,
        "init_lora_scale": args.init_lora_scale,
        "init_mode": "scaled_peft_warmstart" if use_warmstart else "fresh_from_base",
        "replay_jsonl": str(args.replay_jsonl) if args.replay_jsonl else None,
        "out_dir": str(args.out_dir),
        "rollout_engine": {
            "backend": "vllm_nightly_sm90_hardlinked_overlay",
            "dtype": "bfloat16",
            "overlay_strategy": "merge_dense_overlay.py (hardlink 44.6 GiB MXFP4 shards, merge 152 BF16 dense + fresh qscale)",
            "vllm_cmd": build_vllm_serve_command(
                "/workspace/merged_overlay",
                max_model_len=min(65536, args.max_seq_len + 16384),
                max_num_seqs=64,
            ),
            "language_model_only": True,
            "max_model_len": 65536,
            "max_num_seqs": 64,
            "group_size_G": args.group_size,
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "reasoning_effort": "low",
                "max_tokens": 16384,
            },
            "frontier_band": [0.15, 0.70],
            "drop_solved_ge": 0.80,
            "replay_ratio": args.replay_ratio,
        },
        "policy_update": {
            "framework": "unsloth_packed_mxfp4_cispo_with_replay",
            "loss_type": args.loss_type,
            "steps": args.steps,
            "lr": args.lr,
            "max_seq_len": args.max_seq_len,
            "lora_dtype": "float32",
            "rank": args.rank,
            "lora_alpha": args.alpha,
            "target_modules_regex": target_re,
            "expected_target_matrices": len(targets),
            "expected_trainable_params": total_params,
            "kl_anchor_mode": "disable_adapter_zero_extra_vram",
            "kl_target_range": [0.015, 0.030],
            "beta_init": args.beta_init,
            "beta_max": args.beta_max,
            "eps_low": 0.20,
            "eps_high": args.eps_high,
            "verified_opsd_weight": opsd_weight,
            "replay_loss_weight": args.replay_ratio,
        },
        "reward_spec": {
            "r_task_pass": 1.0,
            "r_task_partial_max": 0.35,
            "r_think_threshold_tok": CODING_THINK_THRESHOLD_TOK,
            "r_think_math_exempt": True,
            "r_think_penalty_cap": -0.25,
            "r_spiral_grace_steps": 4,
            "r_spiral_penalty_cap": -0.20,
            "r_schema_per_error": -0.10,
            "r_hack_override": -1.0,
            "ordering_invariant_verified": True,
        },
        "hard_gates": {
            "deploy_kl_max": 0.025,
            "mid_train_stop_if_round1_below_pp": 3.0,
            "mid_train_stop_if_round1_tok_ratio_above": 0.75,
            "aime2025_max_drop_problems": 2,
        },
    }


def run_rlvr_policy_update(plan: dict[str, Any], args: argparse.Namespace) -> int:
    """Execute on-policy CISPO/dr_grpo + base reverse-KL + 25% replay update on 1x H200."""
    os.environ["UNSLOTH_MXFP4_KEEP_PACKED"] = "1"
    os.environ.setdefault("UNSLOTH_NEMOCHONK_CACHE", "/workspace/unsloth_nemochonk_cache")

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    raw_rollouts = [
        json.loads(ln)
        for ln in args.rollouts_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    adv_rollouts, grp_stats = compute_group_advantages(raw_rollouts, loss_type=args.loss_type)
    if not adv_rollouts:
        raise RuntimeError(f"No informative non-zero-variance rollout groups found: {grp_stats}")

    replay_rows: list[dict[str, Any]] = []
    if args.replay_jsonl and args.replay_jsonl.is_file():
        replay_rows = [
            json.loads(ln)
            for ln in args.replay_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    if not replay_rows:
        raise RuntimeError("--replay-jsonl with locked 25% general/math/canary replay is required for RLVR")

    params = load_params(params_path=args.params, model_dir=args.model_dir or Path(args.model))
    blocks = build_topology(params)
    expected_params = plan["policy_update"]["expected_trainable_params"]

    model, tok = FastLanguageModel.from_pretrained(
        str(args.model),
        max_seq_length=args.max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    if args.init_adapter and args.init_adapter.is_dir() and args.init_lora_scale > 0.0:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        if args.init_lora_scale != 1.0:
            with torch.no_grad():
                n_scaled = scale_lora_b_named_params(
                    [(n, p) for n, p in model.named_parameters() if p.requires_grad],
                    float(args.init_lora_scale),
                )
            print(f"[RLVR INIT] Scaled {n_scaled} lora_B tensors by {args.init_lora_scale:g}", flush=True)
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.0,
            target_modules=plan["policy_update"]["target_modules_regex"],
            use_gradient_checkpointing="unsloth",
        )
        print("[RLVR INIT] Fresh r=%d adapter initialized directly from Base" % args.rank, flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    routed = [n for n, p in model.named_parameters() if p.requires_grad and ".experts." in n]
    if routed:
        raise RuntimeError(f"FATAL: routed MXFP4 experts trainable: {routed[:3]}")
    if n_trainable != expected_params:
        raise RuntimeError(f"FATAL: trainable={n_trainable:,} != expected={expected_params:,}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    beta_kl = float(args.beta_init)
    grad_accum = max(1, args.grad_accum)
    model.train()

    def seq_logprobs_and_mask(messages: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if not isinstance(ids, list):
            ids = ids["input_ids"] if "input_ids" in ids else list(ids)
        ids = ids[: args.max_seq_len]
        mask = [0] * len(ids)
        prev = 0
        for idx, m in enumerate(messages):
            sub = tok.apply_chat_template(messages[: idx + 1], tokenize=True, add_generation_prompt=False)
            if not isinstance(sub, list):
                sub = sub["input_ids"] if "input_ids" in sub else list(sub)
            end = min(len(sub), len(ids))
            if m.get("role") == "assistant" and end > prev:
                pre = tok.apply_chat_template(messages[:idx], tokenize=True, add_generation_prompt=True)
                if not isinstance(pre, list):
                    pre = pre["input_ids"] if "input_ids" in pre else list(pre)
                start = min(max(prev, len(pre)), end)
                for p in range(start, end):
                    mask[p] = 1
            prev = end
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        lbl = torch.tensor([ids], dtype=torch.long, device="cuda")
        msk = torch.tensor([mask], dtype=torch.float32, device="cuda")
        return inp, lbl, msk

    def token_logp(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    rl_idx = 0
    rep_idx = 0
    n_rl = len(adv_rollouts)
    n_rep = len(replay_rows)

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        step_pg = 0.0
        step_kl = 0.0
        step_rep = 0.0
        n_rl_micro = max(1, int(round(grad_accum * (1.0 - args.replay_ratio))))
        n_rep_micro = max(1, grad_accum - n_rl_micro)
        total_micro = n_rl_micro + n_rep_micro

        # RLVR on-policy micro-batches (CISPO / dr_grpo + base reverse-KL anchor via disable_adapter)
        for _ in range(n_rl_micro):
            item = adv_rollouts[rl_idx % n_rl]
            rl_idx += 1
            inp, lbl, msk = seq_logprobs_and_mask(item["messages"])
            shift_m = msk[:, 1:]
            denom = shift_m.sum().clamp_min(1.0)
            with torch.no_grad():
                with model.disable_adapter():
                    ref_logits = model(input_ids=inp).logits
                    logp_ref = token_logp(ref_logits, lbl)
            pi_logits = model(input_ids=inp).logits
            logp_pi = token_logp(pi_logits, lbl)
            logp_old = logp_pi.detach()
            ratio = torch.exp((logp_pi - logp_old).clamp(-20.0, 20.0))
            adv = float(item["advantage"])
            if args.loss_type == "cispo":
                w_clip = torch.clamp(ratio, 1.0 - 0.20, 1.0 + args.eps_high).detach()
                pg = -((w_clip * adv * logp_pi) * shift_m).sum() / denom
            else:
                pg = -((ratio * adv) * shift_m).sum() / denom
            delta = (logp_ref - logp_pi).clamp(-20.0, 20.0)
            kl_k3 = ((torch.exp(delta) - delta - 1.0) * shift_m).sum() / denom
            loss = (pg + beta_kl * kl_k3) / total_micro
            loss.backward()
            step_pg += float(pg.item()) / n_rl_micro
            step_kl += float(kl_k3.item()) / n_rl_micro

        # Locked 25% replay SFT micro-batches (protects 96.67% AIME2025 + refusal canaries)
        for _ in range(n_rep_micro):
            rep = replay_rows[rep_idx % n_rep]
            rep_idx += 1
            inp, lbl, msk = seq_logprobs_and_mask(rep["messages"])
            shift_m = msk[:, 1:]
            denom = shift_m.sum().clamp_min(1.0)
            rep_logits = model(input_ids=inp).logits
            rep_nll = -(token_logp(rep_logits, lbl) * shift_m).sum() / denom
            (rep_nll / total_micro).backward()
            step_rep += float(rep_nll.item()) / n_rep_micro

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        beta_kl = update_adaptive_kl_beta(beta_kl, step_kl, beta_max=args.beta_max)
        rec = {
            "step": step,
            "pg_loss": round(step_pg, 5),
            "kl_k3": round(step_kl, 5),
            "replay_nll": round(step_rep, 5),
            "beta_kl": round(beta_kl, 4),
            "grad_norm": round(gn, 4),
        }
        history.append(rec)
        print(f"[RLVR r{args.round_id} step {step}/{args.steps}] {rec}", flush=True)

    peft_out = args.out_dir / "peft_lora"
    ext_out = args.out_dir / "extensa_lora"
    peft_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(peft_out))
    tok.save_pretrained(str(peft_out))
    exp_summary = export_adapter(peft_out, ext_out, params=params)
    assert exp_summary["collisions"] == 0 and exp_summary["skipped_experts"] == 0

    metrics = {
        "stage": plan["stage"],
        "group_stats": grp_stats,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "history": history,
        "export_summary": exp_summary,
    }
    (args.out_dir / "rlvr_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(f"[RLVR r{args.round_id} PASS] export={ext_out} sha={exp_summary['sha256'][:16]}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-2 Online RLVR round planner/runner for NemoChonk Nano LoRA.")
    ap.add_argument("--round-id", type=int, default=1, choices=(1, 2, 3), help="Online RLVR round (1..3)")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="Base model path/ID")
    ap.add_argument("--init-adapter", type=Path, default=None, help="Starting PEFT LoRA adapter (Stage-1 or prev round)")
    ap.add_argument(
        "--init-lora-scale",
        type=float,
        default=1.0,
        help="Scale factor applied in-place to init adapter lora_B tensors (0.0 starts fresh from Base)",
    )
    ap.add_argument("--rollouts-jsonl", type=Path, default=None, help="bwrap-verified rollout trajectories JSONL")
    ap.add_argument("--replay-jsonl", type=Path, default=None, help="Locked 25%% general/math/canary replay JSONL")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage2-rlvr-r1"), help="Round output dir")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=64, help="LoRA rank (default: 64)")
    ap.add_argument("--alpha", type=int, default=128, help="LoRA alpha (default: 128)")
    ap.add_argument("--steps", type=int, default=45, help="RL steps per round (default: 45)")
    ap.add_argument("--grad-accum", type=int, default=8, help="Micro-batches per optimizer step (default: 8)")
    ap.add_argument("--lr", type=float, default=1.5e-5, help="RLVR learning rate (default: 1.5e-5)")
    ap.add_argument("--group-size", type=int, default=8, help="Rollouts per task G (default: 8)")
    ap.add_argument("--loss-type", default="cispo", choices=("dr_grpo", "cispo"), help="Policy gradient loss")
    ap.add_argument("--beta-init", type=float, default=0.10, help="Initial reverse-KL beta (default: 0.10)")
    ap.add_argument("--beta-max", type=float, default=1.0, help="Max reverse-KL beta (hard cap <= 1.0)")
    ap.add_argument("--eps-high", type=float, default=0.28, help="Upper clipping epsilon (default: 0.28)")
    ap.add_argument("--max-seq-len", type=int, default=32768, help="Max sequence length (default: 32K)")
    ap.add_argument("--replay-ratio", type=float, default=0.25, help="Locked replay ratio (0.20..0.30)")
    ap.add_argument("--opsd-weight", type=float, default=0.15, help="Verified max-effort OPSD weight (Rounds 2-3)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify reward invariant & emit exact round plan without touching GPU/RunPod/APIs",
    )
    args = ap.parse_args(argv)

    plan = build_round_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    if args.rollouts_jsonl is None or not args.rollouts_jsonl.is_file():
        raise SystemExit(
            "Execution requires pre-verified --rollouts-jsonl from a provisioned SM90 host "
            "(or pass --dry-run to validate the plan offline with $0 spend)."
        )
    return run_rlvr_policy_update(plan, args)


if __name__ == "__main__":
    sys.exit(main())
