#!/usr/bin/env python3
"""CHALLENGER v05 trainer: 1-epoch 40-pair attention-only Dr.GRPO + DAPO Clip-Higher (opt-in CISPO).

Compute acknowledgment:
  Designed for Leiden University ALICE HPC (2x NVIDIA A100 80GB, ~160 GiB host RAM,
  CPU-offloaded Layer-1 PLE N-gram table, manual Slurm submission only — zero polling).

Runs 1 strict epoch on the EXACT SAME rollout pool as train_entropo_dpo.py
to avoid multi-epoch off-policy drift on frozen rollouts:
  - Strictly 40 full-attention LoRA pairs (self_attn.{q,k,v,o}_proj on layers
    {3,7,11,15,19,23,27,31,35,39}, r=32, alpha=64, ~6.88M params, ~13.1 MiB BF16).
  - Unbiased Dr.GRPO advantage A_i = clip(R_i - mean(R), -1.5, 1.5) over grace-zone rewards.
  - DAPO asymmetric Clip-Higher: eps_low = 0.20, eps_high = 0.28 (or opt-in --cispo).
  - Strict group-boundary gradient flush (default global_batch=24 = 4 groups x 6 rollouts).
  - Manual-VJP chunked lm_head projection (chunk=128, vocab=248320; ~0.60 GiB logit peak).
  - Exact full-vocab forward-KL anchor to base: KL* = 0.006, ceiling <= 0.010.
  - Unmasked native Qwen4 <think>...</think> tokens; per-effort equal weighting.

Supports --dry-run / --validate-only without PyTorch or a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import sanitize_adapter  # noqa: E402
from chat_encoding import encode_trajectory, load_tokenizer  # noqa: E402
from common import (  # noqa: E402
    BASE_MODEL_ID,
    EXPECTED_PAIR_COUNT,
    KL_CEILING,
    LORA_ALPHA,
    LORA_R,
    TARGET_KL,
    TARGET_MODULES_REGEX,
    BetaController,
    assert_attention_only_40_pairs,
    build_peft_config_dict,
    compute_equal_effort_weights,
    expected_target_module_names,
    validate_lora_export,
)
from distillation import (  # noqa: E402
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_LORA_SEED,
    DEFAULT_MAX_SEQ_LEN,
    QWEN4_VOCAB_SIZE,
    build_cpu_ple_device_map,
    chunked_dapo_hidden_backward_torch,
    forward_hidden_states,
    order_training_groups,
    resolve_trajectory_reward,
    seed_lora_init,
    warmup_cosine_lr_multiplier,
)

EPS_LOW = 0.20
EPS_HIGH = 0.28
L_CONST = 4096


def drgrpo_token_surrogate(
    logp_cur: float,
    logp_old: float,
    advantage: float,
    eps_low: float = EPS_LOW,
    eps_high: float = EPS_HIGH,
    cispo: bool = False,
) -> tuple[float, float, bool]:
    """Compute scalar DAPO Clip-Higher (or CISPO) surrogate for one assistant token."""
    diff = max(-20.0, min(20.0, logp_cur - logp_old))
    rho = math.exp(diff)
    lo = 1.0 - eps_low
    hi = 1.0 + eps_high
    clipped_rho = max(lo, min(hi, rho))
    if cispo:
        was_clipped = (rho < lo) or (rho > hi)
        return -(clipped_rho * advantage * logp_cur), rho, was_clipped
    unclipped = rho * advantage
    clipped = clipped_rho * advantage
    was_clipped = clipped < unclipped
    return -min(unclipped, clipped), rho, was_clipped


def dapo_per_token_loss(token_loss_sums: list[float], active_tokens: list[int]) -> float:
    """DAPO normalization: normalize the summed token losses by active tokens."""
    denominator = sum(active_tokens)
    if len(token_loss_sums) != len(active_tokens) or denominator <= 0:
        raise ValueError("loss sums and positive active-token counts must align")
    return sum(token_loss_sums) / denominator


def _load_groups(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    groups = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            groups.append(json.loads(line))
            if limit and len(groups) >= limit:
                break
    if not groups:
        raise ValueError(f"no GRPO groups found in {path}")
    for i, g in enumerate(groups):
        if not g.get("trajectories") or "effort" not in g:
            raise ValueError(f"group {i} missing trajectories or effort")
    return groups


def _count_group_aligned_steps(groups: list[dict[str, Any]], global_batch: int) -> int:
    steps = 0
    accum = 0
    target = max(1, int(global_batch))
    for g in groups:
        accum += len(g["trajectories"])
        if accum >= target:
            steps += 1
            accum = 0
    if accum > 0:
        steps += 1
    return max(1, steps)


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    target_names = assert_attention_only_40_pairs(expected_target_module_names())
    groups = _load_groups(args.data, limit=args.max_groups)
    all_trajs = [t for g in groups for t in g["trajectories"]]
    efforts = [str(g["effort"]) for g in groups]
    effort_counts: dict[str, int] = {}
    for e in efforts:
        effort_counts[e] = effort_counts.get(e, 0) + 1
    weights = compute_equal_effort_weights(efforts, max_weight=3.0)
    steps = _count_group_aligned_steps(groups, args.global_batch)

    return {
        "trainer": "drgrpo_dapo_challenger_1epoch",
        "base_model_id": BASE_MODEL_ID,
        "peft_config": build_peft_config_dict(),
        "target_pair_count": len(target_names),
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "target_modules_regex": TARGET_MODULES_REGEX,
        "unmasked_native_think": True,
        "epochs": 1,  # Strict 1-epoch cap to avoid stale offline importance ratios.
        "eps_low": args.eps_low,
        "eps_high": args.eps_high,
        "cispo": bool(getattr(args, "cispo", False)),
        "l_const": args.l_const,
        "thinking_lambda": getattr(args, "thinking_lambda", 0.0001),
        "thinking_target_budget": getattr(args, "thinking_target_budget", 0),
        "thinking_cap": getattr(args, "thinking_cap", 0),
        "reward_source": "grace_zone_reward_when_present",
        "group_boundary_flush": True,
        "cpu_ple_offload": True,
        "manual_vjp_chunked_backward": True,
        "vocab_size": QWEN4_VOCAB_SIZE,
        "lr": args.lr,
        "lr_schedule": "10pct_linear_warmup_cosine_min_0.1",
        "seed": int(getattr(args, "seed", DEFAULT_LORA_SEED)),
        "target_kl": args.target_kl,
        "kl_ceiling": args.kl_ceiling,
        "global_batch": args.global_batch,
        "max_seq_len": args.max_seq_len,
        "kl_chunk": args.kl_chunk,
        "num_groups": len(groups),
        "num_trajectories": len(all_trajs),
        "effort_counts": effort_counts,
        "effort_weight_range": [round(min(weights), 4), round(max(weights), 4)],
        "total_optimizer_steps": steps,
    }


def _save_atomic_checkpoint(
    model: Any,
    optimizer: Any,
    beta_ctrl: BetaController,
    step: int,
    out_dir: Path,
) -> Path:
    ckpt_dir = out_dir / f"ckpt-{step:05d}"
    tmp_dir = out_dir / f".ckpt-{step:05d}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir), selected_adapters=["default"])
    cfg_path = tmp_dir / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    scan = sanitize_adapter.scan_path(tmp_dir, fix=True, check_lora_spec=True)
    if not scan["passed"]:
        raise RuntimeError(f"DAPO checkpoint failed sanitize_adapter check: {scan}")
    validate_lora_export(tmp_dir)
    (tmp_dir / "trainer_state.json").write_text(
        json.dumps({"step": step, "beta_ctrl": beta_ctrl.state_dict()}, indent=2) + "\n",
        encoding="utf-8",
    )
    import torch

    torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)
    return ckpt_dir


def _run_gpu_training(args: argparse.Namespace, plan: dict[str, Any]) -> int:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(f"ERROR: GPU training requires torch, transformers, and peft ({exc})", file=sys.stderr)
        print("Use --dry-run / --validate-only on machines without the ALICE conda env.", file=sys.stderr)
        return 2

    stop_flag = {"requested": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"[signal] received {signum}; stopping cleanly after current step", flush=True)
        stop_flag["requested"] = True

    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    selective_log_softmax_fn = None
    if args.trl_logps:
        from trl.trainer.utils import selective_log_softmax as selective_log_softmax_fn

    model_path = args.model_dir or os.environ.get("MODEL_DIR", BASE_MODEL_ID)
    # tokenizer-compat + its chat template, loaded explicitly (same rendering as extensa serve).
    tokenizer = load_tokenizer(model_path)
    device_map = build_cpu_ple_device_map(model_path)
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=False,
        target_modules=TARGET_MODULES_REGEX,
    )
    seed_lora_init(args.seed)
    if args.init_adapter:
        validate_lora_export(args.init_adapter)
        model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(base, lora_cfg)
    model.train()
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert_attention_only_40_pairs(trainable_names)

    # Optional Round-2 frozen ref_old adapter (Round 1 reuses disable_adapter()).
    has_ref_old = bool(args.ref_old_adapter)
    if has_ref_old:
        model.load_adapter(args.ref_old_adapter, adapter_name="ref_old", is_trainable=False)
        model.set_adapter("default")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    groups = order_training_groups(_load_groups(args.data, limit=args.max_groups), seed=args.seed)
    total_steps = _count_group_aligned_steps(groups, args.global_batch)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: warmup_cosine_lr_multiplier(s, total_steps, warmup_frac=0.10, min_lr_ratio=0.10),
    )
    beta_ctrl = BetaController(target_kl=args.target_kl, beta_init=args.beta_kl_init)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    core = model.get_base_model()
    input_device = core.get_input_embeddings().weight.device
    head = core.get_output_embeddings()

    def _encode_traj(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        effort: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Template-rendered ids with labels from the {% generation %} assistant mask."""
        ids, labels = encode_trajectory(tokenizer, messages, tools, effort, max_len=args.max_seq_len)
        return (
            torch.tensor([ids], dtype=torch.long, device=input_device),
            torch.tensor([labels], dtype=torch.long),
        )

    group_weights = compute_equal_effort_weights([str(g["effort"]) for g in groups], max_weight=3.0)

    global_step = 0
    accum = 0
    weight_accum = 0.0
    kl_accum = 0.0
    loss_accum = 0.0
    clip_accum = 0.0
    thinking_accum = 0.0
    raw_reward_accum = 0.0
    shaped_reward_accum = 0.0
    token_loss_accum = 0.0
    active_token_accum = 0
    t_start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    def _flush_step() -> bool:
        nonlocal global_step, accum, weight_accum, kl_accum, loss_accum, clip_accum
        nonlocal thinking_accum, raw_reward_accum, shaped_reward_accum, token_loss_accum, active_token_accum
        if accum <= 0:
            return False
        # Normalize accumulated gradients accurately for both full and trailing partial group batches.
        renorm = float(args.global_batch) / max(1e-9, weight_accum)
        if abs(renorm - 1.0) > 1e-6:
            for p in trainable_params:
                if p.grad is not None:
                    p.grad.mul_(renorm)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        denom = max(1e-9, weight_accum)
        mean_kl = kl_accum / denom
        mean_loss = loss_accum / denom
        clip_frac = clip_accum / denom
        new_beta = beta_ctrl.update(mean_kl)
        rec = {
            "step": global_step,
            "accum_trajs": accum,
            "loss": round(mean_loss, 6),
            "kl": round(mean_kl, 6),
            "clip_frac": round(clip_frac, 4),
            "cispo": bool(args.cispo),
            "lr": round(current_lr, 10),
            "mean_thinking_tokens": round(thinking_accum / denom, 3),
            "raw_reward": round(raw_reward_accum / denom, 6),
            "shaped_reward": round(shaped_reward_accum / denom, 6),
            "per_token_loss": round(token_loss_accum / max(1, active_token_accum), 6),
            "beta_kl": round(new_beta, 4),
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        accum = 0
        weight_accum = 0.0
        kl_accum = 0.0
        loss_accum = 0.0
        clip_accum = 0.0
        thinking_accum = 0.0
        raw_reward_accum = 0.0
        shaped_reward_accum = 0.0
        token_loss_accum = 0.0
        active_token_accum = 0
        if global_step % args.save_every == 0:
            _save_atomic_checkpoint(model, optimizer, beta_ctrl, global_step, args.out_dir)
        if mean_kl > args.kl_ceiling or clip_frac > 0.25:
            print(f"[early-stop] kl={mean_kl:.5f} clip_frac={clip_frac:.3f}", flush=True)
            return True
        return False

    mode_tag = "CISPO" if args.cispo else "DAPO"
    print(
        f"[drgrpo] starting 1-epoch {mode_tag} run ({EXPECTED_PAIR_COUNT} attn pairs, "
        f"eps={args.eps_low}/{args.eps_high}, global_batch={args.global_batch}, total_steps={total_steps})",
        flush=True,
    )
    for group, w_eff in zip(groups, group_weights):
        if stop_flag["requested"]:
            break
        trajs = group["trajectories"]
        encoded_group = [
            _encode_traj(
                traj["messages"],
                traj.get("tools", group.get("tools")),
                str(traj.get("effort", group["effort"])),
            )
            for traj in trajs
        ]
        resolved = [
            resolve_trajectory_reward(
                t,
                thinking_lambda=args.thinking_lambda,
                thinking_target_budget=args.thinking_target_budget,
                thinking_cap=args.thinking_cap,
            )
            for t in trajs
        ]
        raw_rewards = [r[0] for r in resolved]
        shaped_rewards = [r[1] for r in resolved]
        thinking_counts = [r[2] for r in resolved]
        mean_shaped_reward = sum(shaped_rewards) / max(1, len(shaped_rewards))
        shaped_advantages = [
            max(-1.5, min(1.5, reward - mean_shaped_reward)) for reward in shaped_rewards
        ]
        group_active_tokens = 0
        for _ids, group_labels in encoded_group:
            group_active_tokens += int((group_labels[:, 1:] != -100).sum().item())
        if group_active_tokens <= 0:
            raise ValueError("GRPO group has no supervised assistant tokens")
        scale = w_eff / max(1, args.global_batch)

        for traj, encoded, thinking_tokens, raw_reward, shaped_reward, adv in zip(
            trajs, encoded_group, thinking_counts, raw_rewards, shaped_rewards, shaped_advantages
        ):
            ids, lbl = encoded
            shift_labels = lbl[:, 1:]
            valid_pos = (shift_labels[0] != -100).nonzero(as_tuple=False).squeeze(-1)
            n_tok = int(valid_pos.numel())
            if not n_tok:
                raise ValueError("no supervised tokens remain after truncation")
            target_ids = shift_labels[0].index_select(0, valid_pos).to(head.weight.device)

            with torch.no_grad(), model.disable_adapter():
                base_h = forward_hidden_states(core, ids)
                base_hidden = base_h.index_select(0, valid_pos.to(base_h.device)).to(head.weight.device).detach()
            if has_ref_old:
                model.set_adapter("ref_old")
                with torch.no_grad():
                    old_h = forward_hidden_states(core, ids)
                    old_hidden = old_h.index_select(0, valid_pos.to(old_h.device)).to(head.weight.device).detach()
                model.set_adapter("default")
            else:
                old_hidden = base_hidden

            policy_h = forward_hidden_states(core, ids)
            policy_hidden = policy_h.index_select(0, valid_pos.to(policy_h.device)).to(head.weight.device)

            stats = chunked_dapo_hidden_backward_torch(
                policy_hidden=policy_hidden,
                base_hidden=base_hidden,
                old_hidden=old_hidden,
                lm_head=head,
                target_ids=target_ids,
                advantage=adv,
                eps_low=args.eps_low,
                eps_high=args.eps_high,
                beta_kl=beta_ctrl.beta,
                pg_scale=len(trajs) / float(group_active_tokens),
                kl_scale=1.0 / float(n_tok),
                loss_scale=scale,
                chunk_tokens=args.kl_chunk,
                cispo=args.cispo,
                selective_log_softmax_fn=selective_log_softmax_fn,
            )
            del policy_h, policy_hidden, base_hidden, old_hidden

            accum += 1
            weight_accum += w_eff
            kl_accum += w_eff * stats["kl_mean"]
            loss_accum += w_eff * (stats["pg_loss"] + beta_ctrl.beta * stats["kl_mean"])
            clip_accum += w_eff * (stats["n_clipped"] / float(n_tok))
            thinking_accum += w_eff * thinking_tokens
            raw_reward_accum += w_eff * raw_reward
            shaped_reward_accum += w_eff * shaped_reward
            token_loss_accum += stats["pg_sum"]
            active_token_accum += n_tok

        # Flush STRICTLY at group boundaries so zero-sum advantages within a group are never split.
        if accum >= args.global_batch:
            if _flush_step():
                stop_flag["requested"] = True
                break

    # Flush any trailing partial accumulation batch before saving the final checkpoint.
    if accum > 0 and not stop_flag["requested"]:
        stop_flag["requested"] = _flush_step()

    final_dir = _save_atomic_checkpoint(model, optimizer, beta_ctrl, global_step, args.out_dir)
    print(f"[drgrpo] saved final sanitized checkpoint to {final_dir}", flush=True)
    return 1 if args.fail_on_stop and stop_flag["requested"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="Input grpo_groups.jsonl from generate_rollouts.py")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/v05_drgrpo_1ep"))
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--ref-old-adapter", default="", help="Optional frozen R1 adapter path for Round 2")
    ap.add_argument("--eps-low", type=float, default=EPS_LOW)
    ap.add_argument("--eps-high", type=float, default=EPS_HIGH)
    ap.add_argument("--cispo", action="store_true", help="Opt-in CISPO objective: sg(clip(rho)) * A * logp")
    ap.add_argument("--l-const", type=int, default=L_CONST)
    ap.add_argument("--thinking-lambda", type=float, default=0.0001)
    ap.add_argument("--thinking-target-budget", type=int, default=0,
                    help="Optional free thinking-token budget before shaping begins (fallback if reward absent)")
    ap.add_argument("--thinking-cap", type=int, default=0,
                    help="Optional cap on charged thinking tokens (0 disables the cap; fallback if reward absent)")
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--seed", type=int, default=DEFAULT_LORA_SEED)
    ap.add_argument("--target-kl", type=float, default=TARGET_KL)
    ap.add_argument("--kl-ceiling", type=float, default=KL_CEILING)
    ap.add_argument("--beta-kl-init", type=float, default=0.15)
    ap.add_argument("--global-batch", type=int, default=24, help="Group-aligned batch size (default 24 = 4x6)")
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ap.add_argument("--kl-chunk", type=int, default=DEFAULT_CHUNK_TOKENS)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-groups", type=int, default=0)
    ap.add_argument("--dry-run", "--validate-only", dest="dry_run", action="store_true")
    ap.add_argument("--init-adapter", type=Path, help="Train this adapter with the original base as KL reference")
    ap.add_argument("--trl-logps", action="store_true", help="Use TRL selective log probabilities for the frozen reference")
    ap.add_argument("--fail-on-stop", action="store_true", help="Block dependent jobs on interruption or early stop")
    args = ap.parse_args()
    if args.thinking_lambda < 0 or args.thinking_target_budget < 0 or args.thinking_cap < 0 or args.kl_chunk <= 0:
        ap.error("thinking lambda, target budget, cap must be nonnegative and kl_chunk must be positive")

    plan = build_training_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return _run_gpu_training(args, plan)


if __name__ == "__main__":
    sys.exit(main())
