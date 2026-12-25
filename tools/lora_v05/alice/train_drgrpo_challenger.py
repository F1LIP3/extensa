#!/usr/bin/env python3
"""CHALLENGER v05 trainer: 1-epoch 40-pair attention-only Dr.GRPO + DAPO Clip-Higher.

Compute acknowledgment:
  Designed for Leiden University ALICE HPC (2x NVIDIA A100 80GB, ~160 GiB host RAM,
  CPU-offloaded Layer-2 PLE table, manual Slurm submission only — zero polling).

Runs 1 strict epoch on the EXACT SAME Electra rollout pool as train_entropo_dpo.py
to avoid multi-epoch off-policy drift on frozen rollouts:
  - Strictly 40 full-attention LoRA pairs (self_attn.{q,k,v,o}_proj on layers
    {3,7,11,15,19,23,27,31,35,39}, r=32, alpha=64, ~6.88M params, ~13.1 MiB BF16).
  - Unbiased Dr.GRPO advantage A_i = clip(R_i - mean(R), -1.5, 1.5).
  - DAPO asymmetric Clip-Higher: eps_low = 0.20, eps_high = 0.28, L_const = 4096.
  - Exact full-vocab forward-KL anchor to base: KL* = 0.006, ceiling <= 0.010.
  - Unmasked native Qwen4 <think>...</think> tokens; per-effort equal weighting.

Supports --dry-run / --validate-only without PyTorch or a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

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
    validate_lora_export,
    build_peft_config_dict,
    compute_equal_effort_weights,
    expected_target_module_names,
)
from distillation import (  # noqa: E402
    count_trajectory_thinking_tokens,
    shape_thinking_reward,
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
) -> tuple[float, float, bool]:
    """Compute scalar DAPO Clip-Higher PPO surrogate for one assistant token."""
    diff = max(-20.0, min(20.0, logp_cur - logp_old))
    rho = math.exp(diff)
    lo = 1.0 - eps_low
    hi = 1.0 + eps_high
    clipped_rho = max(lo, min(hi, rho))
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


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    target_names = assert_attention_only_40_pairs(expected_target_module_names())
    groups = _load_groups(args.data, limit=args.max_groups)
    all_trajs = []
    for g in groups:
        for t in g["trajectories"]:
            all_trajs.append(t)
    efforts = [str(g["effort"]) for g in groups]
    effort_counts: dict[str, int] = {}
    for e in efforts:
        effort_counts[e] = effort_counts.get(e, 0) + 1
    weights = compute_equal_effort_weights(efforts, max_weight=3.0)
    steps = max(1, len(all_trajs) // max(1, args.global_batch))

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
        "l_const": args.l_const,
        "thinking_lambda": getattr(args, "thinking_lambda", 0.0001),
        "thinking_target_budget": getattr(args, "thinking_target_budget", 0),
        "thinking_cap": getattr(args, "thinking_cap", 0),
        "lr": args.lr,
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


def _save_atomic_checkpoint(model: Any, optimizer: Any, beta_ctrl: BetaController, step: int, out_dir: Path) -> Path:
    ckpt_dir = out_dir / f"ckpt-{step:05d}"
    tmp_dir = out_dir / f".ckpt-{step:05d}.tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir))
    cfg_path = tmp_dir / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    validate_lora_export(tmp_dir)
    (tmp_dir / "trainer_state.json").write_text(
        json.dumps({"step": step, "beta_ctrl": beta_ctrl.state_dict()}, indent=2) + "\n",
        encoding="utf-8",
    )
    import torch
    torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)
    return ckpt_dir


def _run_gpu_training(args: argparse.Namespace, plan: dict[str, Any]) -> int:
    try:
        import torch
        import torch.nn.functional as F
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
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

    if args.trl_logps:
        from trl.trainer.utils import selective_log_softmax

    model_path = args.model_dir or os.environ.get("MODEL_DIR", BASE_MODEL_ID)
    # tokenizer-compat + its chat template, loaded explicitly (same rendering as extensa serve).
    tokenizer = load_tokenizer(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="balanced",
        max_memory={0: "72GiB", 1: "72GiB", "cpu": "140GiB"},
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=False,
        target_modules=TARGET_MODULES_REGEX,
    )
    if args.init_adapter:
        validate_lora_export(args.init_adapter)
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, lora_cfg)
    model.train()
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert_attention_only_40_pairs(trainable_names)

    # Optional Round-2 frozen ref_old adapter (Round 1 reuses disable_adapter()).
    has_ref_old = bool(args.ref_old_adapter)
    if has_ref_old:
        model.load_adapter(args.ref_old_adapter, adapter_name="ref_old", is_trainable=False)
        model.set_adapter("default")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    beta_ctrl = BetaController(target_kl=args.target_kl, beta_init=args.beta_kl_init)
    groups = _load_groups(args.data, limit=args.max_groups)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    def _encode_traj(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, effort: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Template-rendered ids with labels from the {% generation %} assistant mask."""
        ids, labels = encode_trajectory(tokenizer, messages, tools, effort, max_len=args.max_seq_len)
        return (
            torch.tensor([ids], dtype=torch.long, device=model.device),
            torch.tensor([labels], dtype=torch.long, device=model.device),
        )

    group_weights = compute_equal_effort_weights([str(g["effort"]) for g in groups], max_weight=3.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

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
        # Normalize accumulated gradients accurately for both full and trailing partial batches.
        renorm = float(args.global_batch) / max(1e-9, weight_accum)
        if abs(renorm - 1.0) > 1e-6:
            for p in trainable_params:
                if p.grad is not None:
                    p.grad.mul_(renorm)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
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

    print(f"[drgrpo] starting 1-epoch run ({EXPECTED_PAIR_COUNT} attn pairs, eps={args.eps_low}/{args.eps_high})", flush=True)
    for group, w_eff in zip(groups, group_weights):
        if stop_flag["requested"]:
            break
        trajs = group["trajectories"]
        encoded_group = [
            _encode_traj(
                traj["messages"], traj.get("tools", group.get("tools")),
                str(traj.get("effort", group["effort"])),
            )
            for traj in trajs
        ]
        thinking_counts = [count_trajectory_thinking_tokens(t["messages"]) for t in trajs]
        raw_rewards = [float(t.get("v_exec", 0)) for t in trajs]
        shaped_rewards = [
            shape_thinking_reward(
                raw, thinking, args.thinking_lambda,
                args.thinking_target_budget, args.thinking_cap,
            )
            for raw, thinking in zip(raw_rewards, thinking_counts)
        ]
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
            if stop_flag["requested"]:
                break
            ids, lbl = encoded
            logits = model(input_ids=ids).logits[:, :-1, :]
            # Under device_map="balanced" on 2xA100, embeddings live on cuda:0 while lm_head (logits)
            # lives on cuda:1; align labels and reference logits explicitly to logits.device.
            shift_labels = lbl[:, 1:].to(logits.device)
            valid_pos = (shift_labels[0] != -100).nonzero(as_tuple=False).squeeze(-1)
            n_tok = int(valid_pos.numel())
            if not n_tok:
                raise ValueError("no supervised tokens remain after truncation")

            with torch.no_grad(), model.disable_adapter():
                base_logits = model(input_ids=ids).logits[:, :-1, :].to(logits.device)
            if has_ref_old:
                model.set_adapter("ref_old")
                with torch.no_grad():
                    old_logits = model(input_ids=ids).logits[:, :-1, :].to(logits.device)
                model.set_adapter("default")
            else:
                old_logits = base_logits

            pg_sum = logits.new_zeros((), dtype=torch.float32)
            kl_sum = logits.new_zeros((), dtype=torch.float32)
            n_clipped = 0
            for s in range(0, int(valid_pos.numel()), args.kl_chunk):
                idx = valid_pos[s: s + args.kl_chunk]
                sl = logits[0, idx, :].float()
                bl = base_logits[0, idx, :].float()
                ol = old_logits[0, idx, :].float()
                tgt = shift_labels[0, idx]
                lsm = F.log_softmax(sl, dim=-1)
                blsm = F.log_softmax(bl, dim=-1)
                olsm = blsm if not has_ref_old else F.log_softmax(ol, dim=-1)
                cur_lp = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                old_lp = (selective_log_softmax(ol, tgt) if args.trl_logps else
                          olsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1))
                rho = torch.exp(torch.clamp(cur_lp - old_lp, -20.0, 20.0))
                rho_clip = torch.clamp(rho, 1.0 - args.eps_low, 1.0 + args.eps_high)
                surr1 = rho * adv
                surr2 = rho_clip * adv
                pg_sum = pg_sum - torch.minimum(surr1, surr2).sum()
                n_clipped += int((surr2 < surr1).sum().item())
                kl_sum = kl_sum + (blsm.exp() * (blsm - lsm)).sum(dim=-1).sum()

            # Sum token losses over a group, then divide by all active group tokens.
            # The trajectory-count multiplier preserves the existing group weighting
            # while removing per-sequence length bias.
            pg_loss = pg_sum * (len(trajs) / float(group_active_tokens))
            kl_loss = kl_sum / float(n_tok)
            total = (pg_loss + beta_ctrl.beta * kl_loss) * scale
            total.backward()

            accum += 1
            weight_accum += w_eff
            kl_accum += w_eff * float(kl_loss.item())
            loss_accum += w_eff * float((pg_loss + beta_ctrl.beta * kl_loss).item())
            clip_accum += w_eff * (n_clipped / float(n_tok))
            thinking_accum += w_eff * thinking_tokens
            raw_reward_accum += w_eff * raw_reward
            shaped_reward_accum += w_eff * shaped_reward
            token_loss_accum += float(pg_sum.detach().item())
            active_token_accum += n_tok

            if accum >= args.global_batch:
                if _flush_step():
                    stop_flag["requested"] = True
                    break

    # Flush any trailing partial accumulation batch before saving the final checkpoint.
    if accum > 0 and not stop_flag["requested"]:
        stop_flag["requested"] = _flush_step()

    final_dir = _save_atomic_checkpoint(model, optimizer, beta_ctrl, global_step, args.out_dir)
    print(f"[drgrpo] saved final checkpoint to {final_dir}", flush=True)
    return 1 if args.fail_on_stop and stop_flag["requested"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="Input grpo_groups.jsonl from generate_rollouts.py")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/v05_drgrpo_1ep"))
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--ref-old-adapter", default="", help="Optional frozen R1 adapter path for Round 2")
    ap.add_argument("--eps-low", type=float, default=EPS_LOW)
    ap.add_argument("--eps-high", type=float, default=EPS_HIGH)
    ap.add_argument("--l-const", type=int, default=L_CONST)
    ap.add_argument("--thinking-lambda", type=float, default=0.0001)
    ap.add_argument("--thinking-target-budget", type=int, default=0,
                    help="Optional free thinking-token budget before shaping begins")
    ap.add_argument("--thinking-cap", type=int, default=0,
                    help="Optional cap on charged thinking tokens (0 disables the cap)")
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--target-kl", type=float, default=TARGET_KL)
    ap.add_argument("--kl-ceiling", type=float, default=KL_CEILING)
    ap.add_argument("--beta-kl-init", type=float, default=0.15)
    ap.add_argument("--global-batch", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=28672)
    ap.add_argument("--kl-chunk", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-groups", type=int, default=0)
    ap.add_argument("--dry-run", "--validate-only", dest="dry_run", action="store_true")
    ap.add_argument("--init-adapter", type=Path, help="Train this adapter with the original base as KL reference")
    ap.add_argument("--trl-logps", action="store_true", help="Use TRL selective log probabilities for the frozen reference")
    ap.add_argument("--fail-on-stop", action="store_true", help="Block dependent jobs on interruption or early stop")
    args = ap.parse_args()
    if args.thinking_lambda < 0 or args.thinking_target_budget < 0 or args.thinking_cap < 0:
        ap.error("thinking lambda, target budget, and cap must be nonnegative")

    plan = build_training_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return _run_gpu_training(args, plan)


if __name__ == "__main__":
    sys.exit(main())
