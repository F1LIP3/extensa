#!/usr/bin/env python3
"""PRIMARY v05 trainer: 40-pair attention-only Iterative EntroPO-DPO + RPO.

Compute acknowledgment:
  Designed for Leiden University ALICE HPC (2x NVIDIA A100 80GB, ~160 GiB host RAM,
  CPU-offloaded Layer-1 PLE N-gram table, manual Slurm submission only — zero polling).

Architecture & objective:
  - Strictly 40 full-attention LoRA pairs (self_attn.{q,k,v,o}_proj on layers
    {3,7,11,15,19,23,27,31,35,39}, r=32, alpha=64, ~6.88M params, ~13.1 MiB BF16).
    ZERO GDN (linear_attn) and ZERO shared_expert/MLP modules.
  - BF16 weights + explicit CPU-PLE offload (~33 GiB/GPU) + gradient checkpointing.
  - Manual-VJP chunked lm_head projection (chunk=128, vocab=248320; ~0.60 GiB logit peak).
  - Unmasked native Qwen4 <think>...</think> tokens (mask only prompt/user/tool = -100).
  - Length-normalized EntroPO-DPO + RPO + exact full-vocab forward-KL anchor:
      L = -log sigmoid(beta_dpo * Delta_len)
          + alpha_rpo * NLL(y_w)
          + beta_kl * KL(pi_base || pi_theta)
          - lambda_h * H(pi_theta)
    with KL* = 0.006 nats/tok and hard early-stop ceiling <= 0.010.
  - Exact two-pass chain-rule backward with Pass-1 cached reference hidden states:
    computes scalar margin Delta_len and caches ref hidden states under no_grad in
    Pass 1, then backpropagates y_w and y_l one sequence at a time in Pass 2a/2b
    with zero redundant reference forward passes.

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
    chunked_dpo_hidden_backward_torch,
    chunked_dpo_hidden_stats_torch,
    forward_hidden_states,
    order_training_groups,
    seed_lora_init,
    warmup_cosine_lr_multiplier,
)


def entropo_dpo_scalars(
    logp_w_cur: float,
    logp_w_ref: float,
    len_w: int,
    logp_l_cur: float,
    logp_l_ref: float,
    len_l: int,
    beta_dpo: float,
    alpha_rpo: float,
    kl_mean: float,
    beta_kl: float,
    entropy_mean: float,
    lambda_h: float,
) -> dict[str, float]:
    """Compute exact length-normalized EntroPO-DPO+RPO loss & chain-rule weights."""
    nw = max(1, len_w)
    nl = max(1, len_l)
    delta_len = (logp_w_cur - logp_w_ref) / nw - (logp_l_cur - logp_l_ref) / nl
    margin = beta_dpo * delta_len
    # Numerically stable softplus(-margin) and sigmoid(-margin)
    if margin >= 0:
        dpo_loss = math.log1p(math.exp(-margin))
        sig_neg = math.exp(-margin) / (1.0 + math.exp(-margin))
    else:
        dpo_loss = -margin + math.log1p(math.exp(margin))
        sig_neg = 1.0 / (1.0 + math.exp(margin))
    nll_w = -logp_w_cur / nw
    total = dpo_loss + alpha_rpo * nll_w + beta_kl * kl_mean - lambda_h * entropy_mean
    # Exact two-pass chain-rule scalar multipliers on per-token mean log-prob:
    #   dL/d(mean_logp_w) = -(beta_dpo * sig_neg + alpha_rpo)
    #   dL/d(mean_logp_l) = +(beta_dpo * sig_neg)
    return {
        "total_loss": total,
        "dpo_loss": dpo_loss,
        "nll_w": nll_w,
        "delta_len": delta_len,
        "sig_neg": sig_neg,
        "coef_w_logp": -(beta_dpo * sig_neg + alpha_rpo),
        "coef_l_logp": +(beta_dpo * sig_neg),
        "kl_mean": kl_mean,
        "entropy_mean": entropy_mean,
    }


def _load_pairs(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"no DPO pairs found in {path}")
    for i, r in enumerate(rows):
        if "chosen" not in r or "rejected" not in r or "effort" not in r:
            raise ValueError(f"pair {i} missing required keys (chosen, rejected, effort)")
    return rows


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate config & dataset and return a deterministic training plan dict."""
    target_names = assert_attention_only_40_pairs(expected_target_module_names())
    pairs = _load_pairs(args.data, limit=args.max_pairs)
    efforts = [str(p["effort"]) for p in pairs]
    effort_counts: dict[str, int] = {}
    for e in efforts:
        effort_counts[e] = effort_counts.get(e, 0) + 1
    weights = compute_equal_effort_weights(efforts, max_weight=3.0)
    steps_per_epoch = max(1, math.ceil(len(pairs) / max(1, args.global_batch)))
    total_steps = max(1, int(round(steps_per_epoch * args.epochs)))

    return {
        "trainer": "entropo_dpo_rpo_primary",
        "base_model_id": BASE_MODEL_ID,
        "peft_config": build_peft_config_dict(),
        "target_pair_count": len(target_names),
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "target_modules_regex": TARGET_MODULES_REGEX,
        "unmasked_native_think": True,
        "two_pass_chain_rule_backward": True,
        "cached_pass1_ref_hidden": True,
        "cpu_ple_offload": True,
        "manual_vjp_chunked_backward": True,
        "vocab_size": QWEN4_VOCAB_SIZE,
        "gradient_checkpointing": True,
        "estimated_vram_gib_per_a100": 44.4,
        "beta_dpo": args.beta_dpo,
        "alpha_rpo": args.alpha_rpo,
        "lambda_h": args.lambda_h,
        "lr": args.lr,
        "lr_schedule": "10pct_linear_warmup_cosine_min_0.1",
        "seed": int(getattr(args, "seed", DEFAULT_LORA_SEED)),
        "target_kl": args.target_kl,
        "kl_ceiling": args.kl_ceiling,
        "global_batch": args.global_batch,
        "epochs": args.epochs,
        "max_seq_len": args.max_seq_len,
        "kl_chunk": args.kl_chunk,
        "num_pairs": len(pairs),
        "effort_counts": effort_counts,
        "effort_weight_range": [round(min(weights), 4), round(max(weights), 4)],
        "total_optimizer_steps": total_steps,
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
    model.save_pretrained(str(tmp_dir))
    # Force clean canonical model ID with no local paths
    cfg_path = tmp_dir / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    scan = sanitize_adapter.scan_path(tmp_dir, fix=True, check_lora_spec=True)
    if not scan["passed"]:
        raise RuntimeError(f"DPO checkpoint failed sanitize_adapter check: {scan}")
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
    """Execute BF16 + CPU-PLE two-pass manual-VJP EntroPO-DPO+RPO training on 2x80GB A100."""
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
        print(f"[signal] received {signum}; will save atomic checkpoint after current step", flush=True)
        stop_flag["requested"] = True

    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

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

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_steps = plan["total_optimizer_steps"]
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
    pairs = order_training_groups(_load_pairs(args.data, limit=args.max_pairs), seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    core = model.get_base_model()
    input_device = core.get_input_embeddings().weight.device
    head = core.get_output_embeddings()

    def _encode_pair_side(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        effort: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Template-rendered ids, supervised positions (CPU), and aligned target ids (head device)."""
        ids, labels = encode_trajectory(tokenizer, messages, tools, effort, max_len=args.max_seq_len)
        shift_labels = labels[1:]
        pos_list = [i for i, lbl in enumerate(shift_labels) if lbl != -100]
        tgt_list = [lbl for lbl in shift_labels if lbl != -100]
        if not pos_list:
            raise ValueError("no supervised tokens remain after truncation")
        return (
            torch.tensor([ids], dtype=torch.long, device=input_device),
            torch.tensor(pos_list, dtype=torch.long),
            torch.tensor(tgt_list, dtype=torch.long, device=head.weight.device),
        )

    def _pass1_stats_and_ref_hidden(
        input_ids: torch.Tensor,
        valid_pos: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> tuple[float, float, float, float, torch.Tensor]:
        """Pass 1 (no_grad): compute policy/ref stats AND cache detached ref hidden states."""
        with torch.no_grad():
            pol_h = forward_hidden_states(core, input_ids)
            pol_sel = pol_h.index_select(0, valid_pos.to(pol_h.device)).to(head.weight.device)
            with model.disable_adapter():
                ref_h = forward_hidden_states(core, input_ids)
                ref_sel = ref_h.index_select(0, valid_pos.to(ref_h.device)).to(head.weight.device).detach()
            lp_c, lp_r, kl_mean, ent_mean = chunked_dpo_hidden_stats_torch(
                pol_sel, ref_sel, head, target_ids, chunk_tokens=args.kl_chunk,
            )
            del pol_h, pol_sel, ref_h
        return lp_c, lp_r, kl_mean, ent_mean, ref_sel

    pair_weights = compute_equal_effort_weights([str(p["effort"]) for p in pairs], max_weight=3.0)

    global_step = 0
    accum = 0
    weight_accum = 0.0
    kl_accum = 0.0
    loss_accum = 0.0
    optimizer.zero_grad(set_to_none=True)
    t_start = time.monotonic()

    def _flush_step(epoch_idx: int) -> bool:
        nonlocal global_step, accum, weight_accum, kl_accum, loss_accum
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
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        denom = max(1e-9, weight_accum)
        mean_kl = kl_accum / denom
        mean_loss = loss_accum / denom
        new_beta = beta_ctrl.update(mean_kl)
        rec = {
            "step": global_step,
            "epoch": epoch_idx,
            "accum_pairs": accum,
            "loss": round(mean_loss, 6),
            "kl": round(mean_kl, 6),
            "beta_kl": round(new_beta, 4),
            "lr": round(current_lr, 10),
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        accum = 0
        weight_accum = 0.0
        kl_accum = 0.0
        loss_accum = 0.0
        if global_step % args.save_every == 0:
            _save_atomic_checkpoint(model, optimizer, beta_ctrl, global_step, args.out_dir)
        if mean_kl > args.kl_ceiling:
            print(f"[early-stop] mean KL {mean_kl:.5f} exceeded ceiling {args.kl_ceiling:.5f}", flush=True)
            return True
        return False

    last_epoch = 0
    print(
        f"[entropo-dpo] starting {total_steps} steps ({EXPECTED_PAIR_COUNT} attn pairs, "
        f"r={LORA_R}, alpha={LORA_ALPHA}, global_batch={args.global_batch})",
        flush=True,
    )
    for epoch in range(math.ceil(args.epochs)):
        last_epoch = epoch
        for pair, w_eff in zip(pairs, pair_weights):
            if global_step >= total_steps or stop_flag["requested"]:
                break
            ids_w, pos_w, tgt_w = _encode_pair_side(pair["chosen"], pair.get("tools"), str(pair["effort"]))
            ids_l, pos_l, tgt_l = _encode_pair_side(pair["rejected"], pair.get("tools"), str(pair["effort"]))
            nw = int(tgt_w.numel())
            nl = int(tgt_l.numel())

            # Pass 1 (no_grad): exact scalar margin + cache ref hidden states for Pass 2a/2b.
            lp_w_c, lp_w_r, kl_w_ng, ent_w_ng, cached_ref_w = _pass1_stats_and_ref_hidden(ids_w, pos_w, tgt_w)
            lp_l_c, lp_l_r, kl_l_ng, ent_l_ng, cached_ref_l = _pass1_stats_and_ref_hidden(ids_l, pos_l, tgt_l)
            kl_pair = 0.5 * (kl_w_ng + kl_l_ng)
            ent_pair = 0.5 * (ent_w_ng + ent_l_ng)
            scalars = entropo_dpo_scalars(
                lp_w_c, lp_w_r, nw,
                lp_l_c, lp_l_r, nl,
                args.beta_dpo, args.alpha_rpo, kl_pair, beta_ctrl.beta, ent_pair, args.lambda_h,
            )

            scale = w_eff / max(1, args.global_batch)
            # Pass 2a: chosen sequence manual-VJP backward reusing cached_ref_w (zero ref forward).
            pol_w_h = forward_hidden_states(core, ids_w)
            pol_w_sel = pol_w_h.index_select(0, pos_w.to(pol_w_h.device)).to(head.weight.device)
            chunked_dpo_hidden_backward_torch(
                policy_hidden=pol_w_sel,
                cached_ref_hidden=cached_ref_w,
                lm_head=head,
                target_ids=tgt_w,
                coef_logp=scalars["coef_w_logp"],
                beta_kl=0.5 * beta_ctrl.beta,
                lambda_h=0.5 * args.lambda_h,
                loss_scale=scale,
                chunk_tokens=args.kl_chunk,
            )
            del pol_w_h, pol_w_sel, cached_ref_w

            # Pass 2b: rejected sequence manual-VJP backward reusing cached_ref_l (zero ref forward).
            pol_l_h = forward_hidden_states(core, ids_l)
            pol_l_sel = pol_l_h.index_select(0, pos_l.to(pol_l_h.device)).to(head.weight.device)
            chunked_dpo_hidden_backward_torch(
                policy_hidden=pol_l_sel,
                cached_ref_hidden=cached_ref_l,
                lm_head=head,
                target_ids=tgt_l,
                coef_logp=scalars["coef_l_logp"],
                beta_kl=0.5 * beta_ctrl.beta,
                lambda_h=0.5 * args.lambda_h,
                loss_scale=scale,
                chunk_tokens=args.kl_chunk,
            )
            del pol_l_h, pol_l_sel, cached_ref_l

            accum += 1
            weight_accum += w_eff
            kl_accum += w_eff * kl_pair
            loss_accum += w_eff * scalars["total_loss"]

            if accum >= args.global_batch:
                if _flush_step(epoch):
                    stop_flag["requested"] = True
                    break
        if global_step >= total_steps or stop_flag["requested"]:
            break

    # Flush any trailing partial accumulation batch before saving the final checkpoint.
    if accum > 0 and not stop_flag["requested"]:
        stop_flag["requested"] = _flush_step(last_epoch)

    final_dir = _save_atomic_checkpoint(model, optimizer, beta_ctrl, global_step, args.out_dir)
    print(f"[entropo-dpo] saved final sanitized checkpoint to {final_dir}", flush=True)
    return 1 if args.fail_on_stop and stop_flag["requested"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="Input dpo_pairs.jsonl from generate_rollouts.py")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/v05_entropo_dpo"))
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--beta-dpo", type=float, default=4.0)
    ap.add_argument("--alpha-rpo", type=float, default=0.25)
    ap.add_argument("--lambda-h", type=float, default=0.01)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--seed", type=int, default=DEFAULT_LORA_SEED)
    ap.add_argument("--target-kl", type=float, default=TARGET_KL)
    ap.add_argument("--kl-ceiling", type=float, default=KL_CEILING)
    ap.add_argument("--beta-kl-init", type=float, default=0.15)
    ap.add_argument("--global-batch", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ap.add_argument("--kl-chunk", type=int, default=DEFAULT_CHUNK_TOKENS)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--dry-run", "--validate-only", dest="dry_run", action="store_true")
    ap.add_argument("--init-adapter", type=Path, help="Train this adapter with the original base as KL reference")
    ap.add_argument("--fail-on-stop", action="store_true", help="Block dependent jobs on interruption or early stop")
    args = ap.parse_args()
    if args.kl_chunk <= 0:
        ap.error("kl_chunk must be positive")

    plan = build_training_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return _run_gpu_training(args, plan)


if __name__ == "__main__":
    sys.exit(main())
