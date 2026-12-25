#!/usr/bin/env python3
"""PRIMARY v05 trainer: 40-pair attention-only Iterative EntroPO-DPO + RPO.

Compute acknowledgment:
  Designed for Leiden University ALICE HPC (2x NVIDIA A100 80GB, ~160 GiB host RAM,
  CPU-offloaded Layer-2 PLE table, manual Slurm submission only — zero polling).

Architecture & objective:
  - Strictly 40 full-attention LoRA pairs (self_attn.{q,k,v,o}_proj on layers
    {3,7,11,15,19,23,27,31,35,39}, r=32, alpha=64, ~6.88M params, ~13.1 MiB BF16).
    ZERO GDN (linear_attn) and ZERO shared_expert/MLP modules.
  - BF16 weights + CPU-PLE offload + gradient checkpointing (~45 GiB/A100).
  - Unmasked native Qwen4 <think>...</think> tokens (mask only prompt/user/tool = -100).
  - Length-normalized EntroPO-DPO + RPO + exact full-vocab forward-KL anchor:
      L = -log sigmoid(beta_dpo * Delta_len)
          + alpha_rpo * NLL(y_w)
          + beta_kl * KL(pi_base || pi_theta)
          - lambda_h * H(pi_theta)
    with KL* = 0.006 nats/tok and hard early-stop ceiling <= 0.010.
  - Exact two-pass chain-rule backward: computes scalar margin Delta_len under
    no_grad first, then backpropagates y_w and y_l one sequence at a time so
    peak VRAM equals a single sequence (~45 GiB/A100).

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
        "cpu_ple_offload": True,
        "gradient_checkpointing": True,
        "estimated_vram_gib_per_a100": 45.0,
        "beta_dpo": args.beta_dpo,
        "alpha_rpo": args.alpha_rpo,
        "lambda_h": args.lambda_h,
        "lr": args.lr,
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


def _save_atomic_checkpoint(model: Any, optimizer: Any, beta_ctrl: BetaController, step: int, out_dir: Path) -> Path:
    ckpt_dir = out_dir / f"ckpt-{step:05d}"
    tmp_dir = out_dir / f".ckpt-{step:05d}.tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir))
    # Force clean canonical model ID with no local paths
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
    """Execute BF16 + CPU-PLE two-pass EntroPO-DPO+RPO training on 2x80GB A100."""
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
        print(f"[signal] received {signum}; will save atomic checkpoint after current step", flush=True)
        stop_flag["requested"] = True

    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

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

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    beta_ctrl = BetaController(target_kl=args.target_kl, beta_init=args.beta_kl_init)
    pairs = _load_pairs(args.data, limit=args.max_pairs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "metrics.jsonl"

    def _encode_pair_side(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, effort: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Template-rendered ids with labels from the {% generation %} assistant mask."""
        ids, labels = encode_trajectory(tokenizer, messages, tools, effort, max_len=args.max_seq_len)
        return (
            torch.tensor([ids], dtype=torch.long, device=model.device),
            torch.tensor([labels], dtype=torch.long, device=model.device),
        )

    def _chunked_stats(input_ids: torch.Tensor, labels: torch.Tensor, with_ref: bool = False):
        """Compute token-sum logp, chunked full-vocab forward-KL vs base, and policy entropy."""
        logits = model(input_ids=input_ids).logits[:, :-1, :]
        # Under device_map="balanced" on 2xA100, embeddings live on cuda:0 while lm_head (logits)
        # lives on cuda:1; align labels and reference logits explicitly to logits.device.
        shift_labels = labels[:, 1:].to(logits.device)
        mask = shift_labels != -100
        valid_pos = mask[0].nonzero(as_tuple=False).squeeze(-1)
        n_tok = int(valid_pos.numel())
        if not n_tok:
            raise ValueError("no supervised tokens remain after truncation")
        if with_ref:
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=input_ids).logits[:, :-1, :].to(logits.device)
        logp_sum = logits.new_zeros((), dtype=torch.float32)
        kl_sum = logits.new_zeros((), dtype=torch.float32)
        ent_sum = logits.new_zeros((), dtype=torch.float32)
        ref_logp_sum = 0.0
        for s in range(0, int(valid_pos.numel()), args.kl_chunk):
            idx = valid_pos[s: s + args.kl_chunk]
            sl = logits[0, idx, :].float()
            tgt = shift_labels[0, idx]
            lsm = F.log_softmax(sl, dim=-1)
            probs = lsm.exp()
            logp_sum = logp_sum + lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()
            ent_sum = ent_sum - (probs * lsm).sum(dim=-1).sum()
            if with_ref:
                rl = ref_logits[0, idx, :].float()
                rlsm = F.log_softmax(rl, dim=-1)
                rprobs = rlsm.exp()
                ref_logp_sum += float(rlsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                kl_sum = kl_sum + (rprobs * (rlsm - lsm)).sum(dim=-1).sum()
        return logp_sum, ref_logp_sum, kl_sum / n_tok, ent_sum / n_tok, n_tok

    pair_weights = compute_equal_effort_weights([str(p["effort"]) for p in pairs], max_weight=3.0)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    global_step = 0
    accum = 0
    weight_accum = 0.0
    kl_accum = 0.0
    loss_accum = 0.0
    total_steps = plan["total_optimizer_steps"]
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
    print(f"[entropo-dpo] starting {total_steps} steps ({EXPECTED_PAIR_COUNT} attn pairs, r={LORA_R}, alpha={LORA_ALPHA})", flush=True)
    for epoch in range(math.ceil(args.epochs)):
        last_epoch = epoch
        for pair, w_eff in zip(pairs, pair_weights):
            if global_step >= total_steps or stop_flag["requested"]:
                break
            ids_w, lbl_w = _encode_pair_side(pair["chosen"], pair.get("tools"), str(pair["effort"]))
            ids_l, lbl_l = _encode_pair_side(pair["rejected"], pair.get("tools"), str(pair["effort"]))

            # Pass 1 (no_grad): exact scalar margin + base reference log-probs
            with torch.no_grad():
                lp_w_c, lp_w_r, kl_w_ng, ent_w_ng, nw = _chunked_stats(ids_w, lbl_w, with_ref=True)
                lp_l_c, lp_l_r, kl_l_ng, ent_l_ng, nl = _chunked_stats(ids_l, lbl_l, with_ref=True)
                kl_pair = 0.5 * float(kl_w_ng.item() + kl_l_ng.item())
                ent_pair = 0.5 * float(ent_w_ng.item() + ent_l_ng.item())
                scalars = entropo_dpo_scalars(
                    float(lp_w_c.item()), lp_w_r, nw,
                    float(lp_l_c.item()), lp_l_r, nl,
                    args.beta_dpo, args.alpha_rpo, kl_pair, beta_ctrl.beta, ent_pair, args.lambda_h,
                )

            scale = w_eff / max(1, args.global_batch)
            # Pass 2a: chosen sequence backward
            lp_w, _, kl_w, ent_w, nw = _chunked_stats(ids_w, lbl_w, with_ref=True)
            surr_w = (
                scalars["coef_w_logp"] * (lp_w / nw)
                + 0.5 * beta_ctrl.beta * kl_w
                - 0.5 * args.lambda_h * ent_w
            ) * scale
            surr_w.backward()

            # Pass 2b: rejected sequence backward
            lp_l, _, kl_l, ent_l, nl = _chunked_stats(ids_l, lbl_l, with_ref=True)
            surr_l = (
                scalars["coef_l_logp"] * (lp_l / nl)
                + 0.5 * beta_ctrl.beta * kl_l
                - 0.5 * args.lambda_h * ent_l
            ) * scale
            surr_l.backward()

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
    print(f"[entropo-dpo] saved final checkpoint to {final_dir}", flush=True)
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
    ap.add_argument("--target-kl", type=float, default=TARGET_KL)
    ap.add_argument("--kl-ceiling", type=float, default=KL_CEILING)
    ap.add_argument("--beta-kl-init", type=float, default=0.15)
    ap.add_argument("--global-batch", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--max-seq-len", type=int, default=28672)
    ap.add_argument("--kl-chunk", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--dry-run", "--validate-only", dest="dry_run", action="store_true")
    ap.add_argument("--init-adapter", type=Path, help="Train this adapter with the original base as KL reference")
    ap.add_argument("--fail-on-stop", action="store_true", help="Block dependent jobs on interruption or early stop")
    args = ap.parse_args()

    plan = build_training_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return _run_gpu_training(args, plan)


if __name__ == "__main__":
    sys.exit(main())
