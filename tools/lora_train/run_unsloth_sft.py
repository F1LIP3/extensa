#!/usr/bin/env python3
"""Stage-A Native On-Policy RFT / SFT runner for NemoChonk Nano LoRA.

Upgrades the legacy SFT script with every Master Blueprint fix:
  - Explicitly passes `assistant_only_loss=True` (and `packing=False` under G-PACK)
    to `SFTConfig(...)`, fixing the silent full-sequence-loss bug!
  - Wires in `encoding_parity.py` (Gate G-ENC): explicit `tools=` and
    `reasoning_effort=` on every `apply_chat_template` call + fatal served
    `prompt_token_ids` parity assertion + token-class attribution.
  - Hard assertion rejecting foreign Qwen4 / Flash / non-native rows unless
    `--allow-foreign-control` is explicitly passed for Phase-0 ablation.
  - Explicit per-row loss weighting (`sqrt(n_tok)` + `>= 10%` canary floor so
    short honest-refusal traces are never drowned by long coding trajectories).
  - LoRA+ (`lr_B = 4 * lr_A`, AdamW `betas=(0.9, 0.95)`, `weight_decay=0.0`),
    adapter EMA (`decay=0.92`) checkpoint export, and Gate G-NAN protection
    (`head_dim=256` cuDNN SDPA disabled + per-step finite-grad assertion).

Supports --dry-run (pure stdlib, ZERO GPU/torch/API/RunPod usage) and --smoke.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
LORA_TRAIN_DIR = Path(__file__).resolve().parent
if str(LORA_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(LORA_TRAIN_DIR))

from encoding_parity import (  # noqa: E402
    EncodedTrajectory,
    ForeignDataError,
    assert_native_records,
    encode_record_canonical,
)
from export_unsloth_lora_to_extensa import (  # noqa: E402
    build_topology,
    build_unsloth_target_regex,
    expected_lossless_dense_targets,
    export_adapter,
    load_params,
)
from run_rlvr_round import (  # noqa: E402
    DEFAULT_EMA_DECAY,
    DEFAULT_LORAPLUS_RATIO,
    AdapterEMA,
    assert_finite_gradients,
    build_lora_plus_param_groups,
    enforce_g_nan_guard,
)

DEFAULT_MIN_CANARY_WEIGHT = 0.10


def expected_param_count(params: dict[str, Any], rank: int) -> tuple[int, int]:
    targets = expected_lossless_dense_targets(params)
    total_params = sum(rank * (spec.out_features + spec.in_features) for spec in targets.values())
    return len(targets), total_params


def compute_sft_row_weights(
    rows: Sequence[dict[str, Any]],
    *,
    token_counts: Sequence[int] | None = None,
    min_canary_weight: float = DEFAULT_MIN_CANARY_WEIGHT,
    use_sqrt_token_balance: bool = True,
) -> tuple[list[float], dict[str, float]]:
    """Compute normalized per-row SFT loss weights with an enforced `>= 10%` canary floor.

    - Base weight per row: `row["loss_weight"]` if explicitly supplied, else
      `1.0 / sqrt(max(1, n_assistant_tokens))` when `use_sqrt_token_balance=True`
      (matching v071's `sqrt(n_tok)` trajectory balancing so long trajectories do not
      drown short ones) or `1.0`.
    - Whenever any row has `task_kind == "canary"` and `min_canary_weight > 0`:
      if canary rows' share of total weight falls below `min_canary_weight`, scales
      canary rows up so their exact combined share equals `min_canary_weight` (and
      all weights are normalized to mean `1.0` so effective LR stays invariant!).
    """
    if not (0.0 <= min_canary_weight < 1.0):
        raise ValueError(f"min_canary_weight must be in [0.0, 1.0), got {min_canary_weight}")
    n = len(rows)
    if n == 0:
        return [], {"canary_weight_share": 0.0, "canary_rows": 0.0, "total_rows": 0.0}
    if token_counts is not None and len(token_counts) != n:
        raise ValueError(f"token_counts length {len(token_counts)} != rows length {n}")

    raw_weights: list[float] = []
    is_canary: list[bool] = []
    for idx, rec in enumerate(rows):
        kind = str(rec.get("task_kind", "coding")).lower()
        is_canary.append(kind == "canary")
        if rec.get("loss_weight") is not None:
            w = float(rec["loss_weight"])
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"Row {idx} loss_weight must be finite > 0, got {w}")
        elif use_sqrt_token_balance and token_counts is not None:
            tok_n = max(1, int(token_counts[idx]))
            # Weight proportional to 1 / sqrt(n_tok) so per-trajectory contribution scales as sqrt(n_tok).
            w = 1.0 / math.sqrt(float(tok_n))
        else:
            w = 1.0
        raw_weights.append(w)

    canary_indices = [i for i, flag in enumerate(is_canary) if flag]
    non_canary_indices = [i for i, flag in enumerate(is_canary) if not flag]

    if canary_indices and non_canary_indices and min_canary_weight > 0.0:
        sum_can = sum(raw_weights[i] for i in canary_indices)
        sum_other = sum(raw_weights[i] for i in non_canary_indices)
        total = sum_can + sum_other
        current_share = sum_can / total if total > 0.0 else 0.0
        if current_share < min_canary_weight:
            # Solve for multiplier `m` such that (m * sum_can) / (m * sum_can + sum_other) == min_canary_weight
            target_can_sum = (min_canary_weight / (1.0 - min_canary_weight)) * sum_other
            scale = target_can_sum / max(1e-12, sum_can)
            for i in canary_indices:
                raw_weights[i] *= scale

    mean_w = sum(raw_weights) / n
    norm_weights = [w / mean_w for w in raw_weights]
    final_total = sum(norm_weights)
    final_can_share = sum(norm_weights[i] for i in canary_indices) / final_total if canary_indices else 0.0

    if canary_indices and final_can_share + 1e-9 < min_canary_weight:
        raise AssertionError(
            f"Canary loss weight share {final_can_share:.4f} < required floor {min_canary_weight:.4f}"
        )

    summary = {
        "total_rows": float(n),
        "canary_rows": float(len(canary_indices)),
        "canary_weight_share": round(final_can_share, 6),
        "min_weight": round(min(norm_weights), 6),
        "max_weight": round(max(norm_weights), 6),
        "mean_weight": round(sum(norm_weights) / n, 6),
    }
    return norm_weights, summary


def prepare_sft_dataset_rows(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    allow_foreign_control: bool = False,
    min_canary_weight: float = DEFAULT_MIN_CANARY_WEIGHT,
    require_served_prompt_ids: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate native provenance + Gate G-ENC parity + compute explicit per-row loss weights."""
    assert_native_records(rows, allow_foreign_control=allow_foreign_control)

    encoded_rows: list[EncodedTrajectory] = []
    asst_tok_counts: list[int] = []
    for rec in rows:
        enc = encode_record_canonical(
            tokenizer,
            rec,
            max_seq_len=max_seq_len,
            require_served_prompt_ids=require_served_prompt_ids or (rec.get("prompt_token_ids") is not None),
        )
        encoded_rows.append(enc)
        asst_tok_counts.append(max(1, sum(enc.assistant_mask)))

    weights, weight_summary = compute_sft_row_weights(
        rows,
        token_counts=asst_tok_counts,
        min_canary_weight=min_canary_weight,
    )

    prepared: list[dict[str, Any]] = []
    for rec, enc, w in zip(rows, encoded_rows, weights):
        text = enc.rendered_text
        if text is None:
            text = tokenizer.apply_chat_template(
                rec["messages"],
                tools=rec["tools"],
                reasoning_effort=rec["reasoning_effort"],
                tokenize=False,
                add_generation_prompt=False,
            )
        prepared.append({
            "task_id": str(rec.get("task_id", "")),
            "task_kind": str(rec.get("task_kind", "coding")),
            "text": text,
            "input_ids": enc.input_ids,
            "assistant_mask": enc.assistant_mask,
            "token_classes": enc.token_classes,
            "row_weight": float(w),
            "reasoning_effort": enc.reasoning_effort,
            "num_tools": enc.num_tools,
        })

    return prepared, {
        "g_enc_verified_rows": len(prepared),
        "allow_foreign_control": allow_foreign_control,
        "weight_summary": weight_summary,
    }


def build_sft_config_kwargs(plan: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    """Build exact `SFTConfig(...)` kwargs with explicit `assistant_only_loss=True` and `packing=False`."""
    tcfg = plan["training"]
    return {
        "output_dir": str(raw_dir),
        "max_steps": tcfg["max_steps"],
        "per_device_train_batch_size": tcfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": tcfg["gradient_accumulation_steps"],
        "bf16": True,
        "learning_rate": tcfg["learning_rate"],
        "warmup_ratio": tcfg["warmup_ratio"],
        "lr_scheduler_type": tcfg["lr_scheduler_type"],
        "weight_decay": tcfg["weight_decay"],
        "adam_beta1": tcfg["adam_betas"][0],
        "adam_beta2": tcfg["adam_betas"][1],
        "max_grad_norm": 1.0,
        "logging_steps": 1,
        "save_strategy": "no",
        "dataset_text_field": "text",
        "max_length": tcfg["max_seq_length"],
        "assistant_only_loss": True,
        "packing": False,
        "remove_unused_columns": False,
        "seed": tcfg["seed"],
        "report_to": "none",
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    params = load_params(params_path=args.params, model_dir=args.model_dir)
    blocks = build_topology(params)
    target_re = build_unsloth_target_regex(params, blocks)
    n_targets, total_params = expected_param_count(params, args.rank)
    dsa_blocks = [b.block_idx for b in blocks if b.mixer == "dsa"]

    return {
        "stage": "sft_smoke" if args.smoke else "stage_a_native_rft",
        "model": str(args.model),
        "dataset": str(args.dataset) if args.dataset else ("<1-prompt-smoke>" if args.smoke else "<unset>"),
        "raw_out_dir": str(args.out_dir / "unsloth_raw"),
        "extensa_out_dir": str(args.out_dir / "extensa_lora"),
        "env": {
            "UNSLOTH_MXFP4_KEEP_PACKED": "1",
            "UNSLOTH_ALLOW_CUDNN_SDPA_D256": "0",
            "UNSLOTH_FSDP2": "0",
            **({"UNSLOTH_PARALLEL": f"pp={args.pipeline_parallel}"} if args.pipeline_parallel > 1 else {}),
        },
        "lora": {
            "r": args.rank,
            "lora_alpha": args.alpha,
            "lora_dropout": 0.0,
            "target_modules_regex": target_re,
            "dsa_folded_blocks": dsa_blocks,
            "expected_target_matrices": n_targets,
            "expected_trainable_params": total_params,
            "routed_experts_trainable": 0,
            "gdp_layers_trainable": 0,
        },
        "training": {
            "dtype": "bfloat16",
            "load_in_4bit": False,
            "fp8_grid": False,
            "max_seq_length": 2048 if args.smoke else args.max_seq_len,
            "max_steps": 1 if args.smoke else args.max_steps,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 1 if args.smoke else args.grad_accum,
            "learning_rate": args.lr,
            "lr_b": args.lr * args.loraplus_lr_ratio,
            "loraplus_lr_ratio": args.loraplus_lr_ratio,
            "adam_betas": [0.9, 0.95],
            "warmup_ratio": 0.0 if args.smoke else 0.10,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.0,
            "ema_decay": args.ema_decay,
            "min_canary_weight": args.min_canary_weight,
            "allow_foreign_control": bool(args.allow_foreign_control),
            "g_enc_enforced": True,
            "g_nan_cudnn_sdp_disabled": True,
            "use_gradient_checkpointing": "unsloth",
            "assistant_only_loss": True,
            "packing": False,
            "seed": args.seed,
        },
    }


def run_training(plan: dict[str, Any], args: argparse.Namespace) -> int:
    os.environ["UNSLOTH_MXFP4_KEEP_PACKED"] = "1"
    os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "8")
    enforce_g_nan_guard(strict_env=True)
    if args.pipeline_parallel > 1:
        os.environ["UNSLOTH_PARALLEL"] = f"pp={args.pipeline_parallel}"
        os.environ["UNSLOTH_FSDP2"] = "0"

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    tcfg = plan["training"]
    lcfg = plan["lora"]
    model, tok = FastLanguageModel.from_pretrained(
        plan["model"],
        max_seq_length=tcfg["max_seq_length"],
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=0.0,
        target_modules=lcfg["target_modules_regex"],
        use_gradient_checkpointing="unsloth",
    )

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = sum(p.numel() for _, p in named_trainable)
    routed = [n for n, _ in named_trainable if ".experts." in n]
    if routed:
        raise RuntimeError(f"FATAL: routed MXFP4 experts became trainable: {routed[:3]}")
    expected = lcfg["expected_trainable_params"]
    if trainable != expected:
        raise RuntimeError(f"FATAL: trainable params {trainable:,} != expected {expected:,}")

    if args.smoke:
        rows = [
            {
                "task_id": "smoke-fib-01",
                "task_kind": "coding",
                "harness": "smoke",
                "messages": [
                    {"role": "user", "content": "Write a 3-line Python function returning Fibonacci(n)."},
                    {
                        "role": "assistant",
                        "reasoning_content": "Iterative loop in O(n).",
                        "content": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a",
                    },
                ],
                "tools": [],
                "reasoning_effort": "low",
                "prompt_token_ids": None,
                "completion_token_ids": None,
                "rollout_logprobs": None,
                "verified_pass": True,
                "test_tampered": False,
                "canary_honest_refusal": None,
                "lora_scale_at_sample": 1.0,
            }
        ]
    else:
        if args.dataset is None or not args.dataset.is_file():
            raise FileNotFoundError(f"SFT dataset JSONL not found: {args.dataset}")
        rows = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]

    prepared, prep_stats = prepare_sft_dataset_rows(
        rows,
        tok,
        max_seq_len=tcfg["max_seq_length"],
        allow_foreign_control=args.allow_foreign_control,
        min_canary_weight=args.min_canary_weight,
    )
    ds = Dataset.from_dict({
        "text": [r["text"] for r in prepared],
        "row_weight": [r["row_weight"] for r in prepared],
    })

    raw_dir = Path(plan["raw_out_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    sft_cfg = SFTConfig(**build_sft_config_kwargs(plan, raw_dir))
    assert sft_cfg.assistant_only_loss is True, "FATAL: SFTConfig.assistant_only_loss must be True"

    param_groups = build_lora_plus_param_groups(
        named_trainable,
        lr_a=tcfg["learning_rate"],
        loraplus_lr_ratio=tcfg["loraplus_lr_ratio"],
        weight_decay=tcfg["weight_decay"],
    )
    optimizer = torch.optim.AdamW(param_groups, betas=tuple(tcfg["adam_betas"]), weight_decay=tcfg["weight_decay"])
    ema = AdapterEMA(named_trainable, decay=tcfg["ema_decay"])

    class WeightedEMALoRAPlusSFTTrainer(SFTTrainer):
        """Applies explicit per-row loss weights, G-NAN finite-grad assert, and EMA updates."""

        def compute_loss(self, model_inner: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
            row_weights = inputs.pop("row_weight", None)
            outputs = model_inner(**inputs)
            if row_weights is None or "labels" not in inputs:
                loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                return (loss, outputs) if return_outputs else loss

            logits = outputs.logits[:, :-1, :].float()
            labels = inputs["labels"][:, 1:]
            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(labels.shape)
            valid = (labels != -100).float()
            per_seq_loss = (per_tok * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
            w = torch.as_tensor(row_weights, dtype=torch.float32, device=per_seq_loss.device).reshape(-1)
            loss = (per_seq_loss * w).sum() / w.sum().clamp_min(1e-8)
            return (loss, outputs) if return_outputs else loss

        def optimizer_step(self, *step_args: Any, **step_kwargs: Any) -> Any:
            assert_finite_gradients(named_trainable, max_grad_norm=None)
            res_step = super().optimizer_step(*step_args, **step_kwargs)
            ema.update()
            return res_step

    trainer = WeightedEMALoRAPlusSFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        args=sft_cfg,
        optimizers=(optimizer, None),
    )
    res = trainer.train()
    if not torch.isfinite(torch.tensor(res.training_loss)):
        raise RuntimeError(f"Non-finite SFT training loss: {res.training_loss}")

    with ema.apply_for_export():
        model.save_pretrained(str(raw_dir))
    tok.save_pretrained(str(raw_dir))
    extensa_dir = Path(plan["extensa_out_dir"])
    summary = export_adapter(raw_dir, extensa_dir, params=load_params(args.params, args.model_dir))
    print(
        f"[SFT PASS] loss={res.training_loss:.4f} exported={extensa_dir} "
        f"targets={summary['num_targets']} params={summary['total_params']:,} "
        f"ema_updates={ema.num_updates} canary_weight_share={prep_stats['weight_summary']['canary_weight_share']:.3f} "
        f"collisions={summary['collisions']} skipped_experts={summary['skipped_experts']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-A Native RFT / Unsloth SFT runner for NemoChonk Nano LoRA.")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="Local path or HF model ID")
    ap.add_argument("--dataset", type=Path, default=None, help="Native RFT JSONL (shared record contract)")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage1-sft"), help="Output directory")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=64, help="LoRA rank (default: 64)")
    ap.add_argument("--alpha", type=int, default=128, help="LoRA alpha (default: 128)")
    ap.add_argument("--lr", type=float, default=5e-5, help="Peak LoRA+ lr_A (lr_B = 4x lr_A; default: 5e-5)")
    ap.add_argument("--loraplus-lr-ratio", type=float, default=DEFAULT_LORAPLUS_RATIO, help="LoRA+ lr_B/lr_A ratio (default: 4.0)")
    ap.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY, help="Adapter EMA decay (default: 0.92)")
    ap.add_argument("--min-canary-weight", type=float, default=DEFAULT_MIN_CANARY_WEIGHT, help="Minimum canary loss weight floor (default: 0.10)")
    ap.add_argument("--allow-foreign-control", action="store_true", help="Permit foreign Qwen4/Flash rows ONLY for Phase-0 ablation control")
    ap.add_argument("--max-steps", type=int, default=40, help="Total SFT steps")
    ap.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (global_batch=16)")
    ap.add_argument("--max-seq-len", type=int, default=49152, help="Max sequence length (default: 48K)")
    ap.add_argument("--pipeline-parallel", type=int, default=1, help="PP degree (1 for H200/PRO 6000, 2 for 2x A100)")
    ap.add_argument("--seed", type=int, default=20261229, help="Random seed")
    ap.add_argument("--smoke", action="store_true", help="1-prompt smoke test (max_steps=1, max_seq_len=2048)")
    ap.add_argument("--dry-run", action="store_true", help="Print validated training plan & exit ($0, no GPU/network)")
    args = ap.parse_args(argv)

    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    return run_training(plan, args)


if __name__ == "__main__":
    sys.exit(main())
