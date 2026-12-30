#!/usr/bin/env python3
"""Stage-A Native On-Policy RFT / SFT runner for NemoChonk Nano LoRA.

Implements all Master Blueprint and Wave-1 adversarial audit fixes:
  - L4-P0-4: Unified Master Blueprint LoRA spec (`r=16`, `rank_pattern` 32 for
    shared_experts & moe_latent, `lora_alpha=32`, `use_rslora=True`, supporting
    GDP via `--allow-gdp` and legacy r=64/alpha=128 via `--legacy-dense-r64`).
  - L1-P0-5: Pre-tokenizes rows via Gate G-ENC (`encoding_parity.py`) with
    `input_ids = enc.input_ids`, `labels = [-100 where assistant_mask == 0]`,
    and `row_weight`; passes `dataset_kwargs={"skip_prepare_dataset": True}` +
    `WeightedPreTokenizedCollator` preserving `-100` masks & `row_weight`; and
    computes weighted assistant-only CE via a chunked true-FP32 `lm_head` kernel
    (`Tc=512`, NEVER materializing `[B, 32K, V]` FP32 logits!).
  - L1-P0-4: Uses a proper HF `TrainerCallback` (`EMAGradGuardCallback`) calling
    `assert_finite_gradients(...)` and `ema.update()` on every step, and asserts
    `ema.num_updates == trainer.state.global_step > 0` before EMA export.
  - L1-P0-1: Hard rejection of foreign Qwen4 / Flash rows on provenance fields
    ONLY (allowing `harness="claude_code"`!), unless `--allow-foreign-control`.
  - Explicit per-row loss weighting (`sqrt(n_tok)` + `>= 10%` canary floor),
    LoRA+ (`lr_B = 4 * lr_A`), bias-corrected EMA (`1 - d^t`), and Gate G-NAN/G-PACK.

Supports --dry-run (pure stdlib, ZERO GPU/torch/API/RunPod usage) and --smoke.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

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
    expected_lossless_dense_targets,
    export_adapter,
    load_params,
)
from run_rlvr_round import (  # noqa: E402
    DEFAULT_EMA_DECAY,
    DEFAULT_LM_HEAD_CHUNK_SIZE,
    DEFAULT_LORAPLUS_RATIO,
    AdapterEMA,
    assert_finite_gradients,
    build_lora_plus_param_groups,
    build_unified_lora_spec,
    enable_gradient_checkpointing_on_model,
    enforce_g_nan_guard,
    export_trained_adapter,
    fp32_lm_head_grad_h,
    fp32_lm_head_linear,
    load_gdp_adapter_plan,
    _extract_backbone_hidden,
    _get_lm_head_weight,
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
    """Compute normalized per-row SFT loss weights with an enforced `>= 10%` canary floor."""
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
    """L1-P0-5: validate native provenance + Gate G-ENC parity and emit pre-tokenized assistant-only rows.

    Every row carries:
      - `input_ids`: exact canonical token IDs (`enc.input_ids`)
      - `attention_mask`: 1s for all sequence tokens
      - `labels`: `tid` where `enc.assistant_mask == 1`, strictly `-100` elsewhere
      - `row_weight`: normalized per-row loss weight enforcing `>= 10%` canary floor
    """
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
        labels = [tid if m else -100 for tid, m in zip(enc.input_ids, enc.assistant_mask)]
        prepared.append({
            "task_id": str(rec.get("task_id", "")),
            "task_kind": str(rec.get("task_kind", "coding")),
            "input_ids": enc.input_ids,
            "attention_mask": [1] * len(enc.input_ids),
            "labels": labels,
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


class WeightedPreTokenizedCollator:
    """L1-P0-5 custom collator: pads pre-tokenized `input_ids`/`labels` (`-100`) and preserves `row_weight`."""

    def __init__(self, *, pad_token_id: int = 0) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch  # type: ignore[import-not-found]

        if not features:
            raise ValueError("WeightedPreTokenizedCollator received an empty batch")
        max_len = max(len(f["input_ids"]) for f in features)
        bsz = len(features)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        row_weight = torch.ones((bsz,), dtype=torch.float32)

        for i, feat in enumerate(features):
            ids = feat["input_ids"]
            lbl = feat["labels"]
            n = len(ids)
            if len(lbl) != n:
                raise ValueError(f"Feature {i}: labels len {len(lbl)} != input_ids len {n}")
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            if "attention_mask" in feat:
                attention_mask[i, :n] = torch.tensor(feat["attention_mask"], dtype=torch.long)
            else:
                attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
            if "row_weight" not in feat or feat["row_weight"] is None:
                raise ValueError(f"Feature {i}: missing required `row_weight` field")
            row_weight[i] = float(feat["row_weight"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "row_weight": row_weight,
        }


def _get_chunked_sft_ce_autograd_cls() -> Any:
    """Lazily define chunked true-FP32 `lm_head` weighted assistant-only CE autograd.Function."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _ChunkedWeightedSFTCEFunction(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            hidden: Any,
            lm_head_weight: Any,
            labels: Any,
            token_weights: Any,
            chunk_size: int,
        ) -> Any:
            n_tokens = int(hidden.shape[0])
            device = hidden.device
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            with torch.no_grad():
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    tw_c = token_weights[start:end].float()
                    if not bool((tw_c > 0.0).any().item()):
                        continue
                    h_c = hidden[start:end].float()
                    y_c = labels[start:end]
                    safe_y = y_c.clamp_min(0)
                    z_c = fp32_lm_head_linear(h_c, lm_head_weight)
                    log_p_c = F.log_softmax(z_c, dim=-1)
                    nll_c = -log_p_c.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
                    total_loss.add_((nll_c * tw_c).sum())

            ctx.save_for_backward(hidden, lm_head_weight, labels, token_weights)
            ctx.chunk_size = int(chunk_size)
            return total_loss

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, ...]:  # type: ignore[override]
            hidden, lm_head_weight, labels, token_weights = ctx.saved_tensors
            n_tokens = int(hidden.shape[0])
            grad_h = torch.zeros_like(hidden)
            grad_scale = grad_out.float()
            chunk_size = ctx.chunk_size

            with torch.no_grad():
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    tw_c = token_weights[start:end].float()
                    if not bool((tw_c > 0.0).any().item()):
                        continue
                    h_c = hidden[start:end].float()
                    y_c = labels[start:end]
                    safe_y = y_c.clamp_min(0)
                    z_c = fp32_lm_head_linear(h_c, lm_head_weight)
                    p_c = F.softmax(z_c, dim=-1)
                    # dL/dz = tw_c * (p_c - onehot(y_c))
                    g = p_c.mul(tw_c.unsqueeze(-1))
                    g.scatter_add_(-1, safe_y.unsqueeze(-1), -tw_c.unsqueeze(-1))
                    g.mul_(grad_scale)
                    grad_h[start:end] = fp32_lm_head_grad_h(g, lm_head_weight).to(hidden.dtype)

            return grad_h, None, None, None, None

    return _ChunkedWeightedSFTCEFunction


_CHUNKED_SFT_CE_CLS: Any = None


def chunked_weighted_sft_ce_loss(
    hidden: Any,
    lm_head_weight: Any,
    labels: Any,
    row_weight: Any,
    *,
    chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> Any:
    """L1-P0-5: Chunked true-FP32 `lm_head` weighted assistant-only CE (ZERO `[B, S, V]` materialization!).

    Expects shifted `hidden` `[B, S, D]` (i.e., `last_hidden_state[:, :-1, :]`),
    shifted `labels` `[B, S]` (i.e., `labels[:, 1:]`, `-100` masked), and `row_weight` `[B]`.
    """
    import torch  # type: ignore[import-not-found]

    global _CHUNKED_SFT_CE_CLS
    if _CHUNKED_SFT_CE_CLS is None:
        _CHUNKED_SFT_CE_CLS = _get_chunked_sft_ce_autograd_cls()

    if hidden.ndim != 3 or labels.ndim != 2:
        raise ValueError(f"Expected hidden [B,S,D] and labels [B,S], got {hidden.shape} and {labels.shape}")
    bsz, seq, dim = hidden.shape
    rw = torch.as_tensor(row_weight, dtype=torch.float32, device=hidden.device).reshape(bsz)
    valid = (labels != -100).float()
    per_seq_valid = valid.sum(dim=-1).clamp_min(1.0)
    # B-3: row_weight is mean-1 across the dataset; divide by batch size `bsz` (NOT rw.sum())
    # so bsz=1 preserves exact row_weight scaling (e.g. 2.0 vs 1.0 -> exact 2:1 loss & grad ratio!).
    tok_weights = ((rw / (float(bsz) * per_seq_valid)).unsqueeze(-1) * valid).reshape(-1)
    return _CHUNKED_SFT_CE_CLS.apply(
        hidden.reshape(-1, dim),
        lm_head_weight,
        labels.reshape(-1).long(),
        tok_weights,
        int(chunk_size),
    )


def naive_weighted_sft_ce_loss(
    hidden: Any,
    lm_head_weight: Any,
    labels: Any,
    row_weight: Any,
) -> Any:
    """Naive full-vocab true-FP32 weighted assistant-only CE reference for unit tests."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    logits = F.linear(hidden.float(), lm_head_weight.detach().float())
    per_tok = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1).long(),
        ignore_index=-100,
        reduction="none",
    ).reshape(labels.shape)
    valid = (labels != -100).float()
    per_seq = (per_tok * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1.0)
    rw = torch.as_tensor(row_weight, dtype=torch.float32, device=hidden.device).reshape(-1)
    return (per_seq * rw).mean()


def _callback_base_cls() -> type:
    try:
        from transformers import TrainerCallback  # type: ignore[import-not-found]

        return TrainerCallback
    except ImportError:
        class _FallbackTrainerCallback:
            pass

        return _FallbackTrainerCallback


class EMAGradGuardCallback(_callback_base_cls()):  # type: ignore[misc]
    """L1-P0-4: Proper HF TrainerCallback running G-NAN finite-grad check and EMA update every step."""

    def __init__(
        self,
        named_trainable: Iterable[tuple[str, Any]],
        ema: AdapterEMA,
    ) -> None:
        self.named_trainable = list(named_trainable)
        self.ema = ema
        self.grad_checks = 0
        self._last_checked_step = -1
        self._last_ema_step = 0

    def _run_grad_check(self, step_id: int) -> None:
        if step_id == self._last_checked_step:
            return
        assert_finite_gradients(self.named_trainable, max_grad_norm=None)
        self.grad_checks += 1
        self._last_checked_step = step_id

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._run_grad_check(int(getattr(state, "global_step", 0)))
        return control

    def on_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._run_grad_check(int(getattr(state, "global_step", 0)))
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        step = int(getattr(state, "global_step", 0))
        if step > self._last_ema_step:
            self.ema.update()
            self._last_ema_step = step
        return control


def build_sft_config_kwargs(plan: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    """L1-P0-5: Build `SFTConfig(...)` kwargs for pre-tokenized assistant-only labels + `row_weight`."""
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
        "max_length": tcfg["max_seq_length"],
        "packing": False,
        "remove_unused_columns": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "seed": tcfg["seed"],
        "report_to": "none",
    }


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    params = load_params(params_path=args.params, model_dir=args.model_dir)
    blocks = build_topology(params)
    lora_spec = build_unified_lora_spec(
        params,
        blocks,
        allow_gdp=bool(getattr(args, "allow_gdp", False)),
        gdp_branch=str(getattr(args, "gdp_branch", "A")),
        legacy_dense_r64=bool(getattr(args, "legacy_dense_r64", False)),
        rank=getattr(args, "rank", None),
        alpha=getattr(args, "alpha", None),
    )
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
            "r": lora_spec["r"],
            "rank_pattern": lora_spec["rank_pattern"],
            "lora_alpha": lora_spec["lora_alpha"],
            "use_rslora": lora_spec["use_rslora"],
            "lora_dropout": 0.0,
            "allow_gdp": lora_spec["allow_gdp"],
            "gdp_branch": lora_spec["gdp_branch"],
            "target_modules_regex": lora_spec["target_modules_regex"],
            "dsa_folded_blocks": dsa_blocks,
            "expected_target_matrices": lora_spec["expected_target_matrices"],
            "expected_trainable_params": lora_spec["expected_trainable_params"],
            "routed_experts_trainable": 0,
            "gdp_layers_trainable": lora_spec["gdp_layers_trainable"],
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
            "ema_bias_corrected": True,
            "min_canary_weight": args.min_canary_weight,
            "allow_foreign_control": bool(args.allow_foreign_control),
            "g_enc_enforced": True,
            "g_nan_cudnn_sdp_disabled": True,
            "lm_head_chunk_size": args.lm_head_chunk_size,
            "use_gradient_checkpointing": "unsloth",
            "assistant_only_loss": True,
            "assistant_only_loss_mode": "pretokenized_labels_minus100_chunked_fp32_lm_head",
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
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    tcfg = plan["training"]
    params = load_params(args.params, args.model_dir)
    blocks = build_topology(params)
    adapter_plan = load_gdp_adapter_plan(
        getattr(args, "adapter_plan", None),
        allow_gdp=bool(args.allow_gdp),
    )
    if adapter_plan is not None and not args.legacy_dense_r64:
        plan_cfg = adapter_plan.config
        lora_spec = {
            "r": plan_cfg["r"],
            "rank_pattern": plan_cfg["rank_pattern"],
            "lora_alpha": plan_cfg["lora_alpha"],
            "use_rslora": plan_cfg["use_rslora"],
            "target_modules": plan_cfg["target_modules"],
            "allow_gdp": bool(adapter_plan.layouts),
            "expected_trainable_params": int(adapter_plan.expected_trainable_params),
        }
    else:
        lora_spec = build_unified_lora_spec(
            params,
            blocks,
            allow_gdp=bool(args.allow_gdp),
            gdp_branch=str(args.gdp_branch),
            legacy_dense_r64=bool(args.legacy_dense_r64),
            rank=args.rank,
            alpha=args.alpha,
        )

    model, tok = FastLanguageModel.from_pretrained(
        plan["model"],
        max_seq_length=tcfg["max_seq_length"],
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    peft_cfg = LoraConfig(
        r=lora_spec["r"],
        lora_alpha=lora_spec["lora_alpha"],
        lora_dropout=0.0,
        use_rslora=lora_spec["use_rslora"],
        rank_pattern=lora_spec["rank_pattern"],
        target_modules=lora_spec["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    enable_gradient_checkpointing_on_model(model)

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = sum(p.numel() for _, p in named_trainable)
    routed = [n for n, _ in named_trainable if ".experts." in n]
    if routed:
        raise RuntimeError(f"FATAL: routed MXFP4 experts became trainable: {routed[:3]}")
    expected = lora_spec["expected_trainable_params"]
    if trainable != expected:
        raise RuntimeError(f"FATAL: trainable params {trainable:,} != expected {expected:,}")

    if args.smoke:
        rows = [
            {
                "task_id": "smoke-fib-01",
                "task_kind": "coding",
                "harness": "claude_code",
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
        "input_ids": [r["input_ids"] for r in prepared],
        "attention_mask": [r["attention_mask"] for r in prepared],
        "labels": [r["labels"] for r in prepared],
        "row_weight": [r["row_weight"] for r in prepared],
    })

    raw_dir = Path(plan["raw_out_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    sft_cfg = SFTConfig(**build_sft_config_kwargs(plan, raw_dir))

    param_groups = build_lora_plus_param_groups(
        named_trainable,
        lr_a=tcfg["learning_rate"],
        loraplus_lr_ratio=tcfg["loraplus_lr_ratio"],
        weight_decay=tcfg["weight_decay"],
    )
    optimizer = torch.optim.AdamW(param_groups, betas=tuple(tcfg["adam_betas"]), weight_decay=tcfg["weight_decay"])
    if adapter_plan is not None:
        adapter_plan.install(model, optimizer)
    ema = AdapterEMA(named_trainable, decay=tcfg["ema_decay"])
    ema_cb = EMAGradGuardCallback(named_trainable, ema)
    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
    collator = WeightedPreTokenizedCollator(pad_token_id=pad_id)
    lm_head_w = _get_lm_head_weight(model).detach()
    chunk_size = int(tcfg["lm_head_chunk_size"])

    class WeightedChunkedSFTTrainer(SFTTrainer):
        """L1-P0-5: Computes row-weighted assistant-only CE via chunked true-FP32 lm_head (zero full-vocab spike)."""

        def compute_loss(self, model_inner: Any, inputs: dict[str, Any], return_outputs: bool = False, **kwargs: Any) -> Any:
            row_weights = inputs.pop("row_weight")
            labels = inputs["labels"]
            hidden = _extract_backbone_hidden(
                model_inner,
                inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
            )[:, :-1, :]
            loss = chunked_weighted_sft_ce_loss(
                hidden,
                lm_head_w,
                labels[:, 1:],
                row_weights,
                chunk_size=chunk_size,
            )
            return (loss, None) if return_outputs else loss

    trainer = WeightedChunkedSFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        data_collator=collator,
        args=sft_cfg,
        optimizers=(optimizer, None),
        callbacks=[ema_cb],
    )
    res = trainer.train()
    if not torch.isfinite(torch.tensor(res.training_loss)):
        raise RuntimeError(f"Non-finite SFT training loss: {res.training_loss}")

    # L1-P0-4 hard assertion: EMA callback MUST have fired on every optimizer step!
    global_step = int(getattr(trainer.state, "global_step", 0))
    if ema.num_updates != global_step or ema.num_updates <= 0:
        raise RuntimeError(
            f"FATAL L1-P0-4 guard: ema.num_updates={ema.num_updates} != global_step={global_step}"
        )

    extensa_dir = Path(plan["extensa_out_dir"])
    with ema.apply_for_export():
        summary = export_trained_adapter(
            model,
            raw_dir,
            extensa_dir,
            params=params,
            adapter_plan=adapter_plan,
            allow_gdp=bool(args.allow_gdp),
        )
    tok.save_pretrained(str(raw_dir))
    print(
        f"[SFT PASS] loss={res.training_loss:.4f} exported={extensa_dir} "
        f"targets={summary['num_targets']} params={summary['total_params']:,} "
        f"ema_updates={ema.num_updates} grad_checks={ema_cb.grad_checks} "
        f"canary_weight_share={prep_stats['weight_summary']['canary_weight_share']:.3f} "
        f"collisions={summary['collisions']} skipped_experts={summary['skipped_experts']}"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage-A Native RFT / Unsloth SFT runner for NemoChonk Nano LoRA.")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="Local path or HF model ID")
    ap.add_argument("--dataset", type=Path, default=None, help="Native RFT JSONL (shared record contract)")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage1-sft"), help="Output directory")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=None, help="Optional base LoRA rank override (default: 16 unified, 64 legacy)")
    ap.add_argument("--alpha", type=int, default=None, help="Optional LoRA alpha override (default: 32 unified, 128 legacy)")
    ap.add_argument("--allow-gdp", action="store_true", help="Include 32 GDP layers in unified adapter (behind G-GDP)")
    ap.add_argument("--gdp-branch", default="A", choices=("A", "B", "C"), help="GDP module layout branch")
    ap.add_argument("--adapter-plan", type=Path, default=None, help="Verified gdp_parity_gate adapter-plan.json (or EXTENSA_ADAPTER_PLAN env)")
    ap.add_argument("--legacy-dense-r64", action="store_true", help="Use legacy dense-only r=64 / alpha=128 (no rsLoRA)")
    ap.add_argument("--lr", type=float, default=5e-5, help="Peak LoRA+ lr_A (lr_B = 4x lr_A; default: 5e-5)")
    ap.add_argument("--loraplus-lr-ratio", type=float, default=DEFAULT_LORAPLUS_RATIO, help="LoRA+ lr_B/lr_A ratio (default: 4.0)")
    ap.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY, help="Bias-corrected Adapter EMA decay (default: 0.92)")
    ap.add_argument("--min-canary-weight", type=float, default=DEFAULT_MIN_CANARY_WEIGHT, help="Minimum canary loss weight floor (default: 0.10)")
    ap.add_argument("--lm-head-chunk-size", type=int, default=DEFAULT_LM_HEAD_CHUNK_SIZE, help="Chunked lm_head token chunk Tc (default: 512)")
    ap.add_argument("--allow-foreign-control", action="store_true", help="Permit foreign Qwen4/Flash rows ONLY for Phase-0 ablation control")
    ap.add_argument("--max-steps", type=int, default=40, help="Total SFT steps")
    ap.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (global_batch=16)")
    ap.add_argument("--max-seq-len", type=int, default=49152, help="Max sequence length (default: 48K)")
    ap.add_argument("--pipeline-parallel", type=int, default=1, help="PP degree (1 for H200/PRO 6000, 2 for 2x A100)")
    ap.add_argument("--seed", type=int, default=20261229, help="Random seed")
    ap.add_argument("--smoke", action="store_true", help="1-prompt smoke test (max_steps=1, max_seq_len=2048)")
    ap.add_argument("--dry-run", action="store_true", help="Print validated training plan & exit ($0, no GPU/network)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    return run_training(plan, args)


if __name__ == "__main__":
    sys.exit(main())
