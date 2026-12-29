#!/usr/bin/env python3
"""Stage-1 Unsloth + TRL SFT warm-start runner for NemoChonk Nano LoRA (Day-2 prep).

Runs clean BF16 LoRA training over packed MXFP4 NemoChonk Nano (UNSLOTH_MXFP4_KEEP_PACKED=1)
targeting ONLY the 152 lossless BF16 dense linear matrices (8 DSA + 28 MoE latent +
28 shared experts + 4 dense FFNs = 58,064,896 params @ r=64; 0 GDP, 0 routed MXFP4 experts),
then deterministically exports the trained adapter via export_unsloth_lora_to_extensa.py.

Supports --dry-run (pure stdlib, ZERO GPU/torch/API/RunPod usage) and --smoke (1-prompt
smoke test matching 02_lora_stack_and_alice.md §4.1 on a provisioned GPU host).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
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


def expected_param_count(params: dict[str, Any], rank: int) -> tuple[int, int]:
    targets = expected_lossless_dense_targets(params)
    total_params = sum(rank * (spec.out_features + spec.in_features) for spec in targets.values())
    return len(targets), total_params


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    params = load_params(params_path=args.params, model_dir=args.model_dir)
    blocks = build_topology(params)
    target_re = build_unsloth_target_regex(params, blocks)
    n_targets, total_params = expected_param_count(params, args.rank)
    dsa_blocks = [b.block_idx for b in blocks if b.mixer == "dsa"]

    return {
        "stage": "sft_smoke" if args.smoke else "stage1_sft_warmstart",
        "model": str(args.model),
        "dataset": str(args.dataset) if args.dataset else ("<1-prompt-smoke>" if args.smoke else "<unset>"),
        "raw_out_dir": str(args.out_dir / "unsloth_raw"),
        "extensa_out_dir": str(args.out_dir / "extensa_lora"),
        "env": {
            "UNSLOTH_MXFP4_KEEP_PACKED": "1",
            "UNSLOTH_FSDP2": "0" if args.pipeline_parallel > 1 else "0",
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
            "warmup_ratio": 0.0 if args.smoke else 0.05,
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            "use_gradient_checkpointing": "unsloth",
            "assistant_only_loss": True,
            "seed": args.seed,
        },
    }


def run_training(plan: dict[str, Any], args: argparse.Namespace) -> int:
    os.environ["UNSLOTH_MXFP4_KEEP_PACKED"] = "1"
    if args.pipeline_parallel > 1:
        os.environ["UNSLOTH_PARALLEL"] = f"pp={args.pipeline_parallel}"
        os.environ["UNSLOTH_FSDP2"] = "0"

    import torch  # type: ignore[import-not-found]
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

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    routed = [n for n, p in model.named_parameters() if p.requires_grad and ".experts." in n]
    if routed:
        raise RuntimeError(f"FATAL: routed MXFP4 experts became trainable: {routed[:3]}")
    expected = lcfg["expected_trainable_params"]
    if trainable != expected:
        raise RuntimeError(f"FATAL: trainable params {trainable:,} != expected {expected:,}")

    if args.smoke:
        prompt = tok.apply_chat_template(
            [
                {"role": "user", "content": "Write a 3-line Python function returning Fibonacci(n)."},
                {
                    "role": "assistant",
                    "reasoning_content": "Iterative loop in O(n).",
                    "content": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a + b\n    return a",
                },
            ],
            tokenize=False,
        )
        ds = Dataset.from_dict({"text": [prompt]})
    else:
        if args.dataset is None or not args.dataset.is_file():
            raise FileNotFoundError(f"SFT dataset JSONL not found: {args.dataset}")
        rows = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
        texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
        ds = Dataset.from_dict({"text": texts})

    raw_dir = Path(plan["raw_out_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(raw_dir),
            max_steps=tcfg["max_steps"],
            per_device_train_batch_size=tcfg["per_device_train_batch_size"],
            gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
            bf16=True,
            learning_rate=tcfg["learning_rate"],
            warmup_ratio=tcfg["warmup_ratio"],
            lr_scheduler_type=tcfg["lr_scheduler_type"],
            weight_decay=tcfg["weight_decay"],
            logging_steps=1,
            save_strategy="no",
            dataset_text_field="text",
            max_length=tcfg["max_seq_length"],
            seed=tcfg["seed"],
            report_to="none",
        ),
    )
    res = trainer.train()
    if not torch.isfinite(torch.tensor(res.training_loss)):
        raise RuntimeError(f"Non-finite SFT training loss: {res.training_loss}")

    model.save_pretrained(str(raw_dir))
    extensa_dir = Path(plan["extensa_out_dir"])
    summary = export_adapter(raw_dir, extensa_dir, params=load_params(args.params, args.model_dir))
    print(
        f"[SFT PASS] loss={res.training_loss:.4f} exported={extensa_dir} "
        f"targets={summary['num_targets']} params={summary['total_params']:,} "
        f"collisions={summary['collisions']} skipped_experts={summary['skipped_experts']}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-1 Unsloth + TRL SFT runner for NemoChonk Nano LoRA.")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="Local path or HF model ID")
    ap.add_argument("--dataset", type=Path, default=None, help="Merged Stage-1 SFT JSONL from build_sft_mix.py")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage1-sft"), help="Output directory")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=64, help="LoRA rank (default: 64)")
    ap.add_argument("--alpha", type=int, default=128, help="LoRA alpha (default: 128)")
    ap.add_argument("--lr", type=float, default=4e-5, help="Peak learning rate (default: 4e-5)")
    ap.add_argument("--max-steps", type=int, default=40, help="Total SFT steps (blueprint: 35-45)")
    ap.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps (global_batch=16)")
    ap.add_argument("--max-seq-len", type=int, default=49152, help="Max sequence length (default: 48K)")
    ap.add_argument("--pipeline-parallel", type=int, default=1, help="PP degree (1 for H200, 2 for ALICE 2x A100)")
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
