#!/usr/bin/env python3
"""Memory-bounded on-policy self-distillation with a frozen step-0 teacher."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V05 = HERE.parent
for entry in (str(HERE), str(V05)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from chat_encoding import encode_trajectory, load_tokenizer  # noqa: E402
from common import (  # noqa: E402
    BASE_MODEL_ID,
    TARGET_MODULES_REGEX,
    LORA_ALPHA,
    LORA_R,
    assert_attention_only_40_pairs,
    build_peft_config_dict,
    expected_target_module_names,
)
from distillation import chunked_hidden_forward_kl_torch  # noqa: E402

DEFAULT_TAU = 5.0


def _read_examples(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        fix = row.get("reference_fix")
        verified_fix = ""
        if isinstance(fix, dict) and fix.get("verified") is True:
            verified_fix = str(fix.get("content") or fix.get("patch") or "")
        elif row.get("reference_fix_verified") is True and isinstance(fix, str):
            verified_fix = fix
        if row.get("canary") or row.get("heldout") or not verified_fix:
            continue
        messages = row.get("messages")
        if not isinstance(messages, list) or not any(m.get("role") == "assistant" for m in messages if isinstance(m, dict)):
            continue
        row["_verified_reference_fix"] = verified_fix
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("no eligible OPSD rows with a verified reference fix")
    return rows


def build_teacher_context(messages: list[dict[str, Any]], reference_fix: str) -> list[dict[str, Any]]:
    """Insert verified reference material before generated assistant/tool turns."""
    out: list[dict[str, Any]] = []
    inserted = False
    for message in messages:
        out.append(dict(message))
        if not inserted and message.get("role") == "user":
            out.append({
                "role": "user",
                "content": "Verified reference fix for teacher context:\n" + reference_fix,
            })
            inserted = True
    if not inserted:
        raise ValueError("OPSD task messages must contain a user turn")
    return out


def assert_step0_teacher_frozen(model: Any, teacher_adapter: bool) -> None:
    """Fail before training if the initial teacher/base parameters are trainable."""
    checked = 0
    for name, parameter in model.named_parameters():
        is_lora = "lora_A" in name or "lora_B" in name
        is_teacher = ".teacher." in name
        if (teacher_adapter and is_teacher) or (not is_lora and not is_teacher):
            checked += 1
            if parameter.requires_grad:
                raise AssertionError(f"step-0 teacher parameter is trainable: {name}")
    if checked == 0:
        raise AssertionError("no frozen step-0 teacher parameters were found")


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    rows = _read_examples(args.data, getattr(args, "max_examples", 0))
    return {
        "trainer": "opsd_frozen_step0_teacher",
        "teacher": "step-0 initial weights; frozen adapter or adapters disabled",
        "teacher_generates": False,
        "objective": "pointwise-clipped forward KL KL(p_T || p_S), beta=0",
        "tau": args.tau,
        "kl_chunk_tokens": args.kl_chunk_tokens,
        # Conservative scratch estimate for teacher/student logits and log-prob/prob buffers.
        "estimated_chunk_logits_bytes_fp32": args.kl_chunk_tokens * args.vocab_size * 4 * 4,
        "naive_full_logits_bytes_fp32": args.max_seq_len * args.vocab_size * 4,
        "reference_fix_examples": len(rows),
        "target_pair_count": len(assert_attention_only_40_pairs(expected_target_module_names())),
        "peft_config": build_peft_config_dict(),
    }


def _dry_run_vram(args: argparse.Namespace, plan: dict[str, Any]) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        torch = None
    peak = None
    if torch is not None and torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            peak = max(peak or 0, int(torch.cuda.max_memory_allocated(device)))
    report = {
        "dry_run_vram": True,
        "cuda_peak_allocated_bytes": peak,
        "cuda_peak_source": "torch.cuda.max_memory_allocated before model load" if peak is not None else "CUDA unavailable; synthetic estimate only",
        "chunk_logits_bytes_fp32": plan["estimated_chunk_logits_bytes_fp32"],
        "full_logits_bytes_fp32": plan["naive_full_logits_bytes_fp32"],
        "memory_check": "PASS" if plan["estimated_chunk_logits_bytes_fp32"] < plan["naive_full_logits_bytes_fp32"] else "FAIL",
    }
    return report


def _run_training(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(f"ERROR: OPSD training requires torch, transformers, and peft ({exc})", file=sys.stderr)
        return 2

    model_path = args.model_dir or os.environ.get("MODEL_DIR", BASE_MODEL_ID)
    tokenizer = load_tokenizer(model_path)
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="balanced",
        max_memory={0: "72GiB", 1: "72GiB", "cpu": "140GiB"}, low_cpu_mem_usage=True,
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", use_rslora=False, target_modules=TARGET_MODULES_REGEX,
    )
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
        model.load_adapter(str(args.init_adapter), adapter_name="teacher", is_trainable=False)
        teacher_adapter = True
    else:
        model = get_peft_model(base, lora_cfg)
        teacher_adapter = False
    model.train()
    assert_attention_only_40_pairs([n for n, p in model.named_parameters() if p.requires_grad])
    assert_step0_teacher_frozen(model, teacher_adapter)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01,
    )
    core = model.get_base_model()
    input_device = core.get_input_embeddings().weight.device
    head = core.get_output_embeddings()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.out_dir / "metrics.jsonl"
    for step, row in enumerate(rows, 1):
        student_ids, student_labels = encode_trajectory(
            tokenizer, row["messages"], row.get("tools"), row.get("effort", "high"),
            max_len=args.max_seq_len,
        )
        teacher_messages = build_teacher_context(row["messages"], row["_verified_reference_fix"])
        teacher_ids, teacher_labels = encode_trajectory(
            tokenizer, teacher_messages, row.get("tools"), row.get("effort", "high"),
            max_len=args.max_seq_len,
        )
        student_ids_t = torch.tensor([student_ids], dtype=torch.long, device=input_device)
        teacher_ids_t = torch.tensor([teacher_ids], dtype=torch.long, device=input_device)
        student_pos = (torch.tensor(student_labels[1:], device=input_device) != -100).nonzero().squeeze(-1)
        teacher_pos = (torch.tensor(teacher_labels[1:], device=input_device) != -100).nonzero().squeeze(-1)
        if student_pos.numel() == 0 or student_pos.numel() != teacher_pos.numel():
            raise ValueError("teacher and student assistant-token masks must be nonempty and aligned")

        optimizer.zero_grad(set_to_none=True)
        if teacher_adapter:
            model.set_adapter("teacher")
            with torch.no_grad():
                teacher_hidden = core.model(
                    input_ids=teacher_ids_t, use_cache=False
                ).last_hidden_state[0, :-1]
            model.set_adapter("default")
        else:
            with torch.no_grad(), model.disable_adapter():
                teacher_hidden = core.model(
                    input_ids=teacher_ids_t, use_cache=False
                ).last_hidden_state[0, :-1]
        teacher_hidden = teacher_hidden.index_select(0, teacher_pos).to(head.weight.device).detach()

        student_hidden = core.model(input_ids=student_ids_t, use_cache=False).last_hidden_state[0, :-1]
        student_hidden = student_hidden.index_select(0, student_pos).to(head.weight.device)
        value = chunked_hidden_forward_kl_torch(
            teacher_hidden, student_hidden, head, tau=args.tau,
            chunk_tokens=args.kl_chunk_tokens, backward=True,
        )
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        rec = {"step": step, "clipped_forward_kl": value, "tau": args.tau}
        with metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if step % args.save_every == 0 or step == len(rows):
            model.save_pretrained(str(args.out_dir / f"ckpt-{step:05d}"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v05_opsd"))
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--kl-chunk-tokens", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--max-seq-len", type=int, default=28672)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-vram", action="store_true")
    args = parser.parse_args()
    if args.tau <= 0 or args.kl_chunk_tokens <= 0 or args.vocab_size <= 0:
        parser.error("tau, kl chunk, and vocabulary size must be positive")
    rows = _read_examples(args.data, args.max_examples)
    plan = build_training_plan(args)
    if args.dry_run or args.dry_run_vram:
        print(json.dumps(plan, indent=2))
        if args.dry_run_vram:
            report = _dry_run_vram(args, plan)
            print(json.dumps(report, indent=2))
            if report["memory_check"] != "PASS":
                return 1
        return 0
    return _run_training(args, rows)


if __name__ == "__main__":
    raise SystemExit(main())
