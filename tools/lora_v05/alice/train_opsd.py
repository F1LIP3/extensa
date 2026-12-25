#!/usr/bin/env python3
"""Memory-bounded on-policy self-distillation with a frozen step-0 teacher."""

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
V05 = HERE.parent
for entry in (str(HERE), str(V05)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import sanitize_adapter  # noqa: E402
from chat_encoding import (  # noqa: E402
    encode_aligned_opsd_pair,
    encode_trajectory,
    load_tokenizer,
    merge_teacher_context,
)
from common import (  # noqa: E402
    BASE_MODEL_ID,
    KL_CEILING,
    LORA_ALPHA,
    LORA_R,
    TARGET_MODULES_REGEX,
    assert_attention_only_40_pairs,
    build_peft_config_dict,
    expected_target_module_names,
    validate_lora_export,
)
from distillation import (  # noqa: E402
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_LORA_SEED,
    DEFAULT_MAX_SEQ_LEN,
    OPSD_TAU_MAX,
    OPSD_TAU_MIN,
    QWEN4_VOCAB_SIZE,
    build_cpu_ple_device_map,
    chunked_hidden_forward_kl_torch,
    chunked_unclipped_forward_kl_torch,
    forward_hidden_states,
    seed_lora_init,
    warmup_cosine_lr_multiplier,
)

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
        if not isinstance(messages, list) or not any(
            isinstance(m, dict) and m.get("role") == "assistant" for m in messages
        ):
            continue
        row["_verified_reference_fix"] = verified_fix
        rows.append(row)
        if limit and len(rows) >= limit:
            break
    if not rows:
        raise ValueError("no eligible OPSD rows with a verified reference fix")
    return rows


def _read_probes(probe_path: Path | None, limit: int = 4) -> list[dict[str, Any]]:
    if probe_path is None or not probe_path.is_file():
        return []
    probes: list[dict[str, Any]] = []
    for line in probe_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, dict) and isinstance(row.get("messages"), list):
            probes.append(row)
            if len(probes) >= limit:
                break
    return probes


def build_teacher_context(messages: list[dict[str, Any]], reference_fix: str) -> list[dict[str, Any]]:
    """Merge verified reference material into the first user turn (zero consecutive user turns)."""
    return merge_teacher_context(messages, reference_fix)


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


def _validate_tau(tau: float) -> None:
    if not (OPSD_TAU_MIN <= tau <= OPSD_TAU_MAX):
        raise ValueError(
            f"OPSD forward-KL clip tau={tau} must lie in [{OPSD_TAU_MIN}, {OPSD_TAU_MAX}] "
            "(values like 0.25-0.50 zero out gradients on mistaken coding tokens)"
        )


def _save_atomic_checkpoint(
    model: Any,
    optimizer: Any,
    step: int,
    out_dir: Path,
    extra_state: dict[str, Any] | None = None,
) -> Path:
    ckpt_dir = out_dir / f"ckpt-{step:05d}"
    tmp_dir = out_dir / f".ckpt-{step:05d}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir))
    cfg_path = tmp_dir / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    scan = sanitize_adapter.scan_path(tmp_dir, fix=True, check_lora_spec=True)
    if not scan["passed"]:
        raise RuntimeError(f"OPSD checkpoint failed sanitize_adapter check: {scan}")
    validate_lora_export(tmp_dir)
    state = {"step": step}
    if extra_state:
        state.update(extra_state)
    (tmp_dir / "trainer_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    import torch

    torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)
    return ckpt_dir


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    _validate_tau(args.tau)
    rows = _read_examples(args.data, getattr(args, "max_examples", 0))
    global_batch = max(1, int(getattr(args, "global_batch", 8)))
    total_steps = max(1, math.ceil(len(rows) / float(global_batch)))
    chunk_bytes = args.kl_chunk_tokens * args.vocab_size * 4 * 5
    full_bytes = args.max_seq_len * args.vocab_size * 4 * 3
    return {
        "trainer": "opsd_frozen_step0_teacher",
        "base_model_id": BASE_MODEL_ID,
        "teacher": "step-0 initial weights; frozen adapter or adapters disabled",
        "teacher_generates": False,
        "objective": "pointwise-clipped forward KL KL(p_T || p_S), beta=0",
        "tau": args.tau,
        "tau_allowed_range": [OPSD_TAU_MIN, OPSD_TAU_MAX],
        "kl_chunk_tokens": args.kl_chunk_tokens,
        "vocab_size": args.vocab_size,
        "max_seq_len": args.max_seq_len,
        "global_batch": global_batch,
        "total_optimizer_steps": total_steps,
        "lr": args.lr,
        "lr_schedule": "10pct_linear_warmup_cosine_min_0.1",
        "seed": int(getattr(args, "seed", DEFAULT_LORA_SEED)),
        "kl_ceiling": float(getattr(args, "kl_ceiling", KL_CEILING)),
        "kl_check_every": int(getattr(args, "kl_check_every", 4)),
        "cpu_ple_offload": True,
        "manual_vjp_chunked_backward": True,
        "estimated_chunk_logits_bytes_fp32": chunk_bytes,
        "naive_full_logits_bytes_fp32": full_bytes,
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
    weights_gib_per_gpu = 33.0
    ckpt_acts_gib = 5.0 * (float(args.max_seq_len) / 16384.0)
    chunk_gib = plan["estimated_chunk_logits_bytes_fp32"] / float(1024 ** 3)
    estimated_peak_gib = round(weights_gib_per_gpu + ckpt_acts_gib + chunk_gib + 2.0, 2)
    fits_80gib = estimated_peak_gib < 76.0
    report = {
        "dry_run_vram": True,
        "cuda_peak_allocated_bytes": peak,
        "cuda_peak_source": (
            "torch.cuda.max_memory_allocated before model load"
            if peak is not None
            else "CUDA unavailable; analytical estimate with CPU-PLE + manual-VJP"
        ),
        "cpu_ple_offload": True,
        "estimated_peak_vram_gib_per_gpu": estimated_peak_gib,
        "chunk_logits_bytes_fp32": plan["estimated_chunk_logits_bytes_fp32"],
        "full_logits_bytes_fp32": plan["naive_full_logits_bytes_fp32"],
        "memory_check": (
            "PASS"
            if (plan["estimated_chunk_logits_bytes_fp32"] < plan["naive_full_logits_bytes_fp32"] and fits_80gib)
            else "FAIL"
        ),
    }
    return report


def _measure_unprivileged_base_kl(
    model: Any,
    core: Any,
    head: Any,
    input_device: Any,
    encoded_probes: list[tuple[Any, Any]],
    chunk_tokens: int,
) -> float:
    """Measure exact unprivileged KL(pi_base || pi_student) on probe batch (no grad)."""
    import torch

    total_kl = 0.0
    total_toks = 0
    with torch.no_grad():
        for ids_t, pos_t in encoded_probes:
            with model.disable_adapter():
                base_h = forward_hidden_states(core, ids_t)
                base_h = base_h.index_select(0, pos_t.to(base_h.device)).to(head.weight.device)
            stu_h = forward_hidden_states(core, ids_t)
            stu_h = stu_h.index_select(0, pos_t.to(stu_h.device)).to(head.weight.device)
            n_tok = int(pos_t.numel())
            kl = chunked_unclipped_forward_kl_torch(base_h, stu_h, head, chunk_tokens=chunk_tokens)
            total_kl += kl * n_tok
            total_toks += n_tok
            del base_h, stu_h
    return total_kl / float(max(1, total_toks))


def _run_training(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(f"ERROR: OPSD training requires torch, transformers, and peft ({exc})", file=sys.stderr)
        return 2

    stop_flag = {"requested": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"[opsd][signal] received {signum}; will save atomic checkpoint after current step", flush=True)
        stop_flag["requested"] = True

    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    model_path = args.model_dir or os.environ.get("MODEL_DIR", BASE_MODEL_ID)
    tokenizer = load_tokenizer(model_path)

    # Pre-filter & align OPSD student/teacher pairs before loading weights or stepping.
    aligned_rows: list[tuple[list[int], list[int], list[int], list[int]]] = []
    skipped_rows = 0
    for row in rows:
        teacher_messages = build_teacher_context(row["messages"], row["_verified_reference_fix"])
        pair = encode_aligned_opsd_pair(
            tokenizer,
            row["messages"],
            teacher_messages,
            row.get("tools"),
            str(row.get("effort", "high")),
            max_len=args.max_seq_len,
        )
        if pair is None:
            skipped_rows += 1
            continue
        aligned_rows.append(pair)
    if not aligned_rows:
        raise ValueError(f"all {len(rows)} OPSD rows were filtered out due to truncation/alignment mismatch")
    if skipped_rows:
        print(f"[opsd] pre-filtered {skipped_rows}/{len(rows)} unaligned/overlong pairs", flush=True)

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
        model.load_adapter(str(args.init_adapter), adapter_name="teacher", is_trainable=False)
        model.set_adapter("default")
        teacher_adapter = True
    else:
        model = get_peft_model(base, lora_cfg)
        teacher_adapter = False
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert_attention_only_40_pairs([n for n, p in model.named_parameters() if p.requires_grad])
    assert_step0_teacher_frozen(model, teacher_adapter)

    global_batch = max(1, int(args.global_batch))
    total_steps = max(1, math.ceil(len(aligned_rows) / float(global_batch)))
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: warmup_cosine_lr_multiplier(s, total_steps, warmup_frac=0.10, min_lr_ratio=0.10),
    )

    core = model.get_base_model()
    input_device = core.get_input_embeddings().weight.device
    head = core.get_output_embeddings()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.out_dir / "metrics.jsonl"

    probe_path = args.probe_data
    if probe_path is None and (args.data.parent / "probes.jsonl").is_file():
        probe_path = args.data.parent / "probes.jsonl"
    raw_probes = _read_probes(probe_path, limit=args.probe_limit)
    encoded_probes: list[tuple[Any, Any]] = []
    for p in raw_probes:
        p_ids, p_labels = encode_trajectory(
            tokenizer, p["messages"], p.get("tools"), str(p.get("effort", "high")),
            max_len=min(args.max_seq_len, 2048),
        )
        p_pos = [i for i, lbl in enumerate(p_labels[1:]) if lbl != -100]
        if p_pos:
            encoded_probes.append((
                torch.tensor([p_ids], dtype=torch.long, device=input_device),
                torch.tensor(p_pos, dtype=torch.long),
            ))

    global_step = 0
    accum = 0
    kl_accum = 0.0
    argmax_clip_accum = 0.0
    step_student_batch: list[tuple[Any, Any]] = []
    t_start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    def _flush_step() -> bool:
        nonlocal global_step, accum, kl_accum, argmax_clip_accum, step_student_batch
        if accum <= 0:
            return False
        renorm = float(global_batch) / float(accum)
        if abs(renorm - 1.0) > 1e-6:
            for p in trainable:
                if p.grad is not None:
                    p.grad.mul_(renorm)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        mean_kl = kl_accum / float(accum)
        mean_clip = argmax_clip_accum / float(accum)
        unpriv_base_kl: float | None = None
        if args.kl_check_every > 0 and (global_step % args.kl_check_every == 0):
            probe_batch = encoded_probes if encoded_probes else step_student_batch[: args.probe_limit]
            if probe_batch:
                unpriv_base_kl = _measure_unprivileged_base_kl(
                    model, core, head, input_device, probe_batch, args.kl_chunk_tokens,
                )

        rec: dict[str, Any] = {
            "step": global_step,
            "accum_rows": accum,
            "clipped_forward_kl": round(mean_kl, 6),
            "argmax_clipped_frac": round(mean_clip, 6),
            "tau": args.tau,
            "lr": round(current_lr, 10),
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        if unpriv_base_kl is not None:
            rec["unprivileged_base_kl"] = round(unpriv_base_kl, 6)
        with metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

        accum = 0
        kl_accum = 0.0
        argmax_clip_accum = 0.0
        step_student_batch = []

        if global_step % args.save_every == 0:
            _save_atomic_checkpoint(model, optimizer, global_step, args.out_dir)
        if unpriv_base_kl is not None and unpriv_base_kl > args.kl_ceiling:
            print(
                f"[opsd][early-stop] unprivileged_base_kl={unpriv_base_kl:.6f} > ceiling {args.kl_ceiling:.6f}",
                flush=True,
            )
            return True
        return False

    scale = 1.0 / float(global_batch)
    for student_ids, teacher_ids, student_pos_list, teacher_pos_list in aligned_rows:
        if stop_flag["requested"]:
            break
        student_ids_t = torch.tensor([student_ids], dtype=torch.long, device=input_device)
        teacher_ids_t = torch.tensor([teacher_ids], dtype=torch.long, device=input_device)
        student_pos = torch.tensor(student_pos_list, dtype=torch.long)
        teacher_pos = torch.tensor(teacher_pos_list, dtype=torch.long)
        if student_pos.numel() == 0 or student_pos.numel() != teacher_pos.numel():
            raise ValueError("teacher and student assistant-token masks must be nonempty and aligned")

        if teacher_adapter:
            model.set_adapter("teacher")
            with torch.no_grad():
                teacher_hidden = forward_hidden_states(core, teacher_ids_t)
            model.set_adapter("default")
        else:
            with torch.no_grad(), model.disable_adapter():
                teacher_hidden = forward_hidden_states(core, teacher_ids_t)
        teacher_hidden = teacher_hidden.index_select(0, teacher_pos.to(teacher_hidden.device)).to(head.weight.device).detach()

        student_hidden = forward_hidden_states(core, student_ids_t)
        student_hidden = student_hidden.index_select(0, student_pos.to(student_hidden.device)).to(head.weight.device)
        stats = chunked_hidden_forward_kl_torch(
            teacher_hidden,
            student_hidden,
            head,
            tau=args.tau,
            chunk_tokens=args.kl_chunk_tokens,
            backward=True,
            loss_scale=scale,
            return_stats=True,
        )
        del teacher_hidden, student_hidden
        accum += 1
        kl_accum += float(stats["clipped_forward_kl"])
        argmax_clip_accum += float(stats["argmax_clipped_frac"])
        if not encoded_probes and len(step_student_batch) < args.probe_limit:
            step_student_batch.append((student_ids_t, student_pos))

        if accum >= global_batch:
            if _flush_step():
                stop_flag["requested"] = True
                break

    if accum > 0 and not stop_flag["requested"]:
        stop_flag["requested"] = _flush_step()

    final_dir = _save_atomic_checkpoint(model, optimizer, global_step, args.out_dir)
    print(f"[opsd] saved final sanitized checkpoint to {final_dir}", flush=True)
    return 1 if args.fail_on_stop and stop_flag["requested"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v05_opsd"))
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--probe-data", type=Path, help="Optional unprivileged probes.jsonl for base-KL checks")
    parser.add_argument("--probe-limit", type=int, default=4)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--kl-chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument("--vocab-size", type=int, default=QWEN4_VOCAB_SIZE)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--global-batch", type=int, default=8)
    parser.add_argument("--kl-ceiling", type=float, default=KL_CEILING)
    parser.add_argument("--kl-check-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_LORA_SEED)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-vram", action="store_true")
    parser.add_argument("--fail-on-stop", action="store_true")
    args = parser.parse_args()
    if args.kl_chunk_tokens <= 0 or args.vocab_size <= 0 or args.global_batch <= 0:
        parser.error("kl chunk, vocabulary size, and global batch must be positive")
    try:
        _validate_tau(args.tau)
    except ValueError as exc:
        parser.error(str(exc))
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
