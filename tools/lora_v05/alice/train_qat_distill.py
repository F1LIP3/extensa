#!/usr/bin/env python3
"""Optional post-winner pure-KL merge-aware Q6_32 QAD polish with immutable BF16 MoE experts.

Designed strictly as a conditional ~20-minute post-winner polish if Deploy KLD > 0.022:
  - Filters to passing trajectories (`v_exec == 1`) + anchors only (never trains on failed code).
  - Uses a frozen copy of the winning trained adapter (`--init-adapter`) as the BF16 teacher.
  - Pure-KL objective (`coef=1.0`, `temperature=1.0`, no T^2 multiplier; NVIDIA QAD arXiv:2601.20088).
  - Merge-aware weight-only fake-`Q6_32` on `W_base + (alpha/r) * B @ A` (BF16 activations) for
    the 40 `self_attn.{q,k,v,o}_proj` projections, matching Extensa's exact load-time merge + Q6_32.
  - Verifies frozen BF16 MoE expert checksums at start and end only (never per step).
"""

from __future__ import annotations

import argparse
import contextlib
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
from chat_encoding import encode_trajectory, load_tokenizer  # noqa: E402
from common import (  # noqa: E402
    BASE_MODEL_ID,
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
    assert_expert_checksums,
    build_cpu_ple_device_map,
    chunked_qat_distill_torch,
    ddp_gradient_equivalence_smoke_test,
    fake_q6_32_quantize_torch,
    forward_hidden_states,
    frozen_expert_checksums,
    seed_lora_init,
    warmup_cosine_lr_multiplier,
)


def qat_distill_loss(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    coef: float = 1.0,
    temperature: float = 1.0,
) -> Any:
    """Exact (1-coef)*CE + coef*KL(p_T || p_S), with no T-squared multiplier."""
    import torch.nn.functional as F

    if not 0.0 <= coef <= 1.0 or temperature <= 0:
        raise ValueError("coef must be in [0,1] and temperature must be positive")
    student_logp = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_logp = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    ce = F.cross_entropy(
        student_logits.float().reshape(-1, student_logits.shape[-1]) / temperature,
        labels.reshape(-1),
        reduction="mean",
    )
    kl = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1).mean()
    return (1.0 - coef) * ce + coef * kl


def run_ddp_smoke_test() -> dict[str, float]:
    """CPU-safe two-step single-vs-two-shard DDP gradient-equivalence preflight."""
    return ddp_gradient_equivalence_smoke_test(tolerance=1e-10)


def _is_eligible_qad_trajectory(traj: dict[str, Any], parent: dict[str, Any] | None = None) -> bool:
    if traj.get("canary") or traj.get("heldout"):
        return False
    messages = traj.get("messages")
    if not isinstance(messages, list) or not any(
        isinstance(m, dict) and m.get("role") == "assistant" for m in messages
    ):
        return False
    source = str(traj.get("source") or (parent.get("source") if parent else "") or "")
    harness = str(traj.get("harness") or (parent.get("harness") if parent else "") or "")
    is_anchor = (
        source == "code_math_anchor"
        or harness == "plain"
        or bool(traj.get("is_anchor"))
        or bool(parent.get("is_anchor") if parent else False)
    )
    v_exec = traj.get("v_exec")
    if v_exec is not None:
        return int(v_exec) == 1
    return is_anchor


def _read_examples(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        if row.get("canary") or row.get("heldout"):
            continue
        trajectories = row.get("trajectories")
        if isinstance(trajectories, list):
            for t in trajectories:
                if not isinstance(t, dict) or not _is_eligible_qad_trajectory(t, parent=row):
                    continue
                merged = dict(t)
                if "tools" not in merged and "tools" in row:
                    merged["tools"] = row["tools"]
                if "effort" not in merged and "effort" in row:
                    merged["effort"] = row["effort"]
                if "source" not in merged and "source" in row:
                    merged["source"] = row["source"]
                rows.append(merged)
        elif _is_eligible_qad_trajectory(row):
            rows.append(row)
        if limit and len(rows) >= limit:
            rows = rows[:limit]
            break
    if not rows:
        raise ValueError("no eligible QAD polish trajectories found (requires v_exec==1 or anchor rows)")
    return rows


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    examples = _read_examples(args.data, getattr(args, "max_examples", 0))
    global_batch = max(1, int(getattr(args, "global_batch", 8)))
    total_steps = max(1, math.ceil(len(examples) / float(global_batch)))
    return {
        "trainer": "post_winner_pure_kl_q6_32_qad_polish",
        "base_model_id": BASE_MODEL_ID,
        "objective": "(1-coef)*CE + coef*forward_KL(p_T || p_S)",
        "pure_kl_qad": args.coef == 1.0,
        "coef": args.coef,
        "temperature": args.temperature,
        "temperature_squared_multiplier": False,
        "teacher": (
            "frozen trained winner adapter (teacher), fake-Q6_32 disabled, no_grad"
            if getattr(args, "init_adapter", None)
            else "base model (no init_adapter provided), fake-Q6_32 disabled, no_grad"
        ),
        "student_fake_q6_32_merge_aware": True,
        "student_fake_nvfp4": False,
        "data_filter": "v_exec==1 and anchors only",
        "frozen_moe_bf16_bitwise_guard": True,
        "expert_checksum_schedule": "start_and_end_only",
        "cpu_ple_offload": True,
        "manual_vjp_chunked_backward": True,
        "ddp_smoke_test": run_ddp_smoke_test(),
        "kl_chunk_tokens": args.kl_chunk_tokens,
        "max_seq_len": args.max_seq_len,
        "global_batch": global_batch,
        "total_optimizer_steps": total_steps,
        "target_pair_count": len(assert_attention_only_40_pairs(expected_target_module_names())),
        "examples": len(examples),
        "peft_config": build_peft_config_dict(),
    }


class _MergeAwareQ6Controller:
    """Toggleable merge-aware Q6_32 STE wrapper around one PEFT LoRA Linear module."""

    def __init__(self, module: Any) -> None:
        self.module = module
        self.enabled = False
        self._orig_forward = module.forward

    def forward(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        if not self.enabled or getattr(self.module, "disable_adapters", False):
            return self._orig_forward(x, *args, **kwargs)
        import torch.nn.functional as F

        active = getattr(self.module, "active_adapters", ["default"])
        if isinstance(active, str):
            active = [active]
        base_layer = self.module.base_layer
        weight = base_layer.weight
        for adapter in active:
            if adapter not in self.module.lora_A:
                continue
            lora_a = self.module.lora_A[adapter].weight
            lora_b = self.module.lora_B[adapter].weight
            scaling = self.module.scaling[adapter]
            delta = (lora_b.float() @ lora_a.float()) * float(scaling)
            weight = weight + delta.to(dtype=weight.dtype)
        w_q6 = fake_q6_32_quantize_torch(weight, enabled=True, group_size=32)
        return F.linear(x.to(dtype=w_q6.dtype), w_q6, base_layer.bias)


def _install_fake_quantizers(model: Any) -> list[_MergeAwareQ6Controller]:
    """Attach merge-aware weight-only fake-Q6_32 controllers to the 40 attention LoRA modules."""
    import torch

    targets = expected_target_module_names()
    quantizers: list[_MergeAwareQ6Controller] = []
    for name, module in list(model.named_modules()):
        normalized = name.removeprefix("base_model.model.")
        if not any(normalized.endswith(target) for target in targets):
            continue
        base_layer = getattr(module, "base_layer", None)
        if not isinstance(base_layer, torch.nn.Linear):
            continue
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        controller = _MergeAwareQ6Controller(module)
        module.forward = controller.forward
        quantizers.append(controller)
    if len(quantizers) != 40:
        raise RuntimeError(f"expected 40 merge-aware Q6_32 LoRA paths, found {len(quantizers)}")
    model._v05_q6_quantizers = quantizers
    return quantizers


@contextlib.contextmanager
def _quantization_mode(quantizers: list[Any], enabled: bool):
    old = [q.enabled for q in quantizers]
    try:
        for quantizer in quantizers:
            quantizer.enabled = enabled
        yield
    finally:
        for quantizer, previous in zip(quantizers, old):
            quantizer.enabled = previous


def _save_atomic_checkpoint(model: Any, optimizer: Any, step: int, out_dir: Path) -> Path:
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
        raise RuntimeError(f"QAD checkpoint failed sanitize_adapter check: {scan}")
    validate_lora_export(tmp_dir)
    (tmp_dir / "trainer_state.json").write_text(
        json.dumps({"step": step}, indent=2) + "\n", encoding="utf-8"
    )
    import torch

    torch.save(optimizer.state_dict(), tmp_dir / "optimizer.pt")
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)
    return ckpt_dir


def _run_training(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(f"ERROR: QAD polish requires torch, transformers, and peft ({exc})", file=sys.stderr)
        return 2

    stop_flag = {"requested": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"[qad][signal] received {signum}; will save atomic checkpoint after current step", flush=True)
        stop_flag["requested"] = True

    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    run_ddp_smoke_test()
    model_path = args.model_dir or os.environ.get("MODEL_DIR", BASE_MODEL_ID)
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

    # Hash frozen BF16 MoE experts ONCE at start (verified again ONCE at end, never per step).
    expert_snapshot = frozen_expert_checksums(base)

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
        has_teacher_adapter = True
        for name, param in model.named_parameters():
            if ".teacher." in name and param.requires_grad:
                raise AssertionError(f"frozen QAD teacher adapter parameter is trainable: {name}")
    else:
        print(
            "[qad][warn] --init-adapter not provided; falling back to base teacher (disable_adapter). "
            "For post-winner Q6_32 polish, always pass --init-adapter <winner_dir>.",
            file=sys.stderr,
            flush=True,
        )
        model = get_peft_model(base, lora_cfg)
        has_teacher_adapter = False

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert_attention_only_40_pairs([n for n, p in model.named_parameters() if p.requires_grad])
    quantizers = _install_fake_quantizers(model)

    global_batch = max(1, int(args.global_batch))
    total_steps = max(1, math.ceil(len(rows) / float(global_batch)))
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

    global_step = 0
    accum = 0
    loss_accum = 0.0
    ce_accum = 0.0
    kl_accum = 0.0
    t_start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    def _flush_step() -> None:
        nonlocal global_step, accum, loss_accum, ce_accum, kl_accum
        if accum <= 0:
            return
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
        rec = {
            "step": global_step,
            "accum_rows": accum,
            "loss": round(loss_accum / float(accum), 6),
            "ce": round(ce_accum / float(accum), 6),
            "forward_kl": round(kl_accum / float(accum), 6),
            "coef": args.coef,
            "temperature": args.temperature,
            "lr": round(current_lr, 10),
            "elapsed_s": round(time.monotonic() - t_start, 2),
        }
        with metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        accum = 0
        loss_accum = 0.0
        ce_accum = 0.0
        kl_accum = 0.0
        if global_step % args.save_every == 0:
            _save_atomic_checkpoint(model, optimizer, global_step, args.out_dir)

    scale = 1.0 / float(global_batch)
    for idx, row in enumerate(rows, 1):
        if stop_flag["requested"]:
            break
        ids, labels = encode_trajectory(
            tokenizer,
            row["messages"],
            row.get("tools"),
            str(row.get("effort", "high")),
            max_len=args.max_seq_len,
        )
        token_positions = [i for i, label in enumerate(labels[1:]) if label != -100]
        target_ids = [label for label in labels[1:] if label != -100]
        if not token_positions:
            raise ValueError(f"row {idx} has no supervised assistant tokens")
        ids_t = torch.tensor([ids], dtype=torch.long, device=input_device)
        pos_t = torch.tensor(token_positions, dtype=torch.long)
        labels_t = torch.tensor(target_ids, dtype=torch.long, device=head.weight.device)

        if has_teacher_adapter:
            model.set_adapter("teacher")
            with _quantization_mode(quantizers, False), torch.no_grad():
                teacher_hidden = forward_hidden_states(core, ids_t)
                teacher_hidden = teacher_hidden.index_select(0, pos_t.to(teacher_hidden.device)).to(head.weight.device).detach()
            model.set_adapter("default")
        else:
            with _quantization_mode(quantizers, False), torch.no_grad(), model.disable_adapter():
                teacher_hidden = forward_hidden_states(core, ids_t)
                teacher_hidden = teacher_hidden.index_select(0, pos_t.to(teacher_hidden.device)).to(head.weight.device).detach()

        # Keep manual-VJP student_hidden.backward(h_leaf.grad) inside _quantization_mode(quantizers, True)
        # so gradient-checkpointing recomputation uses identical merge-aware fake-Q6_32 weights.
        with _quantization_mode(quantizers, True):
            student_hidden = forward_hidden_states(core, ids_t)
            student_hidden = student_hidden.index_select(0, pos_t.to(student_hidden.device)).to(head.weight.device)
            stats = chunked_qat_distill_torch(
                student_hidden,
                teacher_hidden,
                head,
                labels_t,
                coef=args.coef,
                temperature=args.temperature,
                chunk_tokens=args.kl_chunk_tokens,
                backward=True,
                loss_scale=scale,
            )
        del teacher_hidden, student_hidden
        accum += 1
        loss_accum += stats["loss"]
        ce_accum += stats["ce"]
        kl_accum += stats["forward_kl"]

        if accum >= global_batch:
            _flush_step()

    if accum > 0 and not stop_flag["requested"]:
        _flush_step()

    # Verify frozen BF16 MoE experts ONCE at end of training.
    assert_expert_checksums(base, expert_snapshot)
    final_dir = _save_atomic_checkpoint(model, optimizer, global_step, args.out_dir)
    print(f"[qad] saved final sanitized Q6_32 polish checkpoint to {final_dir}", flush=True)
    return 1 if args.fail_on_stop and stop_flag["requested"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", ""))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v05_qad_q6_polish"))
    parser.add_argument("--init-adapter", type=Path, help="Winning trained adapter to polish for Q6_32")
    parser.add_argument("--coef", type=float, default=1.0, help="KL weight (1.0 = pure-KL NVIDIA QAD)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--global-batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_LORA_SEED)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5.0e-6)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ddp-smoke-test", action="store_true")
    parser.add_argument("--fail-on-stop", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.coef <= 1.0 or args.temperature <= 0 or args.kl_chunk_tokens <= 0 or args.global_batch <= 0:
        parser.error("coef must be in [0,1]; temperature, KL chunk, and global batch must be positive")
    if args.ddp_smoke_test:
        print(json.dumps(run_ddp_smoke_test(), indent=2))
        return 0
    rows = _read_examples(args.data, args.max_examples)
    plan = build_training_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return _run_training(args, rows)


if __name__ == "__main__":
    raise SystemExit(main())
