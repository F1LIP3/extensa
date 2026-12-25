#!/usr/bin/env python3
"""LoRA QAT distillation with adapter-off teacher and immutable BF16 MoE experts."""

from __future__ import annotations

import argparse
import contextlib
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
    BASE_MODEL_ID, TARGET_MODULES_REGEX, LORA_ALPHA, LORA_R,
    assert_attention_only_40_pairs, build_peft_config_dict, expected_target_module_names,
)
from distillation import (  # noqa: E402
    assert_expert_checksums,
    chunked_qat_distill_torch,
    ddp_gradient_equivalence_smoke_test,
    fake_nvfp4_quantize_torch,
    frozen_expert_checksums,
)


def qat_distill_loss(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    coef: float = 0.5,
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


def _read_examples(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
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
            rows.extend(t for t in trajectories if isinstance(t, dict) and t.get("messages") and not t.get("canary"))
        elif row.get("messages"):
            rows.append(row)
        if limit and len(rows) >= limit:
            rows = rows[:limit]
            break
    if not rows:
        raise ValueError("no eligible QAT distillation trajectories found")
    return rows


def build_training_plan(args: argparse.Namespace) -> dict[str, Any]:
    examples = _read_examples(args.data, getattr(args, "max_examples", 0))
    return {
        "trainer": "deployment_aligned_qat_distill",
        "objective": "(1-coef)*CE + coef*forward_KL(p_T || p_S)",
        "coef": args.coef,
        "temperature": args.temperature,
        "temperature_squared_multiplier": False,
        "teacher": "same model, LoRA adapters disabled, fake quantization disabled, no_grad",
        "student_fake_nvfp4": True,
        "frozen_moe_bf16_bitwise_guard": True,
        "ddp_smoke_test": run_ddp_smoke_test(),
        "kl_chunk_tokens": args.kl_chunk_tokens,
        "target_pair_count": len(assert_attention_only_40_pairs(expected_target_module_names())),
        "examples": len(examples),
        "peft_config": build_peft_config_dict(),
    }


def _install_fake_quantizers(model: Any) -> list[Any]:
    import torch
    from torch.nn.utils import parametrize

    targets = expected_target_module_names()

    class WeightFakeQuant(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enabled = True

        def forward(self, weight: Any) -> Any:
            return fake_nvfp4_quantize_torch(weight, self.enabled)

    quantizers = []
    handles = []
    for name, module in list(model.named_modules()):
        normalized = name.removeprefix("base_model.model.")
        if not any(normalized.endswith(target) for target in targets):
            continue
        base_layer = getattr(module, "base_layer", None)
        if not isinstance(base_layer, torch.nn.Linear):
            continue
        quantizer = WeightFakeQuant()
        parametrize.register_parametrization(base_layer, "weight", quantizer)
        quantizers.append(quantizer)

        def quantize_input(_module: Any, inputs: tuple[Any, ...], _quantizer: Any = quantizer):
            if not _quantizer.enabled or not inputs:
                return inputs
            return (fake_nvfp4_quantize_torch(inputs[0]), *inputs[1:])

        handles.append(base_layer.register_forward_pre_hook(quantize_input))
    if len(quantizers) != 40:
        raise RuntimeError(f"expected 40 target fake-quantized linear paths, found {len(quantizers)}")
    model._v05_qat_hook_handles = handles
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


def _run_training(args: argparse.Namespace, rows: list[dict[str, Any]]) -> int:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        print(f"ERROR: QAT distillation requires torch, transformers, and peft ({exc})", file=sys.stderr)
        return 2

    run_ddp_smoke_test()
    model_path = args.model_dir or os.environ.get("MODEL_DIR", BASE_MODEL_ID)
    tokenizer = load_tokenizer(model_path)
    base = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="balanced",
        max_memory={0: "72GiB", 1: "72GiB", "cpu": "140GiB"}, low_cpu_mem_usage=True,
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    expert_snapshot = frozen_expert_checksums(base)
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", use_rslora=False, target_modules=TARGET_MODULES_REGEX,
    )
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(base, lora_cfg)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert_attention_only_40_pairs([n for n, p in model.named_parameters() if p.requires_grad])
    quantizers = _install_fake_quantizers(model)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    core = model.get_base_model()
    input_device = core.get_input_embeddings().weight.device
    head = core.get_output_embeddings()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.out_dir / "metrics.jsonl"

    for step, row in enumerate(rows, 1):
        ids, labels = encode_trajectory(
            tokenizer, row["messages"], row.get("tools"), row.get("effort", "high"),
            max_len=args.max_seq_len,
        )
        token_positions = [i for i, label in enumerate(labels[1:]) if label != -100]
        target_ids = [label for label in labels[1:] if label != -100]
        if not token_positions:
            raise ValueError(f"row {step} has no supervised assistant tokens")
        ids_t = torch.tensor([ids], dtype=torch.long, device=input_device)
        pos_t = torch.tensor(token_positions, dtype=torch.long, device=input_device)
        labels_t = torch.tensor(target_ids, dtype=torch.long, device=head.weight.device)

        optimizer.zero_grad(set_to_none=True)
        with _quantization_mode(quantizers, False), torch.no_grad(), model.disable_adapter():
            teacher_hidden = core.model(input_ids=ids_t, use_cache=False).last_hidden_state[0, :-1]
            teacher_hidden = teacher_hidden.index_select(0, pos_t).to(head.weight.device)
        assert_expert_checksums(base, expert_snapshot)
        with _quantization_mode(quantizers, True):
            student_hidden = core.model(input_ids=ids_t, use_cache=False).last_hidden_state[0, :-1]
            student_hidden = student_hidden.index_select(0, pos_t).to(head.weight.device)
            stats = chunked_qat_distill_torch(
                student_hidden, teacher_hidden, head, labels_t, coef=args.coef,
                temperature=args.temperature, chunk_tokens=args.kl_chunk_tokens, backward=True,
            )
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        rec = {"step": step, **stats, "coef": args.coef, "temperature": args.temperature}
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
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v05_qat_distill"))
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--coef", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--kl-chunk-tokens", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=28672)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ddp-smoke-test", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.coef <= 1.0 or args.temperature <= 0 or args.kl_chunk_tokens <= 0:
        parser.error("coef must be in [0,1], temperature and KL chunk must be positive")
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
