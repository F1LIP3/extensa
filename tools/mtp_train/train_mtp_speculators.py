#!/usr/bin/env python3
"""FastMTP training entrypoint wiring Mistral5MtpLayer into vllm-project/speculators.

Uses `vllm-project/speculators`'s existing `MTPDraftModel`, `compute_step_weights`
(FastMTP beta=0.6), and `speculators.train.trainer.Trainer` (no custom training
loop reinvention!).

Key features:
  - Streams Extensa `EXTMTP01` hidden-state shards (`--dump-last-hidden`) into
    packed sequences with exact `document_ids`, `position_ids`, and optional
    top-32 teacher logits for dual-temp CE + KL (`--kl-weight 0.5 --kl-temp 0.7`).
  - Trains ONLY the 79.07M BF16 dense MTP params + norms/router while keeping
    `tok_embeddings`, `output.weight`, and all 512 MXFP4 experts frozen.
  - Router warmup schedule: freezes `gate.weight` + `router_biases` for the first
    `--router-freeze-epochs` (default 0.5 ep), then unfreezes at `--router-lr-scale`
    (default 0.2x) LR so routing stays stable against frozen MXFP4 experts.
  - Works seamlessly on 4x L4 24GB (DDP via `torchrun`), 1x MIG-40G, or CPU smoke tests.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.mtp_train.export_mtp_overlay import build_mtp_overlay_tensors
from tools.mtp_train.mistral5_mtp_layer import (
    Mistral5MtpConfig,
    Mistral5MTPDraftModel,
    register_mistral5_mtp_in_speculators,
)
from tools.mtp_train.parity_check import open_extmtp_memmap, read_extmtp_shard


def split_extmtp_into_documents(shard: dict[str, Any], min_len: int = 8) -> list[dict[str, torch.Tensor]]:
    """Split a flat EXTMTP01 shard into per-document slices using `seq_pos == 0` boundaries."""
    seq_pos = shard["seq_pos"]
    n = int(shard["num_tokens"])
    if n == 0:
        return []
    starts = torch.where(seq_pos == 0)[0].tolist()
    if not starts or starts[0] != 0:
        starts = [0] + starts
    starts.append(n)

    docs: list[dict[str, torch.Tensor]] = []
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        if b - a < min_len:
            continue
        docs.append(
            {
                "input_ids": shard["token_ids"][a:b].long(),
                "hidden_states": shard["h_last"][a:b],
                "topk_ids": shard["topk_ids"][a:b],
                "topk_logits": shard["topk_logits"][a:b],
            }
        )
    return docs


class ExtMtpPackedDataset(Dataset):
    """Packs EXTMTP01 documents into fixed-length `[1, seq_len]` batches via lazy memmap slicing.

    Holds only lightweight `(shard_idx, start_row, end_row)` index spans in RAM (<50 MB even for
    a 64 GB / 10M-token EXTMTP01 shard) and opens per-worker read-only `np.memmap` views on demand.
    """

    def __init__(
        self,
        shard_paths: list[Path],
        max_seq_len: int = 2048,
        include_topk: bool = True,
        min_doc_len: int = 8,
        split: str = "train",
        val_fraction: float = 0.02,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.include_topk = include_topk
        self.shard_paths = [Path(sp) for sp in sorted(shard_paths)]
        self._memmaps: dict[int, np.memmap] = {}
        self.hidden_dim = 0
        self.top_k = 0

        # Scan only the 4-byte seq_pos field per token to build document-aligned index chunks.
        chunks: list[tuple[int, int, int]] = []
        for shard_idx, sp in enumerate(self.shard_paths):
            meta, mm = open_extmtp_memmap(sp)
            self.hidden_dim = int(meta["hidden_dim"])
            self.top_k = int(meta["top_k"])
            n = int(meta["num_tokens"])
            if n == 0:
                continue
            starts = np.flatnonzero(mm["seq_pos"] == 0).tolist()
            if not starts or starts[0] != 0:
                starts = [0] + starts
            starts.append(n)
            for a, b in zip(starts[:-1], starts[1:], strict=True):
                if b - a < min_doc_len:
                    continue
                for s in range(a, b, max_seq_len):
                    e = min(s + max_seq_len, b)
                    if e - s < min_doc_len:
                        continue
                    chunks.append((shard_idx, s, e))
            del mm  # Do not keep open mmap handles across DataLoader worker forks.

        if not chunks:
            raise ValueError(f"No valid documents (min_len={min_doc_len}) found in {shard_paths}")

        n_val = max(1, int(len(chunks) * val_fraction)) if len(chunks) > 1 and val_fraction > 0 else 0
        selected = (
            chunks[:-n_val]
            if (split == "train" and n_val > 0)
            else (chunks[-n_val:] if split == "val" and n_val > 0 else chunks)
        )
        self.packs = self._pack_chunks(selected)

    def _pack_chunks(self, chunks: list[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
        packs: list[list[tuple[int, int, int]]] = []
        cur: list[tuple[int, int, int]] = []
        cur_len = 0
        for ch in chunks:
            cl = ch[2] - ch[1]
            if cur and cur_len + cl > self.max_seq_len:
                packs.append(cur)
                cur = []
                cur_len = 0
            cur.append(ch)
            cur_len += cl
        if cur:
            packs.append(cur)
        return packs

    def _get_memmap(self, shard_idx: int) -> np.memmap:
        mm = self._memmaps.get(shard_idx)
        if mm is None:
            _, mm = open_extmtp_memmap(self.shard_paths[shard_idx])
            self._memmaps[shard_idx] = mm
        return mm

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        L = self.max_seq_len
        input_ids = torch.zeros(1, L, dtype=torch.long)
        hidden_states = torch.zeros(1, L, self.hidden_dim, dtype=torch.bfloat16)
        document_ids = torch.full((1, L), -1, dtype=torch.long)
        position_ids = torch.zeros(1, L, dtype=torch.long)
        loss_mask = torch.zeros(1, L, dtype=torch.bool)
        topk_ids = torch.full((1, L, self.top_k), -1, dtype=torch.int32) if self.include_topk and self.top_k > 0 else None
        topk_logits = torch.zeros(1, L, self.top_k, dtype=torch.float32) if self.include_topk and self.top_k > 0 else None

        off = 0
        for doc_idx, (shard_idx, s, e) in enumerate(self.packs[idx]):
            n = min(e - s, L - off)
            sl = self._get_memmap(shard_idx)[s : s + n]
            input_ids[0, off : off + n] = torch.from_numpy(np.array(sl["token_id"], dtype=np.int64, copy=True))
            hidden_states[0, off : off + n] = torch.from_numpy(np.array(sl["h_bf16"], copy=True)).view(torch.bfloat16)
            document_ids[0, off : off + n] = doc_idx
            position_ids[0, off : off + n] = torch.arange(n, dtype=torch.long)
            loss_mask[0, off : off + n] = True
            if topk_ids is not None and topk_logits is not None:
                topk_ids[0, off : off + n] = torch.from_numpy(np.array(sl["topk_ids"], copy=True))
                topk_logits[0, off : off + n] = torch.from_numpy(np.array(sl["topk_logits"], copy=True))
            off += n
            if off >= L:
                break

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "hidden_states": hidden_states,
            "document_ids": document_ids,
            "position_ids": position_ids,
            "loss_mask": loss_mask,
            "error_records": 0,
        }
        if topk_ids is not None and topk_logits is not None:
            batch["topk_ids"] = topk_ids
            batch["topk_logits"] = topk_logits
        return batch


def _identity_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    """`ExtMtpPackedDataset` already emits `[1, seq_len]` packed batches."""
    if len(items) != 1:
        raise ValueError(f"Expected batch_size=1 packed batches, got {len(items)}")
    return items[0]


def configure_router_param_groups(
    model: Mistral5MTPDraftModel,
    lr: float,
    weight_decay: float,
    router_lr_scale: float = 0.2,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups giving router params `router_lr_scale * lr`."""
    layer = model.mtp_layer
    router_ids = {id(p) for p in layer.router_parameters()}
    main_decay, main_no_decay, router_decay, router_no_decay = [], [], [], []
    for name, p in layer.named_parameters():
        is_router = id(p) in router_ids
        is_no_decay = p.ndim < 2 or "norm" in name or "bias" in name
        if is_router:
            (router_no_decay if is_no_decay else router_decay).append(p)
        else:
            (main_no_decay if is_no_decay else main_decay).append(p)
    groups: list[dict[str, Any]] = []
    if main_decay:
        groups.append({"params": main_decay, "lr": lr, "weight_decay": weight_decay, "name": "mtp_main_decay"})
    if main_no_decay:
        groups.append({"params": main_no_decay, "lr": lr, "weight_decay": 0.0, "name": "mtp_main_no_decay"})
    if router_decay:
        groups.append({"params": router_decay, "lr": lr * router_lr_scale, "weight_decay": weight_decay, "name": "mtp_router_decay"})
    if router_no_decay:
        groups.append({"params": router_no_decay, "lr": lr * router_lr_scale, "weight_decay": 0.0, "name": "mtp_router_no_decay"})
    return groups


def discover_shards(data_path: Path) -> list[Path]:
    if data_path.is_file():
        return [data_path]
    shards = sorted(data_path.glob("*.extmtp"))
    if not shards:
        raise FileNotFoundError(f"No .extmtp shards found in {data_path}")
    return shards


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    from safetensors.torch import save_file
    from speculators.models.mtp.core import compute_step_weights
    from speculators.train.trainer import Trainer, TrainerConfig

    register_mistral5_mtp_in_speculators()

    # Flush speculators metric_logger records directly to stdout so Slurm .out shows K=1..3 loss/acc live.
    metric_logger = logging.getLogger("speculators.metrics")
    metric_logger.setLevel(logging.INFO)
    if not any(getattr(h, "_mtp_stdout", False) for h in metric_logger.handlers):
        class _FlushStdoutHandler(logging.StreamHandler):
            _mtp_stdout = True
            def emit(self, record: logging.LogRecord) -> None:
                msg = record.msg
                if isinstance(msg, dict):
                    print(f"[mtp-metrics] {json.dumps(msg, default=str)}", flush=True)
                else:
                    print(f"[mtp-metrics] {self.format(record)}", flush=True)
        metric_logger.addHandler(_FlushStdoutHandler(sys.stdout))
        metric_logger.propagate = False

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    rank = dist.get_rank() if dist.is_initialized() else 0

    params = json.loads((args.model_dir / "params.json").read_text(encoding="utf-8"))
    mtp_cfg = Mistral5MtpConfig.from_params_json(
        params,
        predequant_experts=args.predequant_experts,
        _attn_implementation="sdpa" if torch.cuda.is_available() else "eager",
    )
    model = Mistral5MTPDraftModel.from_mistral5_checkpoint(
        mtp_cfg,
        args.model_dir,
        num_speculative_steps=args.num_steps,
        kl_weight=args.kl_weight,
        kl_temp=args.kl_temp,
        dtype=torch.bfloat16,
        defer_predequant=True,
    )

    # Keep trainable MTP dense weights in FP32 master copy while frozen tables stay BF16/uint8.
    for p in model.mtp_layer.parameters():
        p.data = p.data.float()

    shards = discover_shards(args.data_dir)
    train_ds = ExtMtpPackedDataset(
        shards,
        max_seq_len=args.seq_len,
        include_topk=args.kl_weight > 0.0,
        split="train",
        val_fraction=args.val_fraction,
    )
    val_ds = ExtMtpPackedDataset(
        shards,
        max_seq_len=args.seq_len,
        include_topk=args.kl_weight > 0.0,
        split="val",
        val_fraction=args.val_fraction,
    ) if args.val_fraction > 0 and len(train_ds) > 1 else None

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if (world_size > 1 and val_ds is not None) else None
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=_identity_collate,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            sampler=val_sampler,
            collate_fn=_identity_collate,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        if val_ds is not None
        else None
    )

    step_weights = compute_step_weights(beta=args.step_weight_beta, num_steps=args.num_steps)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    trainer_cfg = TrainerConfig(
        lr=args.lr,
        num_epochs=args.epochs,
        save_path=str(args.save_dir),
        train_call_kwargs={"step_weights": step_weights},
        val_call_kwargs={"step_weights": step_weights},
        optimizer="adamw",
        optimizer_implementation="fused" if torch.cuda.is_available() else "eager",
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        scheduler_type="cosine",
        scheduler_warmup_ratio=args.warmup_ratio,
        checkpoint_freq=0.5,
        hidden_states_dtype=torch.bfloat16,
        log_freq=args.log_freq,
        gradient_checkpointing=False,
        max_steps=args.max_steps,
        gradient_accumulation_steps=args.grad_accum,
        total_seq_len=args.seq_len,
    )

    # Subclass Trainer minimally to install router 0.2x LR param group + freeze warmup
    # while reusing 100% of speculators' Trainer loop, DDP, AMP, grad accum, and metrics!
    opt_steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    router_unfreeze_step = int(round(args.router_freeze_epochs * opt_steps_per_epoch))

    class Mistral5SpeculatorsTrainer(Trainer):
        def setup_model(self):
            device = torch.device(f"cuda:{self.local_rank}") if torch.cuda.is_available() else torch.device("cpu")
            self.device_type = device.type
            if not torch.cuda.is_available():
                self.local_rank = device  # type: ignore[assignment]
            self.model.to(device)
            if args.predequant_experts:
                # Unpack frozen MXFP4 experts in-place on the target device (~0.3s on GPU, zero 6 GiB PCIe copy).
                self.model.mtp_layer.predequantize_experts(dtype=torch.bfloat16)
            if self.is_distributed and dist.get_world_size() > 1:
                self.model = torch.nn.parallel.DistributedDataParallel(
                    self.model,
                    device_ids=[self.local_rank] if torch.cuda.is_available() else None,
                    find_unused_parameters=True,
                )

        def setup_optimizer(self):
            raw_model = self.model.module if hasattr(self.model, "module") else self.model
            groups = configure_router_param_groups(raw_model, self.config.lr, self.config.weight_decay, args.router_lr_scale)
            use_fused = self.config.optimizer_implementation == "fused" and torch.cuda.is_available()
            self.optimizers = [torch.optim.AdamW(groups, fused=use_fused)]
            from transformers import get_cosine_schedule_with_warmup

            total_steps = self.config.max_steps or (self.config.num_epochs * opt_steps_per_epoch)
            warmup = int(total_steps * (self.config.scheduler_warmup_ratio or 0.03))
            self.schedulers = [get_cosine_schedule_with_warmup(self.optimizers[0], warmup, max(1, total_steps))]

    trainer = Mistral5SpeculatorsTrainer(model, trainer_cfg, train_loader, val_loader)
    raw_model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    router_frozen = router_unfreeze_step > 0
    if router_frozen:
        raw_model.mtp_layer.set_router_trainable(False)

    def _router_callback() -> None:
        nonlocal router_frozen
        if router_frozen and trainer.global_step >= router_unfreeze_step:
            raw_model.mtp_layer.set_router_trainable(True)
            router_frozen = False
            if rank == 0:
                print(f"[mtp-train] Unfroze router (gate + router_biases) at step {trainer.global_step} (0.2x LR)")

    val_history: list[dict[str, float]] = []
    # speculators' _StepTimer calls torch.accelerator.synchronize(); guard only on CPU-only hosts.
    orig_accel_sync = torch.accelerator.synchronize if hasattr(torch, "accelerator") else None
    if orig_accel_sync is not None and not torch.accelerator.is_available():
        torch.accelerator.synchronize = lambda device=None: None  # type: ignore[assignment]
    try:
        for epoch in range(args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            trainer.train_epoch(epoch, step_callback=_router_callback)
            if rank == 0:
                ep_sd = raw_model.mtp_layer.export_checkpoint_state_dict()
                ep_dir = args.save_dir / f"epoch_{epoch}"
                ep_dir.mkdir(parents=True, exist_ok=True)
                save_file(ep_sd, str(ep_dir / "mtp_trained.safetensors"))
                save_file(
                    build_mtp_overlay_tensors(ep_sd, has_checkpoint_qscales=("quantization" in params)),
                    str(ep_dir / "mtp_overlay.safetensors"),
                )
                print(f"[mtp-train] Saved epoch {epoch} checkpoint & overlay to {ep_dir}", flush=True)
            if val_loader is not None:
                vm = trainer.val_epoch(epoch)
                if vm is not None:
                    val_history.append(vm)
                    if rank == 0:
                        print(f"[mtp-val] epoch={epoch} {json.dumps(vm)}", flush=True)
            if args.max_steps is not None and trainer.global_step >= args.max_steps:
                break
    finally:
        if orig_accel_sync is not None and not torch.accelerator.is_available():
            torch.accelerator.synchronize = orig_accel_sync

    summary: dict[str, Any] = {
        "global_steps": trainer.global_step,
        "trainable_params": raw_model.mtp_layer.trainable_param_count(),
        "frozen_expert_params": raw_model.mtp_layer.frozen_expert_param_count(),
        "step_weights": step_weights,
        "router_unfreeze_step": router_unfreeze_step,
        "val_history": val_history,
    }
    if rank == 0:
        ckpt_sd = raw_model.mtp_layer.export_checkpoint_state_dict()
        final_path = args.save_dir / "mtp_trained.safetensors"
        save_file(ckpt_sd, str(final_path))
        overlay = build_mtp_overlay_tensors(ckpt_sd, has_checkpoint_qscales=("quantization" in params))
        overlay_path = args.save_dir / "mtp_overlay.safetensors"
        save_file(overlay, str(overlay_path))
        summary["final_ckpt"] = str(final_path)
        summary["overlay_ckpt"] = str(overlay_path)
        (args.save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))

    if dist.is_initialized():
        dist.barrier()
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True, help="Mistral 5 base checkpoint directory")
    p.add_argument("--data-dir", type=Path, required=True, help="EXTMTP01 shard file or directory")
    p.add_argument("--save-dir", type=Path, required=True, help="Output directory for checkpoints & overlay")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--num-steps", type=int, default=3, help="FastMTP speculative rollout depth K")
    p.add_argument("--step-weight-beta", type=float, default=0.6, help="FastMTP Eq.2 exponential decay beta")
    p.add_argument("--kl-weight", type=float, default=0.5, help="Top-32 KL mix weight (0.0 = pure CE)")
    p.add_argument("--kl-temp", type=float, default=0.7, help="Teacher/student temperature for top-32 KL")
    p.add_argument("--router-freeze-epochs", type=float, default=0.5, help="Freeze gate+router_biases for first N epochs")
    p.add_argument("--router-lr-scale", type=float, default=0.2, help="LR multiplier for router after unfreeze")
    p.add_argument("--predequant-experts", action="store_true", help="Pre-dequantize 512 MXFP4 experts to 6 GiB BF16")
    p.add_argument("--val-fraction", type=float, default=0.02)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-freq", type=int, default=10)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
