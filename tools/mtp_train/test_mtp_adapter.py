#!/usr/bin/env python3
"""Unit & integration tests for tools/mtp_train/ (CPU-only, synthetic Mistral 5 fixture)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.mtp_train.export_mtp_overlay import (
    MTP_QSCALE_WEIGHT_KEYS,
    build_mtp_overlay_tensors,
    compute_ue8m0_qscale_weight,
    export_mtp_lora_svd,
    export_patched_checkpoint_dir,
    extract_mtp_state_from_checkpoint,
)
from tools.mtp_train.mistral5_mtp_layer import (
    Mistral5MtpConfig,
    Mistral5MtpLayer,
    Mistral5MTPDraftModel,
    _IdentityVerifierNorm,
)
from tools.mtp_train.parity_check import (
    EXTMTP_HEADER_FMT,
    EXTMTP_MAGIC,
    read_extmtp_shard,
    run_parity_gate,
)
from tools.mtp_train.train_mtp_speculators import (
    ExtMtpPackedDataset,
    configure_router_param_groups,
    split_extmtp_into_documents,
)


def make_tiny_config(**overrides) -> Mistral5MtpConfig:
    cfg = dict(
        hidden_size=32,
        vocab_size=64,
        rms_norm_eps=1e-5,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        squared_relu_tanh_clamp_scale=16.0,
        dsa_topk=16,
        dsa_indexer_heads=2,
        dsa_indexer_dim=8,
        dsa_indexer_eps=1e-6,
        num_experts=6,
        num_experts_per_tok=2,
        expert_latent_dim=32,
        expert_hidden_dim=32,
        routed_scale=3.16,
        router_bias_space="score",
        shortcut_moe=True,
        num_hidden_layers=7,
        _attn_implementation="eager",
    )
    cfg.update(overrides)
    return Mistral5MtpConfig(**cfg)


def write_synthetic_checkpoint(model_dir: Path, cfg: Mistral5MtpConfig) -> Mistral5MtpLayer:
    torch.manual_seed(7)
    layer = Mistral5MtpLayer(cfg)
    with torch.no_grad():
        for name, p in layer.named_parameters():
            if p.ndim == 2:
                p.normal_(0.0, 0.12)
            elif "bias" in name:
                p.normal_(0.0, 0.05)
            else:
                p.fill_(1.0)
        layer.experts_w1_weight.random_(0, 256)
        layer.experts_w1_scale.fill_(124)
        layer.experts_w2_weight.random_(0, 256)
        layer.experts_w2_scale.fill_(124)

    tensors = build_mtp_overlay_tensors(layer.export_checkpoint_state_dict(), has_checkpoint_qscales=True)
    for e in range(cfg.num_experts):
        stem = f"mtp_layers.0.experts.{e}."
        tensors[stem + "w1.weight"] = layer.experts_w1_weight[e].clone()
        tensors[stem + "w1.weight_scale"] = layer.experts_w1_scale[e].clone()
        tensors[stem + "w2.weight"] = layer.experts_w2_weight[e].clone()
        tensors[stem + "w2.weight_scale"] = layer.experts_w2_scale[e].clone()
    tensors["tok_embeddings.weight"] = (torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.2).to(torch.bfloat16)
    tensors["output.weight"] = (torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.2).to(torch.bfloat16)
    # Also include an untouched trunk shard to verify hardlink preservation in patched export
    save_file({"layers.0.attention_norm.weight": torch.ones(cfg.hidden_size, dtype=torch.bfloat16)},
              str(model_dir / "consolidated-00001-of-00002.safetensors"))
    save_file(tensors, str(model_dir / "consolidated-00002-of-00002.safetensors"))
    params = {
        "dim": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "norm_eps": cfg.rms_norm_eps,
        "n_heads": cfg.num_attention_heads,
        "n_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "n_layers": cfg.num_hidden_layers,
        "squared_relu_tanh_clamp_scale": cfg.squared_relu_tanh_clamp_scale,
        "dsa": {"topk": cfg.dsa_topk, "n_heads": cfg.dsa_indexer_heads, "head_dim": cfg.dsa_indexer_dim, "norm_eps": cfg.dsa_indexer_eps},
        "moe": {
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "expert_latent_dim": cfg.expert_latent_dim,
            "expert_hidden_dim": cfg.expert_hidden_dim,
            "routed_scale": cfg.routed_scale,
            "router_bias_space": cfg.router_bias_space,
            "shortcut_moe_pos1": cfg.shortcut_moe,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "is_moe": True,
            "shortcut_moe": cfg.shortcut_moe,
            "dsa": {"topk": cfg.dsa_topk, "n_heads": cfg.dsa_indexer_heads, "head_dim": cfg.dsa_indexer_dim},
        },
        "quantization": {"qformat_weight": "fp8_e4m3", "block_size_in": 32, "block_size_out": 1, "use_ue8m0_for_qscales": True},
    }
    (model_dir / "params.json").write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    return layer


def write_synthetic_extmtp(path: Path, docs: list[torch.Tensor], dim: int, top_k: int, vocab: int) -> None:
    torch.manual_seed(11)
    total = sum(len(d) for d in docs)
    hdr = struct.pack(EXTMTP_HEADER_FMT, EXTMTP_MAGIC, 1, dim, top_k, vocab, 3, 0, total, 0, 0, 0)
    with path.open("wb") as f:
        f.write(hdr)
        for tok_ids in docs:
            n = len(tok_ids)
            h_bf16 = (torch.randn(n, dim) * 0.5).to(torch.bfloat16).view(torch.uint16).numpy()
            tk_ids = torch.randint(0, vocab, (n, top_k), dtype=torch.int32).numpy()
            tk_logits = torch.sort(torch.randn(n, top_k), dim=-1, descending=True).values.numpy()
            for pos in range(n):
                f.write(struct.pack("<iI", int(tok_ids[pos].item()), pos))
                f.write(h_bf16[pos].astype("<u2").tobytes())
                f.write(tk_ids[pos].astype("<i4").tobytes())
                f.write(tk_logits[pos].astype("<f4").tobytes())


class TestMistral5MtpAdapter(unittest.TestCase):
    def test_nemochonk_exact_param_counts(self) -> None:
        """Verify NemoChonk 95B native MTP param counts match Report 3 audit."""
        # Use meta device so we allocate 0 bytes of RAM for the full 3.22B expert buffers
        with torch.device("meta"):
            cfg = Mistral5MtpConfig(
                hidden_size=3072,
                vocab_size=262144,
                num_attention_heads=16,
                num_key_value_heads=1,
                head_dim=256,
                dsa_topk=2048,
                dsa_indexer_heads=4,
                dsa_indexer_dim=128,
                num_experts=512,
                num_experts_per_tok=10,
                expert_latent_dim=768,
                expert_hidden_dim=4096,
                shortcut_moe=True,
            )
            layer = Mistral5MtpLayer(cfg)
        self.assertEqual(layer.dense_matrix_param_count(), 79_048_704)
        self.assertEqual(layer.trainable_param_count(), 79_048_704 + 26_112)
        self.assertEqual(layer.frozen_expert_param_count(), 512 * 2 * 4096 * 768)
        for name, buf in layer.named_buffers():
            if "experts_" in name:
                self.assertFalse(buf.requires_grad)

    def test_256_step_parity_packed_and_predequant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            cfg = make_tiny_config(shortcut_moe=True)
            write_synthetic_checkpoint(mdir, cfg)
            layer = Mistral5MtpLayer(cfg)
            layer.load_from_mistral5_checkpoint(mdir, dtype=torch.float32)

            with torch.no_grad():
                sd = load_file(str(mdir / "consolidated-00002-of-00002.safetensors"))
                embed_w = sd["tok_embeddings.weight"].float()
                lm_w = sd["output.weight"].float()
            torch.manual_seed(99)
            toks = torch.randint(0, cfg.vocab_size, (262,))
            h_last = torch.randn(262, cfg.hidden_size) * 0.4

            res_packed = run_parity_gate(layer, embed_w, lm_w, toks, h_last, steps=256, max_depth=3)
            self.assertTrue(res_packed["passed"], res_packed)
            self.assertGreaterEqual(res_packed["min_cos"], 0.99999)
            self.assertEqual(res_packed["top1_pct"], 100.0)

            layer.predequantize_experts(dtype=torch.float32)
            # Verify _predequant_w1/_predequant_w2 are registered non-persistent buffers that follow .to()
            self.assertIn("_predequant_w1", dict(layer.named_buffers()))
            self.assertIn("_predequant_w2", dict(layer.named_buffers()))
            self.assertNotIn("_predequant_w1", layer.state_dict())
            self.assertNotIn("_predequant_w2", layer.state_dict())
            moved = layer.to(device="meta")
            self.assertEqual(moved._predequant_w1.device.type, "meta")
            self.assertEqual(moved._predequant_w2.device.type, "meta")
            # Re-instantiate on CPU for numerical parity check
            layer = Mistral5MtpLayer(cfg)
            layer.load_from_mistral5_checkpoint(mdir, dtype=torch.float32)
            layer.predequantize_experts(dtype=torch.float32)
            res_pre = run_parity_gate(layer, embed_w, lm_w, toks, h_last, steps=256, max_depth=3)
            self.assertTrue(res_pre["passed"], res_pre)
            self.assertGreaterEqual(res_pre["min_cos"], 0.99999)
            self.assertEqual(res_pre["top1_pct"], 100.0)

    def test_gradients_flow_through_frozen_experts_and_router_schedule(self) -> None:
        cfg = make_tiny_config()
        model = Mistral5MTPDraftModel(cfg, num_speculative_steps=3, kl_weight=0.5, kl_temp=0.7)
        with torch.no_grad():
            # DraftVocabMixin initializes embed_tokens & lm_head to NaN sentinels until loaded.
            model.embed_tokens.weight.normal_(0.0, 0.2)
            model.lm_head.weight.normal_(0.0, 0.2)
            model.mtp_layer.experts_w1_weight.random_(0, 256)
            model.mtp_layer.experts_w1_scale.fill_(124)
            model.mtp_layer.experts_w2_weight.random_(0, 256)
            model.mtp_layer.experts_w2_scale.fill_(124)
            orig_w1 = model.mtp_layer.experts_w1_weight.clone()

        # Verify router param group gets 0.2x LR
        groups = configure_router_param_groups(model, lr=2e-4, weight_decay=0.01, router_lr_scale=0.2)
        router_groups = [g for g in groups if "router" in g["name"]]
        self.assertTrue(router_groups)
        for g in router_groups:
            self.assertAlmostEqual(g["lr"], 4e-5)

        # Freeze router -> forward + backward -> check dense grads non-zero, router grads None
        model.mtp_layer.set_router_trainable(False)
        seq_len = 24
        input_ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
        hidden = torch.randn(1, seq_len, cfg.hidden_size)
        doc_ids = torch.zeros(1, seq_len, dtype=torch.long)
        loss_mask = torch.ones(1, seq_len, dtype=torch.bool)
        tk_ids = torch.randint(0, cfg.vocab_size, (1, seq_len, 4), dtype=torch.int32)
        tk_logits = torch.randn(1, seq_len, 4)

        drafts, loss, metrics = model(
            input_ids=input_ids,
            hidden_states=hidden,
            document_ids=doc_ids,
            loss_mask=loss_mask,
            topk_ids=tk_ids,
            topk_logits=tk_logits,
        )
        self.assertEqual(len(drafts), 3)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        self.assertIsNotNone(model.mtp_layer.mtp_linear.weight.grad)
        self.assertIsNotNone(model.mtp_layer.routed_expert_down_proj.weight.grad)
        self.assertGreater(model.mtp_layer.routed_expert_down_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertIsNotNone(model.mtp_layer.routed_expert_up_proj.weight.grad)
        self.assertIsNone(model.mtp_layer.gate.weight.grad)
        self.assertIsNone(model.embed_tokens.weight.grad)
        self.assertIsNone(model.lm_head.weight.grad)
        self.assertTrue(torch.equal(model.mtp_layer.experts_w1_weight, orig_w1))

        # Unfreeze router -> gate receives gradient
        model.zero_grad()
        model.mtp_layer.set_router_trainable(True)
        _, loss2, _ = model(input_ids=input_ids, hidden_states=hidden, document_ids=doc_ids, loss_mask=loss_mask)
        loss2.backward()
        self.assertIsNotNone(model.mtp_layer.gate.weight.grad)
        self.assertGreater(model.mtp_layer.gate.weight.grad.abs().sum().item(), 0.0)

    def test_extmtp_shard_roundtrip_and_packed_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard_path = Path(tmp) / "sample.extmtp"
            doc0 = torch.arange(1, 13, dtype=torch.int32)
            doc1 = torch.arange(20, 30, dtype=torch.int32)
            write_synthetic_extmtp(shard_path, [doc0, doc1], dim=32, top_k=8, vocab=64)

            shard = read_extmtp_shard(shard_path)
            self.assertEqual(shard["num_tokens"], 22)
            self.assertEqual(shard["hidden_dim"], 32)
            self.assertEqual(shard["top_k"], 8)
            self.assertEqual(shard["h_last"].dtype, torch.bfloat16)

            docs = split_extmtp_into_documents(shard, min_len=4)
            self.assertEqual(len(docs), 2)
            self.assertEqual(len(docs[0]["input_ids"]), 12)
            self.assertEqual(len(docs[1]["input_ids"]), 10)

            ds = ExtMtpPackedDataset([shard_path], max_seq_len=32, include_topk=True, min_doc_len=4, val_fraction=0.0)
            self.assertEqual(len(ds), 1)
            self.assertEqual(ds._memmaps, {})  # memmaps stay closed after __init__ (fork-safe)
            batch = ds[0]
            self.assertEqual(tuple(batch["input_ids"].shape), (1, 32))
            self.assertTrue(torch.equal(batch["input_ids"][0, :12], doc0.long()))
            self.assertTrue(torch.equal(batch["input_ids"][0, 12:22], doc1.long()))
            self.assertTrue(torch.equal(batch["hidden_states"][0, :22], shard["h_last"]))
            self.assertTrue(torch.equal(batch["topk_ids"][0, :22], shard["topk_ids"]))
            self.assertTrue(torch.equal(batch["topk_logits"][0, :22], shard["topk_logits"]))
            self.assertTrue(torch.equal(batch["document_ids"][0, :12], torch.zeros(12, dtype=torch.long)))
            self.assertTrue(torch.equal(batch["document_ids"][0, 12:22], torch.ones(10, dtype=torch.long)))
            self.assertTrue(torch.equal(batch["document_ids"][0, 22:], torch.full((10,), -1, dtype=torch.long)))

    def test_export_overlay_qscales_and_lora_svd(self) -> None:
        # Check qscale_weight invariants including all-zero blocks
        w = torch.randn(4, 64, dtype=torch.bfloat16) * 2.5
        w[0, :32] = 0.0  # all-zero block must still emit positive normal pow2 (1.0f, exp=127)
        qs = compute_ue8m0_qscale_weight(w)
        self.assertEqual(tuple(qs.shape), (4, 2))
        self.assertEqual(qs.dtype, torch.float32)
        bits = qs.view(torch.int32)
        self.assertTrue(bool(((bits & 0x807FFFFF) == 0).all().item()))
        exps = (bits >> 23) & 0xFF
        self.assertTrue(bool(((exps >= 1) & (exps <= 253)).all().item()))
        self.assertEqual(float(qs[0, 0].item()), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_dir = tmp_path / "base"
            base_dir.mkdir()
            cfg = make_tiny_config()
            layer = write_synthetic_checkpoint(base_dir, cfg)

            # Perturb trained weights slightly and save
            with torch.no_grad():
                layer.mtp_linear.weight.add_(0.05)
                layer.wq.weight.sub_(0.03)
            trained_path = tmp_path / "trained.safetensors"
            save_file(layer.export_checkpoint_state_dict(), str(trained_path))

            extracted = extract_mtp_state_from_checkpoint(trained_path)
            overlay = build_mtp_overlay_tensors(extracted, has_checkpoint_qscales=True)
            for k in MTP_QSCALE_WEIGHT_KEYS:
                qname = k[: -len(".weight")] + ".qscale_weight"
                self.assertIn(qname, overlay)

            patched_dir = tmp_path / "patched"
            rep = export_patched_checkpoint_dir(base_dir, overlay, patched_dir)
            self.assertEqual(rep["linked_shards"], ["consolidated-00001-of-00002.safetensors"])
            self.assertEqual(rep["rewritten_shards"], ["consolidated-00002-of-00002.safetensors"])

            reloaded = Mistral5MtpLayer(cfg)
            reloaded.load_from_mistral5_checkpoint(patched_dir, dtype=torch.bfloat16)
            torch.testing.assert_close(
                reloaded.mtp_linear.weight.to(torch.bfloat16),
                layer.mtp_linear.weight.to(torch.bfloat16),
            )

            lora_dir = tmp_path / "lora_r16"
            lora_rep = export_mtp_lora_svd(base_dir, overlay, lora_dir, rank=16)
            self.assertGreaterEqual(lora_rep["num_matrices"], 2)
            self.assertLess(lora_rep["max_relative_svd_error"], 1e-2)
            self.assertTrue((lora_dir / "adapter_config.json").exists())
            self.assertTrue((lora_dir / "adapter_model.safetensors").exists())

    def test_end_to_end_speculators_trainer_smoke(self) -> None:
        """Exercise real vllm-project/speculators MTPDraftModel + Trainer end-to-end on CPU."""
        try:
            import speculators  # noqa: F401
        except ImportError:
            self.skipTest("speculators not installed in this Python environment")

        from tools.mtp_train.train_mtp_speculators import build_arg_parser, run_training

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_dir = tmp_path / "model"
            data_dir = tmp_path / "data"
            save_dir = tmp_path / "save"
            model_dir.mkdir()
            data_dir.mkdir()
            cfg = make_tiny_config()
            write_synthetic_checkpoint(model_dir, cfg)
            docs = [torch.randint(0, cfg.vocab_size, (24,), dtype=torch.int32) for _ in range(6)]
            write_synthetic_extmtp(data_dir / "shard0.extmtp", docs, dim=cfg.hidden_size, top_k=8, vocab=cfg.vocab_size)

            # Verify meta-init loader drops unused verifier_lm_head, silences verifier config
            # lookup warnings, preserves _IdentityVerifierNorm (no double norm), and keeps BF16.
            import logging

            warn_records: list[logging.LogRecord] = []

            class _Capture(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    if record.levelno >= logging.WARNING:
                        warn_records.append(record)

            utils_logger = logging.getLogger("speculators.models.utils")
            handler = _Capture()
            utils_logger.addHandler(handler)
            try:
                loaded = Mistral5MTPDraftModel.from_mistral5_checkpoint(cfg, model_dir, dtype=torch.bfloat16)
            finally:
                utils_logger.removeHandler(handler)

            self.assertEqual(warn_records, [], f"Unexpected verifier warnings: {[r.getMessage() for r in warn_records]}")
            if loaded.speculators_model is not None:
                self.assertFalse(hasattr(loaded.speculators_model, "verifier_lm_head"))
                self.assertIsInstance(loaded.speculators_model.verifier_norm, _IdentityVerifierNorm)
                probe = torch.randn(1, 4, cfg.hidden_size, dtype=torch.bfloat16)
                self.assertIs(loaded.speculators_model.verifier_norm(probe), probe)
            self.assertEqual(loaded.embed_tokens.weight.dtype, torch.bfloat16)
            self.assertEqual(loaded.lm_head.weight.dtype, torch.bfloat16)

            # Verify speculators SingleGPUCheckpointer.save_checkpoint() end-to-end (save_pretrained + config.json)
            from speculators.train.checkpointer import SingleGPUCheckpointer

            ckpt_dir = tmp_path / "ckpt_test"
            checkpointer = SingleGPUCheckpointer(str(ckpt_dir))
            opt = torch.optim.AdamW(loaded.mtp_layer.parameters(), lr=1e-4)
            checkpointer.save_checkpoint(loaded, [opt], epoch=0)
            self.assertTrue((ckpt_dir / "0" / "mtp_trained.safetensors").exists())
            self.assertTrue((ckpt_dir / "0" / "config.json").exists())
            saved_sd = load_file(str(ckpt_dir / "0" / "mtp_trained.safetensors"))
            self.assertIn("mtp_linear.weight", saved_sd)
            self.assertFalse(any(".experts." in k for k in saved_sd))

            # Test both pure speculators MTPDraftModel CE (kl_weight=0) and dual-temp KL (kl_weight=0.5)
            for idx, kl_w in enumerate(("0.0", "0.5")):
                out_dir = save_dir / f"run_{idx}"
                args = build_arg_parser().parse_args(
                    [
                        "--model-dir", str(model_dir),
                        "--data-dir", str(data_dir),
                        "--save-dir", str(out_dir),
                        "--seq-len", "32",
                        "--epochs", "1",
                        "--max-steps", "2",
                        "--grad-accum", "1",
                        "--num-steps", "3",
                        "--kl-weight", kl_w,
                        "--router-freeze-epochs", "0.5",
                        "--num-workers", "0",
                        "--val-fraction", "0.2",
                        "--predequant-experts",
                    ]
                )
                summary = run_training(args)
                self.assertEqual(summary["global_steps"], 2)
                self.assertTrue((out_dir / "mtp_trained.safetensors").exists())
                self.assertTrue((out_dir / "mtp_overlay.safetensors").exists())
                self.assertTrue((out_dir / "epoch_0" / "mtp_trained.safetensors").exists())
                self.assertTrue((out_dir / "train_summary.json").exists())
                # Verify post-training export_mtp_overlay.py works cleanly on saved mtp_trained.safetensors
                exported = build_mtp_overlay_tensors(
                    extract_mtp_state_from_checkpoint(out_dir / "mtp_trained.safetensors"),
                    has_checkpoint_qscales=True,
                )
                self.assertEqual(sum(1 for k in exported if k.endswith(".qscale_weight")), 8)


if __name__ == "__main__":
    unittest.main()
