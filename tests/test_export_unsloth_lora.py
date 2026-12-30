#!/usr/bin/env python3
"""Unit tests for Mistral 5 Unsloth->Extensa LoRA export, zero-LoRA check, and Day-2 prep scripts."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_zero_lora_m5  # noqa: E402
import export_unsloth_lora_to_extensa as exporter  # noqa: E402
from lora_train import build_sft_mix, run_rlvr_round, run_unsloth_sft  # noqa: E402


def _write_synthetic_unsloth_adapter(
    out_dir: Path,
    rank: int = 64,
    alpha: int = 128,
    *,
    use_default_infix: bool = False,
    extra_entries: list[tuple[str, str, list[int], bytes]] | None = None,
    rank_pattern: dict[str, int] | None = None,
    alpha_pattern: dict[str, float] | None = None,
    subset_limit: int | None = None,
) -> list[tuple[str, exporter.TargetSpec]]:
    """Build a synthetic Unsloth folded-block adapter covering all 152 lossless BF16 dense matrices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    modules = exporter.expected_unsloth_module_names(exporter.NANO_DEFAULT_PARAMS)
    if subset_limit is not None:
        modules = modules[:subset_limit]

    infix = ".default" if use_default_infix else ""
    entries: list[tuple[str, str, list[int], bytes]] = []
    for idx, (unsloth_mod, spec) in enumerate(modules):
        # Distinct 2-byte BF16 tag per matrix so payload preservation is verified bit-for-bit.
        tag_a = struct.pack("<H", 0x3F80 + (idx % 64))
        tag_b = struct.pack("<H", 0xBF80 + (idx % 64))
        raw_a = tag_a * (rank * spec.in_features)
        raw_b = tag_b * (spec.out_features * rank)
        entries.append((f"base_model.model.{unsloth_mod}.lora_A{infix}.weight", "BF16", [rank, spec.in_features], raw_a))
        entries.append((f"base_model.model.{unsloth_mod}.lora_B{infix}.weight", "BF16", [spec.out_features, rank], raw_b))

    if extra_entries:
        entries.extend(extra_entries)

    exporter.write_safetensors_deterministic(out_dir / "adapter_model.safetensors", entries)
    cfg: dict = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": exporter.build_unsloth_target_regex(exporter.NANO_DEFAULT_PARAMS),
    }
    if rank_pattern:
        cfg["rank_pattern"] = rank_pattern
    if alpha_pattern:
        cfg["alpha_pattern"] = alpha_pattern
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return modules


def _simulate_cpp_map_mistral5_lora_target(source: str) -> str:
    """Exact Python mirror of src/models/mistral5/lora.cpp:map_mistral5_lora_target."""
    name = source
    if name.endswith(".weight"):
        name = name[: -len(".weight")]
    for prefix in ("base_model.model.", "base_model.", "module.", "model."):
        while name.startswith(prefix):
            name = name[len(prefix) :]
    if name.startswith("language_model."):
        name = name[len("language_model.") :]
    if name.startswith("decoder."):
        name = name[len("decoder.") :]

    for pair in ("self_attn.", "self_attention."):
        if pair in name:
            name = name.replace(pair, "attention.", 1)

    for frm, to in (
        ("attention.q_proj", "attention.wq"),
        ("attention.k_proj", "attention.wk"),
        ("attention.v_proj", "attention.wv"),
        ("attention.o_proj", "attention.wo"),
        ("attention.linear_proj", "attention.wo"),
        ("attention.dense", "attention.wo"),
        ("attention.linear_qkv", "attention.in_proj"),
        ("attention.qkv_proj", "attention.in_proj"),
        ("attention.wqkv_proj", "attention.wqkv"),
    ):
        if name.endswith(frm):
            name = name[: -len(frm)] + to
            break

    for frm, to in (
        ("mlp.shared_expert.up_proj", "shared_experts.w1"),
        ("mlp.shared_expert.linear_fc1", "shared_experts.w1"),
        ("mlp.shared_experts.up_proj", "shared_experts.w1"),
        ("mlp.shared_experts.linear_fc1", "shared_experts.w1"),
        ("mlp.shared_experts.w1", "shared_experts.w1"),
        ("mlp.shared_expert.down_proj", "shared_experts.w2"),
        ("mlp.shared_expert.linear_fc2", "shared_experts.w2"),
        ("mlp.shared_experts.down_proj", "shared_experts.w2"),
        ("mlp.shared_experts.linear_fc2", "shared_experts.w2"),
        ("mlp.shared_experts.w2", "shared_experts.w2"),
        ("mlp.linear_fc1", "ffn.ffn.w1"),
        ("mlp.up_proj", "ffn.ffn.w1"),
        ("mlp.linear_fc2", "ffn.ffn.w2"),
        ("mlp.down_proj", "ffn.ffn.w2"),
        ("mlp.ffn.ffn.w1", "ffn.ffn.w1"),
        ("mlp.ffn.ffn.w2", "ffn.ffn.w2"),
        ("mlp.routed_expert_down_proj", "routed_expert_down_proj"),
        ("mlp.routed_expert_up_proj", "routed_expert_up_proj"),
        ("mlp.routed_experts.down_proj", "routed_expert_down_proj"),
        ("mlp.routed_experts.up_proj", "routed_expert_up_proj"),
        ("mlp.routed_expert.down_proj", "routed_expert_down_proj"),
        ("mlp.routed_expert.up_proj", "routed_expert_up_proj"),
        ("mlp.latent_down_proj", "routed_expert_down_proj"),
        ("mlp.latent_up_proj", "routed_expert_up_proj"),
        (".latent_down_proj", ".routed_expert_down_proj"),
        (".latent_up_proj", ".routed_expert_up_proj"),
    ):
        if name.endswith(frm):
            name = name[: -len(frm)] + to
            break

    if name.startswith("mtp_layers.") and ".self_attn." in name:
        name = name.replace(".self_attn.", ".attention.", 1)
    return name + ".weight"


class TestExportUnslothLora(unittest.TestCase):
    def test_nano_topology_matches_config_cpp(self) -> None:
        blocks = exporter.build_topology(exporter.NANO_DEFAULT_PARAMS)
        self.assertEqual(len(blocks), 40)

        ckpt_ids = exporter.distinct_checkpoint_layer_ids(blocks)
        self.assertEqual(len(ckpt_ids), 44)
        self.assertEqual(ckpt_ids[:7], [0, 1, 2, 3, 4, 5, 7])
        self.assertEqual(ckpt_ids[-4:], [68, 69, 70, 71])
        self.assertNotIn(6, ckpt_ids)  # sublayer 6 is folded into layers.5 via shortcut_moe_pos1

        dsa_blocks = [(b.block_idx, b.mixer_checkpoint_index) for b in blocks if b.mixer == "dsa"]
        self.assertEqual(dsa_blocks, [(3, 5), (7, 12), (12, 21), (17, 30), (22, 39), (27, 48), (32, 57), (36, 64)])

        dense_blocks = [(b.block_idx, b.ffn_checkpoint_index) for b in blocks if b.ffn == "dense"]
        self.assertEqual(dense_blocks, [(0, 1), (1, 3), (38, 69), (39, 71)])

        self.assertEqual(sum(1 for b in blocks if b.mixer == "gdp"), 32)
        self.assertEqual(sum(1 for b in blocks if b.ffn == "moe"), 28)
        self.assertEqual(sum(1 for b in blocks if b.ffn == "none"), 8)

    def test_target_regex_selects_exact_152_dense_matrices_only(self) -> None:
        blocks = exporter.build_topology(exporter.NANO_DEFAULT_PARAMS)
        regex = re.compile(exporter.build_unsloth_target_regex(exporter.NANO_DEFAULT_PARAMS, blocks))

        expected = exporter.expected_unsloth_module_names(exporter.NANO_DEFAULT_PARAMS, blocks)
        self.assertEqual(len(expected), 152)  # 32 DSA + 56 MoE latent + 56 shared + 8 dense FFN
        for unsloth_mod, _ in expected:
            self.assertIsNotNone(regex.search(unsloth_mod), f"regex missed lossless target {unsloth_mod}")

        # Must NEVER match GDP attention or routed MXFP4 experts or no-FFN blocks.
        for b in blocks:
            if b.mixer == "gdp":
                for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    name = f"model.layers.{b.block_idx}.self_attn.{p}"
                    self.assertIsNone(regex.search(name), f"regex leaked GDP target {name}")
            if b.ffn == "moe":
                for expert_name in (
                    f"model.layers.{b.block_idx}.mlp.experts.0.w1",
                    f"model.layers.{b.block_idx}.mlp.experts.gate_up_proj",
                    f"model.layers.{b.block_idx}.mlp.up_proj",
                ):
                    self.assertIsNone(regex.search(expert_name), f"regex leaked non-target {expert_name}")
            if b.ffn == "none":
                for bad in (
                    f"model.layers.{b.block_idx}.mlp.up_proj",
                    f"model.layers.{b.block_idx}.mlp.latent_down_proj",
                ):
                    self.assertIsNone(regex.search(bad), f"regex leaked no-FFN target {bad}")

    def test_full_152_r64_roundtrip_58064896_params_deterministic(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_export_r64_") as td:
            root = Path(td)
            in_dir = root / "unsloth_r64"
            out1 = root / "extensa_out1"
            out2 = root / "extensa_out2"

            modules = _write_synthetic_unsloth_adapter(in_dir, rank=64, alpha=128)
            self.assertEqual(len(modules), 152)

            s1 = exporter.export_adapter(in_dir, out1)
            s2 = exporter.export_adapter(in_dir, out2)

            self.assertEqual(s1["num_blocks"], 40)
            self.assertEqual(s1["num_checkpoint_layers"], 44)
            self.assertEqual(s1["num_targets"], 152)
            self.assertEqual(s1["expected_trunk_targets"], 152)
            self.assertEqual(s1["missing_trunk_targets"], 0)
            self.assertEqual(s1["total_params"], 58_064_896)
            self.assertEqual(s1["collisions"], 0)
            self.assertEqual(s1["skipped_experts"], 0)
            self.assertEqual(s1["gdp_targets"], 0)
            self.assertEqual(
                s1["surface_counts"],
                {"dense_ffn": 8, "dsa": 32, "moe_latent": 56, "shared_expert": 56},
            )
            # Byte-for-byte deterministic output across repeated runs.
            self.assertEqual(s1["sha256"], s2["sha256"])
            self.assertEqual(
                (out1 / "adapter_config.json").read_bytes(),
                (out2 / "adapter_config.json").read_bytes(),
            )

            # Verify every emitted key maps cleanly through C++ map_mistral5_lora_target with 0 collisions.
            hdr, data_start = exporter.read_safetensors_header(out1 / "adapter_model.safetensors")
            tensor_keys = sorted(k for k in hdr if k != "__metadata__")
            self.assertEqual(len(tensor_keys), 304)  # 152 * (lora_A + lora_B)
            expected_targets = exporter.expected_lossless_dense_targets(exporter.NANO_DEFAULT_PARAMS)
            seen_cpp_targets: set[str] = set()
            with open(out1 / "adapter_model.safetensors", "rb") as fh:
                for idx, (_, spec) in enumerate(modules):
                    key_a = f"base_model.model.{spec.canonical_module}.lora_A.weight"
                    key_b = f"base_model.model.{spec.canonical_module}.lora_B.weight"
                    self.assertIn(key_a, hdr)
                    self.assertIn(key_b, hdr)
                    self.assertEqual(hdr[key_a]["shape"], [64, spec.in_features])
                    self.assertEqual(hdr[key_b]["shape"], [spec.out_features, 64])
                    cpp_w = _simulate_cpp_map_mistral5_lora_target(key_a[: -len(".lora_A.weight")])
                    self.assertEqual(cpp_w, f"{spec.canonical_module}.weight")
                    self.assertIn(spec.canonical_module, expected_targets)
                    seen_cpp_targets.add(cpp_w)
                    # Spot-check preserved first 2-byte BF16 tag on lora_A and lora_B.
                    fh.seek(data_start + hdr[key_a]["data_offsets"][0])
                    self.assertEqual(fh.read(2), struct.pack("<H", 0x3F80 + (idx % 64)))
                    fh.seek(data_start + hdr[key_b]["data_offsets"][0])
                    self.assertEqual(fh.read(2), struct.pack("<H", 0xBF80 + (idx % 64)))
            self.assertEqual(len(seen_cpp_targets), 152)

            # Verify --verify-only on the exported checkpoint-indexed adapter passes cleanly.
            v_summary = exporter.export_adapter(
                out1, None, already_checkpoint_indexed=True, verify_only=True
            )
            self.assertEqual(v_summary["num_targets"], 152)
            self.assertEqual(v_summary["total_params"], 58_064_896)
            self.assertEqual(v_summary["collisions"], 0)
            self.assertEqual(v_summary["skipped_experts"], 0)

    def test_keep_latent_alias_and_default_infix_and_pattern_remap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_export_alias_") as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            _write_synthetic_unsloth_adapter(
                in_dir,
                rank=2,
                alpha=4,
                use_default_infix=True,
                rank_pattern={"model.layers.3.mlp.latent_down_proj": 2},
                alpha_pattern={"model.layers.0.mlp.up_proj": 8.0},
            )
            summary = exporter.export_adapter(in_dir, out_dir, keep_latent_alias=True)
            self.assertEqual(summary["num_targets"], 152)
            self.assertEqual(summary["collisions"], 0)
            self.assertEqual(summary["skipped_experts"], 0)

            hdr, _ = exporter.read_safetensors_header(out_dir / "adapter_model.safetensors")
            self.assertIn("base_model.model.layers.5.mlp.latent_down_proj.lora_A.weight", hdr)
            self.assertIn("base_model.model.layers.5.mlp.latent_up_proj.lora_B.weight", hdr)
            # Confirm C++ lora.cpp alias maps every emitted key to the exact canonical checkpoint weight.
            mapped_a = _simulate_cpp_map_mistral5_lora_target(
                "base_model.model.layers.5.mlp.latent_down_proj"
            )
            self.assertEqual(mapped_a, "layers.5.routed_expert_down_proj.weight")

            out_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["rank_pattern"], {"layers.5.mlp.latent_down_proj": 2})
            self.assertEqual(out_cfg["alpha_pattern"], {"layers.1.ffn.ffn.w1": 8.0})

    def test_rejects_routed_experts_gdp_collisions_and_bad_shapes(self) -> None:
        bf16_z = b"\x00\x00"
        with tempfile.TemporaryDirectory(prefix="m5_export_neg_") as td:
            root = Path(td)

            # 1. Routed MXFP4 expert must be rejected.
            d_exp = root / "bad_expert"
            _write_synthetic_unsloth_adapter(
                d_exp,
                rank=2,
                alpha=4,
                subset_limit=2,
                extra_entries=[
                    ("base_model.model.model.layers.3.mlp.experts.0.w1.lora_A.weight", "BF16", [2, 768], bf16_z * (2 * 768)),
                    ("base_model.model.model.layers.3.mlp.experts.0.w1.lora_B.weight", "BF16", [4096, 2], bf16_z * (4096 * 2)),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Routed MXFP4 expert"):
                exporter.export_adapter(d_exp, root / "o1", allow_subset=True)

            # 2. GDP attention must be rejected by default.
            d_gdp = root / "bad_gdp"
            _write_synthetic_unsloth_adapter(
                d_gdp,
                rank=2,
                alpha=4,
                subset_limit=2,
                extra_entries=[
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "BF16", [2, 3072], bf16_z * (2 * 3072)),
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "BF16", [3072, 2], bf16_z * (3072 * 2)),
                ],
            )
            with self.assertRaisesRegex(ValueError, "GDP attention"):
                exporter.export_adapter(d_gdp, root / "o2", allow_subset=True)

            # 3. Collision between two aliases for the same target must be rejected.
            d_col = root / "bad_col"
            _write_synthetic_unsloth_adapter(
                d_col,
                rank=2,
                alpha=4,
                subset_limit=10,  # includes block 3 mlp.latent_down_proj
                extra_entries=[
                    ("base_model.model.model.layers.3.mlp.routed_expert_down_proj.lora_A.weight", "BF16", [2, 3072], bf16_z * (2 * 3072)),
                    ("base_model.model.model.layers.3.mlp.routed_expert_down_proj.lora_B.weight", "BF16", [768, 2], bf16_z * (768 * 2)),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Collision"):
                exporter.export_adapter(d_col, root / "o3", allow_subset=True)

            # 4. Partial adapter rejected without --allow-subset.
            d_sub = root / "sub"
            _write_synthetic_unsloth_adapter(d_sub, rank=2, alpha=4, subset_limit=4)
            with self.assertRaisesRegex(ValueError, "missing 148/152"):
                exporter.export_adapter(d_sub, root / "o4", allow_subset=False)

    def test_check_zero_lora_m5_targets_are_valid_nano_layers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m5_zero_check_") as td:
            zdir = Path(td) / "zero_lora"
            n_targets = check_zero_lora_m5.build_zero_lora(zdir, rank=4, alpha=8)
            self.assertEqual(n_targets, 10)
            hdr, _ = exporter.read_safetensors_header(zdir / "adapter_model.safetensors")
            for k in hdr:
                self.assertNotIn("layers.6.", k, f"Regression: invalid layers.6 key {k}")
            # Must validate cleanly against exact NemoChonk Nano dense tensor specs.
            summary = exporter.export_adapter(
                zdir,
                None,
                already_checkpoint_indexed=True,
                allow_subset=True,
                verify_only=True,
            )
            self.assertEqual(summary["num_targets"], 10)
            self.assertEqual(summary["collisions"], 0)
            self.assertEqual(summary["skipped_experts"], 0)
            self.assertEqual(summary["gdp_targets"], 0)

    def test_lora_train_day2_prep_dry_runs_and_invariants(self) -> None:
        # 1. Stage-1 SFT mix dry-run + hygiene filters.
        self.assertEqual(build_sft_mix.main(["--dry-run"]), 0)
        ok_bad_tc, reason = build_sft_mix.filter_trajectory(
            {
                "verified_pass": True,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": "{broken"}}]},
                ],
            },
            "flash_verified",
        )
        self.assertFalse(ok_bad_tc)
        self.assertIn("bad_tool_calls", reason)

        # 2. Stage-1 Unsloth SFT --dry-run and --smoke --dry-run CLI checks.
        for extra in (["--dry-run"], ["--smoke", "--dry-run"]):
            proc = subprocess.run(
                [sys.executable, str(TOOLS_DIR / "lora_train" / "run_unsloth_sft.py"), *extra],
                capture_output=True,
                text=True,
                check=True,
            )
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["lora"]["expected_target_matrices"], 152)
            self.assertEqual(plan["lora"]["expected_trainable_params"], 24_379_392)
            self.assertEqual(plan["lora"]["routed_experts_trainable"], 0)
            self.assertEqual(plan["lora"]["gdp_layers_trainable"], 0)

        # 3. Stage-2 RLVR reward invariant, frontier filter, and --dry-run CLI check.
        run_rlvr_round.verify_reward_ordering_invariant()
        hack_r = run_rlvr_round.compute_rlvr_reward(
            run_rlvr_round.RolloutOutcome(all_tests_passed=True, fraction_passed=1.0, test_checksum_changed=True)
        )
        self.assertEqual(hack_r["total"], -1.0)
        frontier = run_rlvr_round.select_frontier_tasks(
            [
                {"id": "too_hard", "pass_rate": 0.05},
                {"id": "sweet_spot", "pass_rate": 0.40},
                {"id": "already_solved", "pass_rate": 0.85},
            ]
        )
        self.assertEqual([t["id"] for t in frontier], ["sweet_spot"])

        proc_rl = subprocess.run(
            [sys.executable, str(TOOLS_DIR / "lora_train" / "run_rlvr_round.py"), "--round-id", "2", "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        rl_plan = json.loads(proc_rl.stdout)
        self.assertEqual(rl_plan["policy_update"]["expected_target_matrices"], 152)
        self.assertEqual(rl_plan["policy_update"]["expected_trainable_params"], 24_379_392)
        self.assertEqual(rl_plan["policy_update"]["verified_opsd_weight"], 0.15)
        self.assertTrue(rl_plan["reward_spec"]["ordering_invariant_verified"])


if __name__ == "__main__":
    unittest.main()
