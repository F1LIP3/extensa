"""Compile the production up parser and setup writer with a CPU-only device probe."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class UpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.exe = Path(tmp.name) / "extensa"
        subprocess.run(["c++", "-std=c++20", "-Iinclude", "-x", "c++", "-",
                        *[f"src/core/{name}.cpp" for name in (
                            "up", "agent_setup", "agent_setup_codex", "agent_setup_omp",
                            "agent_setup_json", "json", "safetensors")],
                        "-o", cls.exe], cwd=ROOT, check=True, text=True, input="""
#include "extensa/core/up.hpp"
#include <cstdlib>
#include <cstdio>
int main(int argc, char **argv) {
    std::vector<std::string> serve;
    int rc = extensa::setup::prepare_up(argc, argv, [] {
        return unsigned(std::atoi(std::getenv("TEST_MIB")));
    }, 16384, serve);
    for (auto& s : serve) std::printf("%s ", s.c_str());
    return rc;
}
""")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.models = self.home / "models"

    def up(self, *args, mib=8192):
        return subprocess.run([self.exe, "up", *args], capture_output=True, text=True,
                              env=dict(os.environ, HOME=str(self.home), TEST_MIB=str(mib),
                                       EXTENSA_EXPERT_STORE="", EXTENSA_MODEL_DIR=str(self.models)))

    def fixtures(self, lora_tensors=320, dflash_taps=(11, 19, 23, 27, 31, 35, 39)):
        for part, count in (("base", 1), ("lora", lora_tensors), ("dflash2-b8", 81)):
            path = self.models / part
            path.mkdir(parents=True, exist_ok=True)
            prefix = "adapter_" if part == "lora" else ""
            header = json.dumps({str(i): dict(shape=[1], dtype="BF16", data_offsets=[2*i, 2*i+2])
                                 for i in range(count)}).encode()
            (path / (prefix + "model.safetensors")).write_bytes(struct.pack("<Q", len(header)) +
                                                               header + bytes(2*count))
            (path / (prefix + "config.json")).write_text(json.dumps(
                dict(r=32, lora_alpha=64, peft_type="LORA", model_type="qwen4_moe",
                     rank_pattern={"mlp.shared_expert.gate_proj": 16},
                     alpha_pattern={"mlp.shared_expert.gate_proj": 32},
                     quantization_config=dict(quantized_layers={"x": dict(quant_algo="NVFP4")}),
                     dflash_config=dict(block_size=8, target_layer_ids=list(dflash_taps)))))
        base = self.models / "base"
        for name in ("tokenizer_config.json", "tiktoken.model"):
            (base / name).write_text("{}")
        (base / "model.safetensors.index.json").write_text('{"weight_map":{"0":"model.safetensors"}}')

    def test_missing(self):
        for opts in (["--dry-run"], []):
            result = self.up("--harness", "all", *opts)
            self.assertEqual(result.returncode, 1)
            for name in ("base", "lora", "dflash2-b8"):
                self.assertIn("install.sh --fetch " + name, result.stderr)
            self.assertFalse(list(self.home.iterdir()))
        self.assertEqual(self.up("--port", "65536").returncode, 2)
        self.assertEqual(self.up("--harness", "unknown").returncode, 2)

    def test_conflict_before_any_write(self):
        self.fixtures()
        config = self.home / ".codex/config.toml"
        config.parent.mkdir()
        config.write_text("[model_providers.extensa]\n")
        for options in (["--dry-run"], []):
            result = self.up("--harness", "all", *options)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse((self.home / ".pi").exists())
            self.assertEqual(config.read_text(), "[model_providers.extensa]\n")

    def test_tiers(self):
        self.fixtures()
        for mib, tier, ctx, kv in ((8192, "laptop", 32768, "int4"), (32768, "desktop", 131072, "int8")):
            result = self.up("--dry-run", "--harness", "all", "--port", "9009", mib=mib)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(result.stdout)
            self.assertEqual(list(self.home.iterdir()), [self.models])
            for expected in [tier, f"ctx {ctx}", kv, "127.0.0.1:9009/v1", "300s",
                             "pi ->", "codex ->", "claude-code ->", "opencode ->", "--uninstall"]:
                self.assertIn(expected, result.stderr)
        live = self.up("--harness", "pi", "--port", "9009")
        self.assertEqual(live.returncode, 0, live.stderr)
        self.assertIn("--spec-window 8 --ctx 32768 --kv-mode int4 --port 9009 --lazy-start --idle-sleep 300", live.stdout)
        self.assertIn("--expert-store mmap", live.stdout)
        self.assertIn("127.0.0.1:9009/v1", (self.home / ".pi/agent/models.json").read_text())
        (self.models / "dflash2-b8/config.json").write_text('{"dflash_config":{"block_size":16,"target_layer_ids":[11,19,23,27,31,35,39]}}')
        self.assertEqual(self.up("--dry-run").returncode, 1)

    def test_checkpoint_variants(self):
        # Legacy 5-tap drafter + 80-tensor attention-only LoRA remain accepted.
        self.fixtures(lora_tensors=80, dflash_taps=(19, 23, 27, 31, 35))
        legacy = self.up("--dry-run")
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        self.assertIn("NVFP4 + LoRA + DFlash2 B=8", legacy.stderr)
        # Wrong drafter taps rejected.
        self.fixtures(lora_tensors=320, dflash_taps=(19, 23, 27, 31, 36))
        self.assertEqual(self.up("--dry-run").returncode, 1)
        # Unexpected LoRA tensor count rejected.
        self.fixtures(lora_tensors=160, dflash_taps=(11, 19, 23, 27, 31, 35, 39))
        self.assertEqual(self.up("--dry-run").returncode, 1)
        # Non-integer floats must not truncate to valid ints.
        self.fixtures()
        (self.models / "lora/adapter_config.json").write_text('{"peft_type":"LORA","r":32.5,"lora_alpha":64}')
        self.assertEqual(self.up("--dry-run").returncode, 1)
        self.fixtures()
        (self.models / "lora/adapter_config.json").write_text('{"peft_type":"LORA","r":32,"lora_alpha":64.5}')
        self.assertEqual(self.up("--dry-run").returncode, 1)
        self.fixtures()
        (self.models / "dflash2-b8/config.json").write_text(
            '{"dflash_config":{"block_size":8.5,"target_layer_ids":[11,19,23,27,31,35,39]}}'
        )
        self.assertEqual(self.up("--dry-run").returncode, 1)
        self.fixtures()
        (self.models / "dflash2-b8/config.json").write_text(
            '{"dflash_config":{"block_size":8,"target_layer_ids":[11.5,19,23,27,31,35,39]}}'
        )
        self.assertEqual(self.up("--dry-run").returncode, 1)


if __name__ == "__main__":
    unittest.main()
