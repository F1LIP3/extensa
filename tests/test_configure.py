"""Unit tests for configure.py without a GPU or driver."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import configure


def _linux_args(**overrides):
    defaults = {
        "launcher": "none",
        "ccache_base_dir": None,
        "asan": False,
        "ubsan": False,
        "tsan": False,
        "debug": False,
        "portable": True,
        "lto": False,
        "werror": False,
        "cxx": "g++",
        "cuda_path": "/opt/cuda",
        "cuda_arch": "89",
        "out": "build.ninja",
    }
    defaults.update(overrides)
    return type("Args", (), defaults)()


def _win_args(**overrides):
    defaults = {
        "pcre2_dir": "C:\\pcre2",
        "pcre2_static": False,
        "static": False,
        "cuda_path": "C:\\CUDA\\v12.8",
        "cuda_arch": "89",
        "debug": False,
        "werror": False,
        "out": "build.ninja",
    }
    defaults.update(overrides)
    return type("Args", (), defaults)()


class ArchitectureTest(unittest.TestCase):
    @patch("configure.subprocess.check_output")
    def test_auto(self, probe):
        probe.return_value = "8.9\n"
        self.assertEqual(configure.detect_cuda_arch(), "89")
        for value in ("", "99.9", FileNotFoundError(), subprocess.TimeoutExpired("probe", 5)):
            probe.side_effect = [value]
            with self.assertRaisesRegex(SystemExit, "--cuda-arch="):
                configure.detect_cuda_arch()

    @patch("sys.argv", ["configure.py", "--target-os=linux", "--cuda-path=/cuda", "--cuda-arch=89"])
    @patch("configure.detect_cuda_arch")
    @patch("configure.generate_linux_ninja", return_value=([], "test"))
    def test_explicit(self, generate, detect):
        with patch("builtins.open", mock_open()):
            configure.main()
        detect.assert_not_called()
        self.assertEqual(generate.call_args.args[0].cuda_arch, "89")

    @patch("configure.detect_pcre2_windows", return_value=("C:\\pcre2", "pcre2-8.lib", False, False))
    @patch("configure.git_revision", return_value="testrev")
    def test_windows_stack_reserve_and_werror(self, _rev, _pcre2):
        lines, _ = configure.generate_windows_ninja(_win_args(werror=False), ["qwen4_moe"], [], [], [])
        ldflags = [line for line in lines if line.startswith("ldflags = ")]
        cxxflags = [line for line in lines if line.startswith("cxxflags = ")]
        self.assertEqual(len(ldflags), 1)
        self.assertIn("/STACK:8388608", ldflags[0])
        self.assertEqual(len(cxxflags), 1)
        self.assertNotIn("/WX", cxxflags[0])

        lines_w, _ = configure.generate_windows_ninja(_win_args(werror=True), ["qwen4_moe"], [], [], [])
        cxxflags_w = [line for line in lines_w if line.startswith("cxxflags = ")][0]
        self.assertIn("/WX", cxxflags_w)

    @patch("configure.git_revision", return_value="testrev")
    def test_linux_warnings_and_werror(self, _rev):
        lines, _ = configure.generate_linux_ninja(_linux_args(werror=False), ["qwen4_moe"], [], [], [])
        cxxflags = [line for line in lines if line.startswith("cxxflags = ")][0]
        nvccflags = [line for line in lines if line.startswith("nvccflags = ")][0]
        for flag in ("-Wshadow", "-Wformat=2", "-Wundef", "-Wnull-dereference"):
            self.assertIn(flag, cxxflags)
        self.assertNotIn("-Werror", cxxflags)
        self.assertIn("-Xcompiler -Wall,-Wextra,-Wno-unused-parameter", nvccflags)
        self.assertIn("--Werror cross-execution-space-call", nvccflags)

        lines_w, _ = configure.generate_linux_ninja(_linux_args(werror=True), ["qwen4_moe"], [], [], [])
        cxxflags_w = [line for line in lines_w if line.startswith("cxxflags = ")][0]
        self.assertIn("-Werror", cxxflags_w)
        self.assertNotIn("-Wno-error=tsan", cxxflags_w)

        with patch("configure.subprocess.check_output", return_value="15\n"):
            lines_tsan, _ = configure.generate_linux_ninja(
                _linux_args(werror=True, tsan=True), ["qwen4_moe"], [], [], []
            )
        cxxflags_tsan = next(line for line in lines_tsan if line.startswith("cxxflags = "))
        for flag in ("-fsanitize=thread", "-Werror", "-Wno-error=tsan", "-Wno-error=null-dereference"):
            self.assertIn(flag, cxxflags_tsan.split())

    def test_linux_asan_tsan_conflict(self):
        with self.assertRaisesRegex(SystemExit, "--asan and --tsan"):
            configure.generate_linux_ninja(_linux_args(asan=True, tsan=True), ["qwen4_moe"], [], [], [])

    @patch("configure.git_revision", return_value="testrev")
    def test_sm61_stub_on_non_pascal(self, _rev):
        lines_89, _ = configure.generate_linux_ninja(
            _linux_args(cuda_arch="89"), ["qwen4_moe"], [], ["src/ops/gemv_sm61.cu"], []
        )
        app_link = [l for l in lines_89 if l.startswith("build build/extensa:")][0]
        test_link = [l for l in lines_89 if l.startswith("build build/extensa-test:")][0]
        self.assertIn("gemv_sm61_stub.cpp.o", app_link)
        self.assertNotIn("gemv_sm61.cu.o", app_link)
        self.assertIn("gemv_sm61.cu.o", test_link)
        self.assertNotIn("gemv_sm61_stub.cpp.o", test_link)

        lines_61, _ = configure.generate_linux_ninja(
            _linux_args(cuda_arch="61"), ["qwen4_moe"], [], ["src/ops/gemv_sm61.cu"], []
        )
        app_link_61 = [l for l in lines_61 if l.startswith("build build/extensa:")][0]
        self.assertIn("gemv_sm61.cu.o", app_link_61)
        self.assertNotIn("gemv_sm61_stub.cpp.o", app_link_61)

    @patch("sys.argv", ["configure.py", "--target-os=linux", "--vulkan"])
    @patch("configure.detect_cuda_arch")
    @patch("configure.detect_cuda_path")
    def test_vulkan_linux_no_cuda(self, detect_path, detect_arch):
        written = []
        m = mock_open()
        m.return_value.write.side_effect = written.append
        with patch("builtins.open", m):
            configure.main()
        detect_path.assert_not_called()
        detect_arch.assert_not_called()
        text = "".join(written)
        self.assertIn("build build/extensa:", text)
        self.assertIn("build build/extensa-vulkan-test:", text)
        self.assertIn("src/core/image_codec.cpp", text)
        self.assertIn("src/core/runtime_config.cpp", text)
        self.assertIn("src/core/kit/lora_merger.cpp", text)
        self.assertIn("src/server/gemini_protocol.cpp", text)
        self.assertIn("src/server/mistral_protocol.cpp", text)
        app_link = next(line for line in text.splitlines() if line.startswith("build build/extensa: link "))
        for src in configure.PREFIX_CACHE_CXX + configure.AGENT_SETUP_CXX + configure.HTTP_SERVER_CXX:
            self.assertIn(f"build/obj/vulkan/{src}.o", app_link.split())
        self.assertIn("-DEXTENSA_NO_CUDA=1", text)
        self.assertIn("-luring -lpthread -ldl -lm", text)
        self.assertNotIn("Perlia", text)

    @patch("sys.argv", ["configure.py", "--target-os=linux", "--vulkan-test-only"])
    @patch("configure.detect_cuda_arch")
    def test_vulkan_test_only_linux(self, detect_arch):
        written = []
        m = mock_open()
        m.return_value.write.side_effect = written.append
        with patch("builtins.open", m):
            configure.main()
        detect_arch.assert_not_called()
        text = "".join(written)
        self.assertIn("build build/extensa-vulkan-test:", text)
        self.assertNotIn("build build/extensa:", text)

    @patch("configure.detect_cuda_arch")
    @patch("configure.detect_cuda_path")
    def test_vulkan_models_validation(self, detect_path, detect_arch):
        for bad_argv, pattern in (
            (["configure.py", "--target-os=linux", "--vulkan", "--models=mistral5"], r"--vulkan only supports --models=qwen4_moe.*mistral5"),
            (["configure.py", "--target-os=linux", "--vulkan", "--models=qwen4_moe,mistral5"], r"--vulkan only supports --models=qwen4_moe.*mistral5"),
            (["configure.py", "--target-os=linux", "--vulkan-test-only", "--models=mistral5"], r"--vulkan-test-only only supports --models=qwen4_moe.*mistral5"),
            (["configure.py", "--target-os=linux", "--vulkan", "--models=unknown_model"], r"Unknown model module: unknown_model"),
        ):
            with patch("sys.argv", bad_argv):
                with self.assertRaisesRegex(SystemExit, pattern):
                    configure.main()

        written = []
        m = mock_open()
        m.return_value.write.side_effect = written.append
        with patch("sys.argv", ["configure.py", "--target-os=linux", "--vulkan", "--models=qwen4_moe"]):
            with patch("builtins.open", m):
                configure.main()
        self.assertIn("build build/extensa:", "".join(written))
        detect_path.assert_not_called()
        detect_arch.assert_not_called()

    @patch("configure.os.makedirs")
    @patch("configure.detect_pcre2_windows", return_value=("C:\\pcre2", "pcre2-8.lib", False, False))
    def test_vulkan_windows_stack_and_headers(self, _pcre2, _mkdir):
        args = type("Args", (), {
            "vulkan": True,
            "vulkan_test_only": False,
            "pcre2_dir": "C:\\pcre2",
            "pcre2_static": False,
            "static": False,
            "debug": False,
            "out": "build.ninja",
        })()
        lines, _ = configure.generate_vulkan(args, "windows")
        text = "\n".join(lines)
        self.assertIn("/STACK:8388608", text)
        self.assertIn("src/core/image_codec.cpp", text)
        self.assertIn("src/core/runtime_config.cpp", text)
        self.assertIn("src/core/kit/lora_merger.cpp", text)
        self.assertIn("include/extensa/kit/lora_merger.hpp", text)
        self.assertIn("include/extensa/core/compiler.hpp", text)
        self.assertIn("include/extensa/core/image_codec.hpp", text)
        self.assertIn("include/extensa/core/runtime_config.hpp", text)
        self.assertIn("include/extensa/core/win_net.hpp", text)
        self.assertIn("src/server/gemini_protocol.cpp", text)
        self.assertIn("src/server/mistral_protocol.cpp", text)
        self.assertIn("include/extensa/server/gemini_protocol.hpp", text)
        self.assertIn("include/extensa/server/mistral_protocol.hpp", text)
        self.assertIn("src/server/protocol_common.hpp", text)
        app_build = next(line for line in lines if line.startswith("build build/extensa.exe: vulkan "))
        sources, headers = app_build.split(" | ")
        for src in configure.PREFIX_CACHE_CXX + configure.AGENT_SETUP_CXX + configure.HTTP_SERVER_CXX:
            self.assertIn(src, sources.split())
        for header in (
            "include/extensa/core/disk_prefix_format.hpp",
            "include/extensa/core/disk_prefix_cache.hpp",
            "include/extensa/core/os_compat.hpp",
            "include/extensa/core/agent_setup.hpp",
            "src/core/disk_prefix_prefetch.hpp",
            "src/core/setup/setup_internal.hpp",
            "src/server/http_auth.hpp",
            "src/server/http_codec.hpp",
            "src/server/generation_runner.hpp",
            "src/server/openai_handlers.hpp",
        ):
            self.assertIn(header, headers.split())
        self.assertIn("src/extensa.manifest", text)
        self.assertNotIn("Perlia", text)

    def test_ops_groups_resolution(self):
        q_cxx, q_cu, q_defs = configure.resolve_model_sources(["qwen4_moe"])
        for kit_src in (
            "src/core/kit/lora_merger.cpp",
            "src/core/kit/spec_lookup.cpp",
            "src/core/kit/spec_cost.cpp",
            "src/core/kit/spec_tree.cpp",
            "src/core/kit/cuda_graph_manager.cpp",
            "src/core/kit/moe_cache.cpp",
        ):
            self.assertIn(kit_src, q_cxx)
        for core_cu in (
            "src/core/kit/lora_merger_ops.cu",
            "src/core/kit/spec_verify.cu",
            "src/ops/activations.cu",
            "src/ops/norms.cu",
            "src/ops/sampling_ops.cu",
            "src/ops/moe_routing.cu",
        ):
            self.assertIn(core_cu, q_cu)
        self.assertIn("src/ops/gemv_moe_nvfp4_decode.cu", q_cu)
        self.assertNotIn("src/ops/gemv_moe_mxfp4.cu", q_cu)
        self.assertNotIn("src/ops/gemv_q2_lmhead.cu", q_cu)
        self.assertIn("src/ops/gemv_q6_batch32.cu", q_cu)
        self.assertIn("EXTENSA_OPS_NVFP4_MOE=1", q_defs)
        self.assertIn("EXTENSA_OPS_Q6_B32=1", q_defs)
        self.assertNotIn("EXTENSA_OPS_MXFP4_MOE=1", q_defs)

        m_cxx, m_cu, m_defs = configure.resolve_model_sources(["mistral5"])
        for kit_src in (
            "src/core/kit/lora_merger.cpp",
            "src/core/kit/spec_lookup.cpp",
            "src/core/kit/spec_cost.cpp",
            "src/core/kit/spec_tree.cpp",
            "src/core/kit/cuda_graph_manager.cpp",
            "src/core/kit/moe_cache.cpp",
        ):
            self.assertIn(kit_src, m_cxx)
        for core_cu in (
            "src/core/kit/lora_merger_ops.cu",
            "src/core/kit/spec_verify.cu",
            "src/ops/activations.cu",
            "src/ops/norms.cu",
            "src/ops/sampling_ops.cu",
            "src/ops/moe_routing.cu",
        ):
            self.assertIn(core_cu, m_cu)
        self.assertIn("src/ops/cpu_mxfp4.cpp", m_cxx)
        self.assertIn("src/ops/gemv_moe_mxfp4.cu", m_cu)
        self.assertIn("src/ops/gemv_q2_lmhead.cu", m_cu)
        self.assertIn("src/ops/gemv_q6_batch32.cu", m_cu)
        self.assertNotIn("src/ops/gemv_moe_nvfp4_decode.cu", m_cu)
        self.assertNotIn("src/ops/gemv_moe_nvfp4_prefill.cu", m_cu)
        self.assertIn("EXTENSA_OPS_MXFP4_MOE=1", m_defs)
        self.assertIn("EXTENSA_OPS_Q6_B32=1", m_defs)

        both_cxx, both_cu, both_defs = configure.resolve_model_sources(["qwen4_moe", "mistral5"])
        self.assertEqual(len(both_cxx), len(set(both_cxx)))
        self.assertEqual(len(both_cu), len(set(both_cu)))
        self.assertEqual(len(both_defs), len(set(both_defs)))
        self.assertIn("src/ops/gemv_moe_nvfp4_decode.cu", both_cu)
        self.assertIn("src/ops/gemv_moe_mxfp4.cu", both_cu)
        self.assertIn("EXTENSA_OPS_NVFP4_MOE=1", both_defs)
        self.assertIn("EXTENSA_OPS_MXFP4_MOE=1", both_defs)


if __name__ == "__main__":
    unittest.main()
