"""Architecture detection without a GPU or driver."""
import subprocess
import unittest
from unittest.mock import mock_open, patch

import configure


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
    def test_windows_stack_reserve(self, _rev, _pcre2):
        args = type("Args", (), {
            "pcre2_dir": "C:\\pcre2",
            "pcre2_static": False,
            "static": False,
            "cuda_path": "C:\\CUDA\\v12.8",
            "cuda_arch": "89",
            "debug": False,
            "out": "build.ninja",
        })()
        lines, _ = configure.generate_windows_ninja(args, ["qwen4_moe"], [], [], [])
        ldflags = [line for line in lines if line.startswith("ldflags = ")]
        self.assertEqual(len(ldflags), 1)
        self.assertIn("/STACK:8388608", ldflags[0])
