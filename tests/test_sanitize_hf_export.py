import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/sanitize_hf_export.py"


class ExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def scan(self, *args):
        return subprocess.run([sys.executable, SCRIPT, self.root, *args], capture_output=True, text=True)

    def test_clean_base_only(self):
        config = self.root / "adapter_config.json"
        config.write_text('{"base_model_name_or_path":"/home/fixture-user/models/base","r":8}')
        result = self.scan()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("fixture-user", result.stderr)
        self.assertIn("/home/", config.read_text())
        readme = self.root / "README.md"
        readme.write_text("trained on build-node-01.internal")
        self.assertNotEqual(self.scan("--clean").returncode, 0)
        self.assertEqual(json.loads(config.read_text()), {"base_model_name_or_path": "Qwen/Qwen4-35B-A3B", "r": 8})
        readme.write_text("public")
        self.assertEqual(self.scan().returncode, 0)

    def test_nested_leaks(self):
        folder = self.root / "nested"
        folder.mkdir()
        for name, value in (("a.json", r'{"path":"\/Users\/example"}'), ("a.txt", "a@example.org"),
                            ("README.md", "hf_" + "x" * 32), ("a.txt", "s1234567"),
                            ("a.txt", "build-node-02.local")):
            with self.subTest(value=value[:2]):
                path = folder / name
                path.write_text(value)
                result = self.scan()
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn(value, result.stderr)
                path.unlink()

    def test_only_read_safetensors_header(self):
        path = self.root / "adapter.safetensors"
        for note, code in (("public", 0), ("/home/fixture-user/checkpoint", 1)):
            header = json.dumps({"__metadata__": {"note": note}}).encode()
            path.write_bytes(len(header).to_bytes(8, "little") + header + b"/home/ignored\xff")
            self.assertEqual(self.scan("--clean").returncode, code)
        path.write_bytes((100).to_bytes(8, "little") + b"{}")
        self.assertNotEqual(self.scan().returncode, 0)
