"""Offline release installation with simulated hardware and real tar/SHA-256."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

INSTALL = Path(__file__).resolve().parents[1] / "install.sh"


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux installer")
class InstallTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binary = self.root / ".local/bin/extensa"
        for name, body in {
            "uname": "echo Linux x86_64",
            "getconf": "echo glibc 2.39",
            "nvidia-smi": 'echo "Fixture, $CAP, 24576, $DRIVER.00"',
            "df": "echo header; echo disk 0 0 100000000",
            "awk": 'case "$2" in /proc/cpuinfo) echo flags avx2 fma f16c;; '
                   '/proc/meminfo) echo 32000000;; *) exec /usr/bin/awk "$@";; esac',
            "curl": 'url=${!#}; out=; while (( $# )); do [[ $1 == -o ]] && out=$2; shift; done; '
                    'case $url in '
                    '*/api/models/*) echo \'{"siblings":[{"rfilename":".gitattributes"},'
                    '{"rfilename":"config.json"},{"rfilename":"sub/model.safetensors"}]}\';; '
                    '*/resolve/main/*) echo weights > "$out"; echo "$url" >> "$HOME/curl_weights";; '
                    '*) cp "$HOME/${url##*/}" "${out:-.}";; esac',
            "hf": 'touch "$HOME/downloaded"',
        }.items():
            stub = self.root / name
            stub.write_text("#!/bin/bash\n" + body + "\n")
            stub.chmod(0o755)

    def install(self, cap, driver, arch, corrupt=False, args=(), no_hf=False):
        package = f"extensa-linux-x86_64-sm_{arch}"
        exe = self.root / "fixture"
        exe.write_text(f"#!/bin/sh\necho {arch}\n")
        exe.chmod(0o755)
        archive = self.root / f"{package}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(exe, arcname=f"{package}/extensa")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        archive.with_suffix(".gz.sha256").write_text(f"{digest}  {archive.name}\n")
        if corrupt:
            archive.write_bytes(b"corrupt")
        if no_hf:
            (self.root / "hf").unlink(missing_ok=True)
        return subprocess.run(["bash", INSTALL, *args], text=True, capture_output=True, env={
            "HOME": str(self.root), "PATH": f"{self.root}:/usr/bin:/bin",
            "CAP": cap, "DRIVER": driver, "EXTENSA_TAG": "fixture",
        })

    def test_fetch_only(self):
        for name in ("base", "lora", "dflash2-b8"):
            result = self.install("", "", "89", args=("--fetch", name))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((self.root / ".local/share/extensa" / name / "config.json").exists())
        self.assertFalse(self.binary.exists())
        self.assertFalse((self.root / "downloaded").exists())
        # Placeholder owner/* check must be case-insensitive without Bash 4+ ${var,,}.
        bad = subprocess.run(["bash", INSTALL, "--fetch", "base"], text=True, capture_output=True, env={
            "HOME": str(self.root), "PATH": f"{self.root}:/usr/bin:/bin",
            "EXTENSA_BASE_REPO": "OWNER/placeholder-model",
        })
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("placeholder", bad.stderr)

    def test_select_and_verify(self):
        for cap, driver, arch in (("8.6", "570", "86"), ("8.9", "570", "89"), ("12.0", "580", "120a")):
            with self.subTest(cap=cap):
                result = self.install(cap, driver, arch)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"sm_{arch}.tar.gz: OK", result.stdout)
                self.assertEqual(self.binary.read_bytes(), (self.root / "fixture").read_bytes())

    def test_bad_checksum_stops_before_download_and_replacement(self):
        self.binary.parent.mkdir(parents=True)
        self.binary.write_text("existing")
        result = self.install("8.6", "570", "86", corrupt=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)
        self.assertFalse((self.root / "downloaded").exists())
        self.assertEqual(self.binary.read_text(), "existing")

    def test_binary_only_skips_weights(self):
        result = self.install("12.0", "580", "120a", args=("--binary-only",), no_hf=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("binary only", result.stdout)
        self.assertEqual(self.binary.read_bytes(), (self.root / "fixture").read_bytes())
        self.assertFalse((self.root / "downloaded").exists())
        self.assertFalse((self.root / "curl_weights").exists())

    def test_curl_fallback_without_hf(self):
        result = self.install("12.0", "580", "120a", no_hf=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("downloading weights with curl", result.stdout)
        base = self.root / ".local/share/extensa/base"
        self.assertTrue((base / "config.json").is_file())
        self.assertTrue((base / "sub/model.safetensors").is_file())
        self.assertFalse((base / ".gitattributes").exists())
        fetched = (self.root / "curl_weights").read_text()
        self.assertIn("/resolve/main/config.json", fetched)
        self.assertEqual(self.binary.read_bytes(), (self.root / "fixture").read_bytes())
