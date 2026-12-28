"""Run from the project root with python -m unittest enwik9.test_codec."""
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from enwik9.fit import fit


class CodecTest(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            codec = Path(tmp) / "raq"
            params = Path(tmp) / "model"
            subprocess.run(["g++", "-std=c++17", "-O3", "enwik9/raq.cpp",
                            "-o", codec], check=True)
            data = (b"<page>[[RAQ]]</page>\n" * 512 + bytes(range(256))
                    + random.Random(12).randbytes(8192))
            params.write_bytes(b"".join(fit(data)))

            def run(args, raw, ok=True):
                result = subprocess.run([codec, *args], input=raw, capture_output=True)
                self.assertEqual(result.returncode == 0, ok, result.stderr)
                return result.stdout

            for mode in (["baseline"], ["c", params]):
                for raw in (b"", b"\xff", data):
                    packed = run(mode, raw)
                    self.assertEqual(run(["d"], packed), raw)
            self.assertEqual(packed, run(["c", params], data))
            params.unlink()
            self.assertEqual(run(["d"], packed), data)
            for broken in (packed[:-1], packed + b"x", packed[:30],
                           packed[:8] + bytes([packed[8] ^ 1]) + packed[9:]):
                self.assertEqual(run(["d"], broken, False), b"")
