"""Exercise synthetic fixture streaming through the real calculator aliases."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench import cli


class FixtureStdoutTests(unittest.TestCase):
    def test_stream_matches_file_and_creates_no_files(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            environment = dict(os.environ,
                PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]),
                PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            options = ("fixture", "--groups", "2", "--rows-per-group", "3", "--seed", "17")

            def launch(module, prefix, *args):
                return subprocess.run([sys.executable, "-m", module, *prefix, *options, *args],
                                      cwd=root, env=environment, capture_output=True, timeout=30)

            file_result = launch("groupbench", (), "--out", "-")
            self.assertEqual((file_result.returncode, file_result.stderr), (0, b""))
            path = root / "-"
            expected = path.read_bytes()
            self.assertEqual(len(expected.splitlines()), 7)
            self.assertNotEqual(file_result.stdout, expected)
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                with self.subTest(module=module):
                    stream = launch(module, prefix, "--stdout")
                    self.assertEqual((stream.returncode, stream.stdout, stream.stderr), (0, expected, b""))
                    conflict = launch(module, prefix, "--stdout", "--out", "created.csv")
                    self.assertEqual((conflict.returncode, conflict.stdout), (2, b""))
                    self.assertIn(b"not allowed with argument", conflict.stderr)
                    missing = launch(module, prefix)
                    self.assertEqual((missing.returncode, missing.stdout), (2, b""))
                    self.assertIn(b"one of the arguments", missing.stderr)
                    self.assertEqual(list(root.iterdir()), [path])
                    self.assertEqual(path.read_bytes(), expected)
