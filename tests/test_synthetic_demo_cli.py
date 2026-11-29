"""The synthetic evaluator is separate from the fixture CSV writer."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench import cli


class SyntheticDemoCliTests(unittest.TestCase):
    def test_both_aliases_write_verified_evaluation_without_fixture_stream_option(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            environment = dict(os.environ,
                PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]),
                PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                with self.subTest(module=module):
                    def launch(*args):
                        return subprocess.run([sys.executable, "-m", module, *prefix, *args],
                                              cwd=root, env=environment, capture_output=True,
                                              text=True, timeout=30)
                    options = ("demo", "--groups", "4", "--rows-per-group", "2",
                               "--outer-splits", "2", "--inner-splits", "2", "--baselines", "dummy")
                    invalid = launch(*options, "--out", f"{module}-bad", "--stdout")
                    self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
                    self.assertIn("unrecognized arguments", invalid.stderr)
                    self.assertFalse((root / f"{module}-bad").exists())
                    result = launch(*options, "--out", module)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    self.assertIn("Offline report:", result.stdout)
                    checked = launch("verify", module)
                    self.assertEqual((checked.returncode, checked.stderr), (0, ""))
                    self.assertIn("Verified evaluation bundle", checked.stdout)
