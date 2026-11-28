"""Prediction bundle consistency is reachable in a lean installed environment."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench.verification import _SAFE_OPEN_SUPPORTED
from test_prediction_schema import manifest, write_bundle


@unittest.skipUnless(_SAFE_OPEN_SUPPORTED, "Requires POSIX no-follow file checks")
class LightweightPredictionValidationCliTests(unittest.TestCase):
    def test_same_saved_contract_runs_without_numerical_dependencies(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ, PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "invented bundle"
            bundle.mkdir()
            for route in (("groupbench",), ("mlworkflow", "tabular")):
                def invoke(*, no_site):
                    return subprocess.run([sys.executable, *(["-S"] if no_site else []), "-m", *route,
                                           "validate-prediction-bundle", bundle.name],
                                          cwd=root, env=env, capture_output=True, timeout=15)
                for declared, expected in (("1.0", 0), ("1.1", 0), ("1.2", 0)):
                    with self.subTest(route=route, schema=declared):
                        write_bundle(bundle, manifest(declared))
                        before = {p.name: p.read_bytes() for p in bundle.iterdir()}
                        full = invoke(no_site=False)
                        lean = invoke(no_site=True)
                        self.assertEqual((full.returncode, full.stderr), (expected, b""))
                        self.assertEqual((lean.returncode, lean.stdout, lean.stderr),
                                         (full.returncode, full.stdout, full.stderr))
                        self.assertIn(b"Prediction contract", lean.stdout)
                        self.assertIn(b"not scientific correctness", lean.stdout)
                        self.assertEqual({p.name: p.read_bytes() for p in bundle.iterdir()}, before)
                write_bundle(bundle, manifest(), csv=b"row_position,prediction\n0,1\n0,2\n")
                before = {p.name: p.read_bytes() for p in bundle.iterdir()}
                full = invoke(no_site=False)
                lean = invoke(no_site=True)
                self.assertEqual((full.returncode, full.stdout), (2, b""))
                self.assertTrue(full.stderr.startswith(b"groupbench: "))
                self.assertEqual((lean.returncode, lean.stdout, lean.stderr),
                                 (full.returncode, full.stdout, full.stderr))
                self.assertEqual({p.name: p.read_bytes() for p in bundle.iterdir()}, before)
