"""The installed wrapper uses its declared standard-library feature runner."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mlworkflow.components import RESOURCE_ROOT


EXTRACTOR = RESOURCE_ROOT / "semiconductor/examples/measurement-to-features"
SOURCE = Path(__file__).resolve().parents[1] / "src"
EXPECTED = {
    "features.csv", "feature_schema.json", "iv_readpoints.json",
    "resistance_input.csv", "rram_windows.json", "provenance.json",
}


class WorkflowFeatureIsolationTests(unittest.TestCase):
    def test_feature_export_is_unchanged_by_caller_pythonpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "other-scientific-project"
            project.mkdir()
            # No special loader or side effects: this independent project
            # simply owns an ordinary module collision.
            (project / "fractions.py").write_text("# Project domain module.\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1")
            fixture = subprocess.run([
                sys.executable, "-B", "-E", "-S", str(EXTRACTOR / "generate_synthetic.py"),
                "--output-dir", "measurements",
            ], cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(fixture.returncode, 0, fixture.stderr)
            for unit in ("device", "device-condition"):
                exports = []
                replies = []
                for context, caller in (
                    ("clean", str(SOURCE)),
                    ("ambient", str(SOURCE) + os.pathsep + str(project)),
                ):
                    output = f"{context}-{unit}"
                    result = subprocess.run([
                        sys.executable, "-S", "-m", "mlworkflow", "features",
                        "--input-dir", "measurements", "--output-dir", output,
                        "--max-bracket-span-V", "0.11", "--feature-row-unit", unit,
                        "--accept-measurement-assumptions",
                    ], cwd=root, env=dict(env, PYTHONPATH=caller),
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    replies.append(result.stdout)
                    names = {p.name for p in (root / output).iterdir()}
                    self.assertEqual(names, EXPECTED)
                    exports.append({name: (root / output / name).read_bytes() for name in names})
                self.assertEqual(replies[0], replies[1])
                self.assertEqual(exports[0], exports[1])
                self.assertTrue(json.loads(exports[0]["provenance.json"]))
            self.assertEqual(list(project.glob("__pycache__/*")), [])

    def test_wrapper_rejects_abbreviated_opt_in_and_duplicate_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = dict(os.environ, PYTHONPATH=str(SOURCE), PYTHONDONTWRITEBYTECODE="1")
            entry = [sys.executable, "-S", "-m", "mlworkflow", "features"]
            fixture = subprocess.run([
                sys.executable, "-B", "-E", "-S", str(EXTRACTOR / "generate_synthetic.py"),
                "--output-dir", "measurements",
            ], cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(fixture.returncode, 0, fixture.stderr)
            options = ["--input-dir=measurements", "--output-dir=primary-private",
                       "--max-bracket-span-V=0.11"]
            for tail, reason in [
                (["--accept-measurement-assumpt"], "invalid workflow arguments"),
                (["--output-dir=override-private", "--accept-measurement-assumptions"],
                 "option --output-dir must be supplied at most once"),
            ]:
                with self.subTest(tail=tail):
                    result = subprocess.run([*entry, *options, *tail], cwd=root, env=env,
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(reason, result.stderr)
                    self.assertIn("clotho features --help", result.stderr)
                    for value in ("primary-private", "override-private", "measurements"):
                        self.assertNotIn(value, result.stderr)
                    self.assertFalse((root / "primary-private").exists())
                    self.assertFalse((root / "override-private").exists())
            result = subprocess.run([*entry, *options, "--accept-measurement-assumptions"],
                                    cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({p.name for p in (root / "primary-private").iterdir()}, EXPECTED)
