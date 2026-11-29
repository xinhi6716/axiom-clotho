"""Write-capable calculator commands require full long option names."""

import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from groupbench import cli
from mlworkflow.cli import main as workflow_main


class ExactRegressionOptionTests(unittest.TestCase):
    def test_prefixes_are_rejected_before_dependency_loading_or_io(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            keep = root / "predictions.csv"
            keep.write_bytes(b"existing predictions")
            common = ["--target", "response", "--group", "lot", "--out", str(root)]
            orders = (
                ["demo", "--out", str(root), "--over"],
                ["run", str(root / "missing.csv"), *common, "--over"],
                ["predict", str(root / "missing.csv"), str(root / "incoming.csv"), *common, "--over"],
                ["fixture", "--std"],
                ["fixture", "--stdout", "--rows-per-g", "3"],
            )
            for entry, prefix in ((cli.main, []), (workflow_main, ["tabular"])):
                for order in orders:
                    with self.subTest(entry=entry.__module__, command=order[0], option=order[-1]), \
                         patch.object(cli, "_load_dependencies") as load, \
                         redirect_stderr(io.StringIO()) as error, redirect_stdout(io.StringIO()) as output:
                        with self.assertRaises(SystemExit) as exited:
                            entry([*prefix, *order])
                        self.assertEqual(exited.exception.code, 2)
                        self.assertEqual(output.getvalue(), "")
                        self.assertIn("error:", error.getvalue())
                        load.assert_not_called()
            self.assertEqual(keep.read_bytes(), b"existing predictions")
            self.assertEqual(list(root.iterdir()), [keep])

    def test_explicit_overwrite_still_reaches_output_preflight(self):
        with tempfile.TemporaryDirectory() as work:
            out = Path(work)
            (out / "checksums.json").mkdir()
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(cli.main(["demo", "--out", str(out), "--overwrite"]), 2)
            self.assertIn("checksums.json", error.getvalue())
            self.assertIn("directory", error.getvalue())
