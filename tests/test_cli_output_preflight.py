"""Known impossible output paths must fail before any model work or writes."""

from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from groupbench.cli import _check_output_directory, main


class OutputDirectoryPreflightTests(unittest.TestCase):
    def test_regular_file_or_parent_file_rejected_before_fitting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / "existing-file"
            existing.write_text("KEEP", encoding="utf-8")
            for out in (existing, existing / "child", existing / "child" / "grandchild"):
                self.assert_commands_reject(out)
            self.assertEqual(existing.read_text(), "KEEP")
            self.assertEqual(list(root.iterdir()), [existing])

    def test_overwrite_rejects_directory_at_checksum_filename_before_input_or_fit(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "checksums.json").mkdir()
            existing = out / "predictions.csv"
            existing.write_bytes(b"KEEP")
            for mode in ("demo", "run", "predict"):
                with self.subTest(mode=mode):
                    command = [mode]
                    if mode != "demo":
                        command.append("not-read-training.csv")
                        if mode == "predict":
                            command.append("not-read-prediction.csv")
                        command += ["--target", "y", "--group", "lot"]
                    command += ["--out", str(out), "--overwrite"]
                    with patch("groupbench.cli.make_materials_fixture") as fixture, \
                         patch("groupbench.cli._read_training") as read, \
                         patch("groupbench.cli.benchmark") as benchmark, \
                         patch("groupbench.cli.fit_predict") as predict, \
                         redirect_stderr(io.StringIO()) as error, redirect_stdout(io.StringIO()):
                        self.assertEqual(main(command), 2)
                    for operation in (fixture, read, benchmark, predict):
                        operation.assert_not_called()
                    self.assertIn("checksums.json", error.getvalue())
                    self.assertIn("directory", error.getvalue())
            self.assertEqual(existing.read_bytes(), b"KEEP")
            self.assertEqual({p.name for p in out.iterdir()}, {"checksums.json", "predictions.csv"})

    def assert_commands_reject(self, out):
        for mode in ("demo", "run", "predict"):
            for overwrite in (False, True):
                with self.subTest(mode=mode, out=out.name, overwrite=overwrite):
                    command = [mode]
                    if mode != "demo":
                        command += ["not-read-training.csv"]
                        if mode == "predict":
                            command += ["not-read-prediction.csv"]
                        command += ["--target", "y", "--group", "lot"]
                    command += ["--out", str(out)]
                    if overwrite:
                        command.append("--overwrite")
                    with patch("groupbench.cli.benchmark") as benchmark, patch("groupbench.cli.fit_predict") as predict, patch("groupbench.cli._read_training") as read, patch("groupbench.cli.make_materials_fixture") as fixture, redirect_stderr(io.StringIO()) as error, redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(main(command), 2)
                    for operation in (benchmark, predict, read, fixture):
                        operation.assert_not_called()
                    self.assertIn("--out must name a directory", error.getvalue())
                    self.assertEqual(output.getvalue(), "")

    def test_duplicate_report_options_fail_before_reads_fits_or_replacements(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / "primary-private"
            original.mkdir()
            marker = original / "predictions.csv"
            marker.write_bytes(b"KEEP")
            second = root / "alternate-private"
            for mode, inputs in (
                ("demo", []),
                ("run", ["unused.csv", "--target", "y", "--group", "lot"]),
                ("predict", ["unused.csv", "new.csv", "--target", "y", "--group", "lot"]),
            ):
                options = [mode, *inputs, "--out", str(original), "--overwrite"]
                for option, duplicate in (("--out", f"--out={second}"), ("--overwrite", "--overwrite")):
                    with self.subTest(mode=mode, option=option), \
                         patch("groupbench.cli.make_materials_fixture") as fixture, \
                         patch("groupbench.cli._read_training") as read, \
                         patch("groupbench.cli.benchmark") as benchmark, \
                         patch("groupbench.cli.fit_predict") as predict, \
                         redirect_stderr(io.StringIO()) as error, \
                         redirect_stdout(io.StringIO()) as output:
                        with self.assertRaises(SystemExit) as thrown:
                            main([*options, duplicate])
                        self.assertEqual(thrown.exception.code, 2)
                        self.assertIn(f"{option} may only be supplied once", error.getvalue())
                        self.assertNotIn("private", error.getvalue())
                        self.assertEqual(output.getvalue(), "")
                        for operation in (fixture, read, benchmark, predict):
                            operation.assert_not_called()
                        self.assertFalse(second.exists())
                        self.assertEqual(marker.read_bytes(), b"KEEP")
                        self.assertEqual(list(original.iterdir()), [marker])

    def test_dangling_and_regular_file_links_rejected_before_model_work(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            existing = root / "file"
            existing.write_text("KEEP", encoding="utf-8")
            for name, target in (("dangling", root / "absent"), ("file-link", existing)):
                link = root / name
                try:
                    link.symlink_to(target)
                except (OSError, NotImplementedError):
                    self.skipTest("symlink creation unavailable")
                self.assert_commands_reject(link)
                self.assert_commands_reject(link / "child")
                self.assertTrue(link.is_symlink())
            self.assertEqual(existing.read_text(), "KEEP")
            self.assertFalse((root / "absent").exists())

    def test_existing_new_and_symlink_directories_allowed_without_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for path in (root, root / "new", root / "new" / "nested"):
                _check_output_directory(path)
            self.assertEqual(list(root.iterdir()), [])
            link = root / "dir-link"
            try:
                link.symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation unavailable")
            _check_output_directory(link)
            _check_output_directory(link / "new")
            self.assertFalse((root / "new").exists())


if __name__ == "__main__":
    unittest.main()
