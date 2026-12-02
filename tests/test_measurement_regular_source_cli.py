import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


class MeasurementRegularSourceCliTests(unittest.TestCase):
    def commands(self, source, output):
        return (
            [sys.executable, str(TOOLS/"normalize_iv_csv.py"), str(source), str(output),
             "--voltage", "V", "--voltage-unit", "V", "--current", "I", "--current-unit", "A"],
            [sys.executable, str(TOOLS/"normalize_easyexpert_iv.py"), str(source), str(output),
             "--delimiter", "comma", "--voltage", "V", "--current", "I"],
            [sys.executable, str(TOOLS/"read_easyexpert_tagged.py"), str(source),
             "--delimiter", "comma"],
        )

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX special files required")
    def test_refuse_nonregular_input_without_producing_output_or_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fifo = root/"live.csv"
            os.mkfifo(fifo)
            out = root/"plot.csv"
            for source in (fifo, root, Path(os.devnull)):
                for cmd in self.commands(source, out):
                    with self.subTest(source=source, tool=Path(cmd[1]).name):
                        run = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
                        self.assertEqual(run.returncode, 2, run.stderr)
                        self.assertIn("measurement input must be a regular file", run.stderr)
                        self.assertEqual(run.stdout, "")
                        self.assertFalse(out.exists())

    def test_pinned_regular_file_and_available_symlink_remain_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b"V,I\r\n.25,2e-6\r\n"
            source = root/"raw.csv"
            source.write_bytes(raw)
            alias = root/"alias.csv"
            try:
                alias.symlink_to(source)
            except (OSError, NotImplementedError):
                shutil.copyfile(source, alias)
            for i, path in enumerate((source, alias)):
                out = root/f"plot{i}.csv"
                run = subprocess.run(
                    self.commands(path, out)[0]+["--source-sha256", hashlib.sha256(raw).hexdigest()],
                    capture_output=True, text=True, timeout=3)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(out.read_text(encoding="utf-8"),
                                 "index,voltage_V,current_A\n0,0.25,0.000002\n")
