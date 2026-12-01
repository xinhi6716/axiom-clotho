import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SOURCES = (
    ("normalize_iv_csv.py", "V,I\n1,2\n",
     ("--voltage-unit", "V", "--current-unit", "A")),
    ("normalize_easyexpert_iv.py", "Data Name,V,I\nData Unit,V,A\nData Value,1,2\n",
     ("--delimiter", "comma")),
)
INJECT_COPY = """
from pathlib import Path
import runpy
import shutil
import sys

mode, script, source, target, *options = sys.argv[1:]
original = shutil.copyfileobj
def controlled_copy(src, dst, *args, **kwargs):
    if mode == "write-failure":
        dst.write(src.read(8))
        dst.flush()
        raise OSError("simulated disk write failure")
    if mode == "competing-writer":
        if Path(target).exists():
            raise OSError("partial CSV visible during copy")
        Path(target).write_bytes(b'first writer won')
    original(src, dst, *args, **kwargs)

shutil.copyfileobj = controlled_copy
sys.path.insert(0, str(Path(script).parent))
sys.argv[:] = [script, source, target, *options]
runpy.run_path(script, run_name="__main__")
"""


class MeasurementAtomicPublishTests(unittest.TestCase):
    def check_normalizers(self):
        for tool, rows, flags in SOURCES:
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                source, output = directory / "source.txt", directory / "normalized.csv"
                source.write_text(rows, encoding="utf-8")
                yield tool, directory, source, output, (
                    str(TOOLS / tool), str(source), str(output), "--voltage", "V",
                    "--current", "I", *flags,
                )

    def test_late_write_error_never_publishes_truncated_csv(self):
        for tool, directory, source, output, cli in self.check_normalizers():
            with self.subTest(tool=tool):
                result = subprocess.run(
                    [sys.executable, "-c", INJECT_COPY, "write-failure", *cli],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(b"simulated disk write failure", result.stderr)
                self.assertEqual(list(directory.iterdir()), [source])

    def test_concurrent_destination_not_visible_early_or_replaced(self):
        for tool, directory, source, output, cli in self.check_normalizers():
            with self.subTest(tool=tool):
                result = subprocess.run(
                    [sys.executable, "-c", INJECT_COPY, "competing-writer", *cli],
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b"partial CSV visible", result.stderr)
                self.assertEqual(output.read_bytes(), b"first writer won")
                self.assertCountEqual(list(directory.iterdir()), [source, output])

    def test_success_exposes_complete_file_and_preserves_existing_destination(self):
        for tool, directory, source, output, cli in self.check_normalizers():
            with self.subTest(tool=tool):
                subprocess.run([sys.executable, *cli], check=True, capture_output=True)
                with output.open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(list(csv.reader(stream)), [
                        ["index", "voltage_V", "current_A"], ["0", "1", "2"],
                    ])
                before = output.read_bytes()
                source.write_text(source.read_text(encoding="utf-8").replace("1,2", "8,9"),
                                  encoding="utf-8")
                retry = subprocess.run([sys.executable, *cli], capture_output=True)
                self.assertEqual(retry.returncode, 2)
                self.assertEqual(output.read_bytes(), before)
                self.assertCountEqual(list(directory.iterdir()), [source, output])
