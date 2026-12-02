import csv
from decimal import Decimal
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
DECL = "Dimension1,3,3,3,4\nData Name,V,I,Status,Aux\nData Unit,mV,uA,,\n"
ROWS = ("Data Value,-20,2,Valid,a\nData Value,0,0,Valid,b\n"
        "Data Value,20,-2,Valid,c\nData Value,,,,d\n")
STRICT = ["--require-complete-iv", "--require-declared-extent",
          "--status", "Status", "--allow-status-token", "Valid"]


class CompleteIVTest(unittest.TestCase):
    def invoke(self, root, rows=ROWS, opts=STRICT):
        source, out = Path(root) / "input.txt", Path(root) / "out.csv"
        source.write_text(DECL + rows, encoding="utf-16")
        args = [sys.executable, str(TOOL), str(source), str(out), "--delimiter", "comma",
                "--voltage", "V", "--current", "I", *opts]
        return subprocess.run(args, capture_output=True, timeout=10), out

    def test_exact_zero_is_observed_and_auxiliary_tail_is_excluded(self):
        with tempfile.TemporaryDirectory() as root:
            result, out = self.invoke(root)
            self.assertEqual(result.returncode, 0, result.stderr)
            with out.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(tuple(Decimal(rows[1][k]) for k in ("voltage_V", "current_A")), (0, 0))

    def test_admitted_status_does_not_make_missing_measurements_complete(self):
        for values, role in ((",0", "voltage"), ("0, ", "current")):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as root:
                rows = ROWS.replace("0,0,Valid,b", values + ",Valid,b")
                result, out = self.invoke(root, rows)
                self.assertEqual((result.returncode, result.stdout), (2, b""))
                self.assertIn(f"line 5: missing measured {role}".encode(), result.stderr)
                self.assertFalse(out.exists())

    def test_default_preserves_missing_values_and_gate_requires_declared_extent(self):
        rows = ROWS.replace("0,0,Valid,b", "0,,Valid,b")
        with tempfile.TemporaryDirectory() as root:
            result, out = self.invoke(root, rows, opts=STRICT[1:])
            self.assertEqual(result.returncode, 0, result.stderr)
            with out.open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream))[1]["current_A"], "")
        with tempfile.TemporaryDirectory() as root:
            result, out = self.invoke(root, rows, opts=STRICT[:1])
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"requires --require-declared-extent", result.stderr)
            self.assertFalse(out.exists())
