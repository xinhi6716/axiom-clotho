import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
DECL = "Dimension1,3,3,3,4\nData Name,V,I,Status,Aux\nData Unit,V,uA,,\n"
ROWS = ("Data Value,0,1,Valid,a\nData Value,,,,b\n"
        "Data Value,.2,-1,Settled,c\nData Value,,,,d\n")
ALLOW = ["--allow-status-token", "Valid", "--allow-status-token", "Settled"]
STRICT = ["--status", "Status", "--require-declared-extent"]


class StatusGateTest(unittest.TestCase):
    def invoke(self, root, *, rows=ROWS, decl=DECL, opts=STRICT + ALLOW):
        source, out = Path(root) / "source.txt", Path(root) / "out.csv"
        source.write_text(decl + rows, encoding="utf-16")
        argv = [sys.executable, str(TOOL), str(source), str(out),
                "--delimiter", "comma", "--voltage", "V", "--current", "I", *opts]
        return subprocess.run(argv, capture_output=True, timeout=10), out

    def test_admitted_status_does_not_invent_measurement_or_read_auxiliary_tail(self):
        with tempfile.TemporaryDirectory() as root:
            r, out = self.invoke(root, rows=ROWS.replace(",,,,b", ",,,Valid,b"))
            self.assertEqual(r.returncode, 0, r.stderr)
            with out.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]["voltage_V"], "")
            self.assertEqual(rows[1]["current_A"], "")
            self.assertEqual([row["status_raw"] for row in rows], ["Valid", "Valid", "Settled"])

    def test_missing_or_unapproved_status_is_fatal_and_value_not_echoed(self):
        for rows, message in ((ROWS, b"missing"),
                              (ROWS.replace(",,,,b", ",,,PossibleCompliance,b"), b"not approved"),
                              (ROWS.replace(",,,,b", ",,,valid,b"), b"not approved"),
                              (ROWS.replace(",,,,b", ",,,Valid ,b"), b"not approved")):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as root:
                r, out = self.invoke(root, rows=rows)
                self.assertEqual((r.returncode, r.stdout), (2, b""))
                self.assertIn(b"line 5: required status token", r.stderr)
                self.assertIn(message, r.stderr)
                self.assertNotIn(b"PossibleCompliance", r.stderr)
                self.assertFalse(out.exists())

    def test_gate_requires_nonblank_tokens_and_aligned_declarations(self):
        for decl, opts, rows, message in (
            (DECL, ALLOW, ROWS, b"requires --status and --require-declared-extent"),
            (DECL, ["--status", "Status", *ALLOW], ROWS, b"requires --status and --require-declared-extent"),
            (DECL, [*STRICT, "--allow-status-token", " "], ROWS, b"requires nonblank"),
            (DECL.replace("3,3,3,4", "3,3,2,4"), STRICT + ALLOW, ROWS.replace(",Settled,c", ",,c"),
             b"declares Dimension1 2"),
        ):
            with self.subTest(opts=opts), tempfile.TemporaryDirectory() as root:
                r, out = self.invoke(root, decl=decl, opts=opts, rows=rows)
                self.assertEqual(r.returncode, 2)
                self.assertIn(message, r.stderr)
                self.assertFalse(out.exists())

    def test_existing_status_passthrough_allows_blank_without_gate(self):
        with tempfile.TemporaryDirectory() as root:
            r, out = self.invoke(root, opts=STRICT)
            self.assertEqual(r.returncode, 0, r.stderr)
            with out.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["status_raw"], "")
