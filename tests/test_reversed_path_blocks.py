"""Exercise comparison of two reversal blocks without averaging away conflicts."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_reversed_path_blocks.py"
HEADER = "time_s,path,current_a,voltage_v\n"
A = HEADER + "0,A,1e-5,.095\n1,B,1e-5,.1003\n2,B,1e-5,.1006\n4,A,1e-5,.0962\n"
B = HEADER + "5,B,.00001,.100\n6,A,1e-5,.0953\n7,A,1e-5,.0956\n9,B,1e-5,.1012\n"
SHIFTED = B.replace(".0953", ".1053").replace(".0956", ".1056")


class ReverseBlocksTest(unittest.TestCase):
    def cli(self, a=A, b=B, bound="0"):
        with TemporaryDirectory() as d:
            a_file, b_file = Path(d)/"a.csv", Path(d)/"b.csv"
            a_file.write_text(a)
            b_file.write_text(b)
            return subprocess.run([sys.executable, str(TOOL), str(a_file), str(b_file),
                                   "--voltage-error-bound-v", bound],
                                  capture_output=True, text=True, timeout=10)

    def test_order_matches_same_canonical_contrast(self):
        r = self.cli()
        self.assertEqual(r.returncode, 0, r.stderr)
        v = json.loads(r.stdout)
        self.assertEqual(v["common_contrast_interval_v"], ["-1/200", "-1/200"])
        self.assertEqual(v["between_blocks_gap_s"], "1")
        self.assertEqual(v["first_minus_second_interval_v"], ["0", "0"])

    def test_conflict_not_averaged_away_and_touch_is_inclusive(self):
        r = self.cli(b=SHIFTED, bound=".002499999999999999999")
        self.assertEqual(r.returncode, 1, r.stderr)
        v = json.loads(r.stdout)
        self.assertIsNone(v["common_contrast_interval_v"])
        self.assertLess(float(v["first_minus_second_interval_v"][1].split("/")[0]), 0)
        r = self.cli(b=SHIFTED, bound=".0025")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["common_contrast_interval_v"], ["0", "0"])

    def test_blocks_must_not_overlap_or_reuse_order_or_current(self):
        cases = [(B, A), (A, B.replace("5,B,", "4,B,")),
                 (A, B.replace("5,B,", "3,B,")),
                 (A, B.replace("B,", "X,").replace("A,", "B,").replace("X,", "A,")),
                 (A, B.replace("1e-5", "2e-5").replace(".00001", ".00002"))]
        for a, b in cases:
            r = self.cli(a, b)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertEqual(r.stdout, "")
