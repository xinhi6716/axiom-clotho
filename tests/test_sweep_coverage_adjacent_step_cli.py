import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"


class AdjacentStep(unittest.TestCase):
    def invoke(self, rows, maximum=None):
        with TemporaryDirectory() as d:
            p, s = Path(d) / "plan.csv", Path(d) / "samples.csv"
            p.write_text("sub_sweep_id,expected_points,termination\ns,999999999,truncated\n")
            s.write_text("sub_sweep_id,ordinal,current_status,current_A\n" + "\n".join(rows) + "\n")
            cmd = [sys.executable, str(TOOL), str(p), str(s)]
            if maximum is not None:
                cmd.append("--max-adjacent-current-step-a=" + maximum)
            return subprocess.run(cmd, capture_output=True, text=True, timeout=10)

    def test_exact_step_and_earliest_tie_order(self):
        rows = ["s,9,observed,1", "s,8,observed,2", "s,4,observed,1", "s,3,observed,0",
                "s,5,invalid,10", "s,999999999,observed,99"]
        for seq in [rows, rows[::-1]]:
            r = self.invoke(seq, "1")
            self.assertEqual(r.returncode, 0, r.stderr)
            o = json.loads(r.stdout)
            self.assertFalse(o["all_sub_sweeps_eligible"])
            self.assertEqual(o["sub_sweeps"][0]["adjacent_current_step_gate"],
                             {"qualified_pairs": 2, "largest_absolute_step_A": "1",
                              "largest_signed_step_A": "1", "earliest_peak_ordinals": [3, 4], "met": True})
        rows[2] = "s,4,observed,1.00000000000000000000000000000000001"
        self.assertEqual(self.invoke(rows, "1").returncode, 1)

    def test_no_pair_is_not_a_pass_and_default_unchanged(self):
        rows = ["s,1,observed,1", "s,2,unknown,0", "s,3,observed,3"]
        r = self.invoke(rows, "0")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(json.loads(r.stdout)["sub_sweeps"][0]["adjacent_current_step_gate"],
                         {"qualified_pairs": 0, "largest_absolute_step_A": None,
                          "largest_signed_step_A": None, "earliest_peak_ordinals": None, "met": False})
        default = self.invoke(rows)
        self.assertEqual(default.returncode, 0)
        self.assertNotIn("adjacent_current_step_gate", json.loads(default.stdout)["sub_sweeps"][0])
        self.assertEqual(self.invoke(rows, "-1").returncode, 2)
        self.assertEqual(self.invoke(["s,1,observed,1e999999999"], "1").returncode, 2)
