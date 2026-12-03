import json
from pathlib import Path
import subprocess
import sys
import unittest

from tools.audit_paired_current_slew_dwell import audit, policy_sha256

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_current_slew_dwell.py"


def make(a=((0, 0), (2, 0)), b=((0, 0), (2, 0)), h="1/2", caps=(1, 1), gap=2):
    return dict(time_basis="EXTERNALLY_ESTABLISHED_COMMON_CLOCK", window_s=[0, 2],
                threshold_a=h, slope_caps_a_per_s=list(caps),
                arm_a=dict(samples=list(map(list, a)), max_adjacent_gap_s=gap),
                arm_b=dict(samples=list(map(list, b)), max_adjacent_gap_s=gap))


def run(item):
    return audit(item, expected_policy_sha256=policy_sha256(item["threshold_a"],
                                                          item["slope_caps_a_per_s"]))


class SlewDwell(unittest.TestCase):
    def test_identical_chords_do_not_imply_equal_exposure(self):
        r = run(make())
        self.assertEqual(r["arms"]["arm_a"]["strict_above_duration_bounds_s"], ["0", "1"])
        self.assertEqual(r["b_minus_a_strict_above_bounds_s"], ["-1", "1"])

    def test_unequal_sampling_with_exact_common_boundary(self):
        r = run(make(a=((0, 0), (1, 1), (2, 0))))
        self.assertEqual(r["arms"]["arm_a"]["strict_above_duration_bounds_s"], ["1", "1"])
        self.assertEqual(r["b_minus_a_strict_above_bounds_s"], ["-1", "0"])

    def test_signed_and_strict(self):
        r = run(make(b=((0, 1), (2, 1)), a=((0, -2), (2, -2)), caps=(0, 0), h=1))
        self.assertEqual(r["b_minus_a_strict_above_bounds_s"], ["0", "0"])
        self.assertEqual(run(make(b=((0, 1), (2, 1)), caps=(0, 0), h=0))
                         ["b_minus_a_strict_above_bounds_s"], ["2", "2"])
        # A tent touching threshold at one instant has zero strict dwell.
        self.assertEqual(run(make(h=1))["b_minus_a_strict_above_bounds_s"], ["0", "0"])

    def test_hold_preserves_original_gap_and_contradictions(self):
        r = run(make(gap=1))
        self.assertIsNone(r["b_minus_a_strict_above_bounds_s"])
        self.assertEqual(r["arms"]["arm_a"]["status"], "HOLD_ORIGINAL_ADJACENCY_GAP")
        self.assertEqual(run(make(a=((-1, 0), (2, 0))))["arms"]["arm_a"]["status"],
                         "HOLD_MISSING_EXACT_WINDOW_ANCHOR")
        self.assertEqual(run(make(a=((0, 0), (2, 3))))["arms"]["arm_a"]["status"],
                         "HOLD_ANCHORS_CONTRADICT_SLEW_CAP")

    def test_cli_and_pinning(self):
        item = make()
        key = policy_sha256("0.5", ["1", "1"])
        p = subprocess.run([sys.executable, str(FILE), "--expected-policy-sha256", key],
                           input=json.dumps(item), text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), run(item))
        item["threshold_a"] = "1"
        p = subprocess.run(p.args, input=json.dumps(item), text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("SHA-256", p.stderr)
        self.assertEqual(p.stdout, "")


if __name__ == "__main__":
    unittest.main()
