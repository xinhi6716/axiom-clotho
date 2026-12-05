from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.audit_curve_voltage_aliasing import audit


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_curve_voltage_aliasing.py"


def fixture(grid, v, i, direction="UP", cap="2"):
    return ({"branches": [{"branch": "a", "direction": direction,
                           "voltage_v": list(map(str, grid)), "max_gap_v": cap}]},
            {"branches": {"a": {"voltage_v": list(map(str, v)),
                                "current_a": [None if x is None else str(x) for x in i]}}})


def branch(*args, **kwargs):
    return audit(*fixture(*args, **kwargs))["branches"][0]


class VoltageAliasing(TestCase):
    def test_narrow_observed_peak_disappears_with_complete_coverage(self):
        r = branch([0, 1], [0, "0.49", "0.5", "0.51", 1], [0, 0, 8, 0, 0])
        self.assertEqual((r["status"], r["coverage_fraction"]), ("PASS", "1"))
        self.assertEqual(r["max_absolute_distortion_a"], "8")
        self.assertEqual(r["integrated_absolute_distortion_a_v"], "2/25")
        self.assertEqual(r["max_absolute_distortion_witness"],
                         {"voltage_v": "1/2", "raw_pwl_current_a": "8",
                          "reconstructed_current_a": "0", "raw_minus_reconstructed_a": "8"})

    def test_raw_scientific_aliases_match_exact_report_in_both_directions(self):
        decimal_v = ["0", "0.5", "1"]
        decimal_i = ["0", "-0.000000002", "0"]
        scientific_v = ["0e0", "5E-1", "1.00e+00"]
        scientific_i = ["0E+0", "-2e-09", "0e0"]
        for direction in ("UP", "DOWN"):
            order = slice(None, None, 1 if direction == "UP" else -1)
            grid = ["0", "1"][order]
            expected = branch(grid, decimal_v[order], decimal_i[order], direction)
            actual = branch(grid, scientific_v[order], scientific_i[order], direction)
            self.assertEqual(actual, expected)
            self.assertEqual(actual["status"], "PASS")
            self.assertEqual(actual["max_absolute_distortion_a"], "1/500000000")
            self.assertEqual(actual["integrated_absolute_distortion_a_v"], "1/1000000000")
            self.assertEqual(actual["max_absolute_distortion_witness"]["raw_minus_reconstructed_a"],
                             "-1/500000000")

    def test_frozen_grid_and_gap_still_require_plain_decimals(self):
        for grid, cap in ((["0", "1e0"], "2"), (["0", "1"], "2e0")):
            with self.assertRaisesRegex(ValueError, "bounded decimal"):
                branch(grid, ["0e0", "1e0", "2e0"], ["0e0", "1e0", "0e0"], cap=cap)

    def test_missing_nodes_do_not_make_a_measured_endpoint_bridge(self):
        r = branch([0, 4], [0, 1, 2, 3, 4], [0, 2, None, 1, 0])
        self.assertEqual((r["reason"], r["raw_eligible_width_v"], r["reconstructed_width_v"]),
                         ("NO_RECONSTRUCTED_SUPPORT", "2", "0"))
        self.assertIsNone(r["max_absolute_distortion_a"])
        self.assertEqual(r["grid_edges_refused"]["NO_CONTINUOUS_RAW_SUPPORT"], 1)

    def test_partial_never_extrapolates_and_raw_gap_caps_only_raw_edges(self):
        r = branch([-1, 0, 2, 5], [0, 1, 2, 3, 4], [0, 0, 0, 0, 0], cap="1")
        self.assertEqual((r["status"], r["coverage_fraction"], r["average_absolute_distortion_a"]),
                         ("HOLD", "1/2", "0"))
        self.assertEqual(r["grid_edges_refused"]["UNSUPPORTED_GRID_ENDPOINT"], 2)
        dropped = branch([0, 4], [0, 1, 3, 4], [0, 1, 1, 0], cap="1")
        self.assertEqual(dropped["reason"], "NO_RECONSTRUCTED_SUPPORT")

    def test_linear_grid_on_fractional_descending_branch_reconstructs(self):
        r = branch([3, "1.4", 0], [3, 2, 0], [-1, 0, 2], direction="DOWN")
        self.assertEqual((r["status"], r["integrated_absolute_distortion_a_v"]), ("PASS", "0"))
        self.assertEqual(r["max_absolute_distortion_witness"]["voltage_v"], "3")
        with self.assertRaisesRegex(ValueError, "order"):
            branch([0, 3], [3, 2, 0], [-1, 0, 2], direction="DOWN")

    def test_independent_piecewise_midpoint_oracle(self):
        for y1, y2, top, reverse in product(range(-2, 3), range(-2, 3), range(-2, 3), (False, True)):
            residuals = [Fraction(0), y1 - Fraction(top, 3), y2 - Fraction(2*top, 3), Fraction(0)]
            expected = 0
            for a, b in zip(residuals, residuals[1:]):
                cuts = [0, 1] if a*b >= 0 else [0, a/(a-b), 1]
                expected += sum((r-l) * abs(a + (b-a)*(l+r)/2) for l, r in zip(cuts, cuts[1:]))
            v, i, grid = [0, 1, 2, 3], [0, y1, y2, top], [0, 3]
            if reverse:
                v, i, grid = v[::-1], i[::-1], grid[::-1]
            r = branch(grid, v, i, direction="DOWN" if reverse else "UP")
            self.assertEqual(r["integrated_absolute_distortion_a_v"], str(expected))
            self.assertEqual(r["max_absolute_distortion_a"], str(max(map(abs, residuals))))

    def test_pinned_cli_and_no_raw_support(self):
        plan, trace = fixture([0, 2], ["0e0", "1e0", "2e0"], ["0e0", "1e0", "0e0"])
        with TemporaryDirectory() as tmp:
            pp, tp = Path(tmp, "p.json"), Path(tmp, "t.json")
            pp.write_text(json.dumps(plan))
            tp.write_text(json.dumps(trace))
            cmd = [sys.executable, str(TOOL), str(pp), str(tp), "--expected-plan-sha256",
                   sha256(pp.read_bytes()).hexdigest(), "--expected-trace-sha256",
                   sha256(tp.read_bytes()).hexdigest()]
            ok = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout)
            tp.write_text(json.dumps({"branches": {"a": None}}))
            bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("SHA-256 mismatch", bad.stdout)
            cmd[-1] = sha256(tp.read_bytes()).hexdigest()
            hold = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(hold.returncode, 2)
            self.assertEqual(json.loads(hold.stdout)["branches"][0]["reason"],
                             "NO_ELIGIBLE_RAW_SEGMENTS")
