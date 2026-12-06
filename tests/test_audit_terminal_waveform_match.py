import itertools
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_terminal_waveform_match import audit


def receipt(a=((0, -1), (2, 1)), b=((0, 0), (1, 0), (2, 0)), *,
            window=(0, 2), caps=(2, 1), tolerances=(1, 1)):
    return {
        "observed_a": [list(map(str, row)) for row in a],
        "observed_b": [list(map(str, row)) for row in b],
        "window_s": list(map(str, window)),
        "max_gap_a_s": str(caps[0]), "max_gap_b_s": str(caps[1]),
        "max_linf_v": str(tolerances[0]), "max_abs_integral_vs": str(tolerances[1]),
    }


class TerminalWaveformMatch(unittest.TestCase):
    def test_crossing_and_inclusive_tolerances(self):
        out = audit(receipt())
        self.assertTrue(out["match_accepted"])
        self.assertEqual(out["complete_window_metrics"], {
            "linf_v": "1", "abs_integral_vs": "1", "signed_integral_vs": "0",
            "strictly_above_linf_tolerance_s": "0",
        })
        tighter = audit(receipt(tolerances=("0.5", "1")))
        self.assertFalse(tighter["match_accepted"])
        self.assertEqual(tighter["complete_window_metrics"]["strictly_above_linf_tolerance_s"], "1")
        self.assertFalse(audit(receipt(tolerances=(1, "0.9")))["match_accepted"])

    def test_inserted_knots_one_arm_and_clipping(self):
        out = audit(receipt(a=((0, 0), (3, 3)), b=((0, 0), (2, 0), (3, 1)),
                            window=("0.5", "2.5"), caps=(3, 2), tolerances=(2, 3)))
        m = out["complete_window_metrics"]
        self.assertEqual((m["linf_v"], m["abs_integral_vs"], m["signed_integral_vs"]),
                         ("2", "23/8", "23/8"))
        self.assertTrue(out["match_accepted"])

    def test_incomplete_coverage_leaks_no_mismatch_metric(self):
        out = audit(receipt(a=((0, 0), (2, 1), (3, 2)), b=((1, 1), (2, 2), (3, 3)),
                            window=("0.5", "3.5"), caps=(1, 1)))
        self.assertFalse(out["complete"])
        self.assertEqual(out["common_admitted_s"], "1")
        self.assertEqual(out["coverage_a"],
                         {"outside_s": "1/2", "over_gap_s": "3/2", "admitted_s": "1"})
        self.assertEqual(out["coverage_b"],
                         {"outside_s": "1", "over_gap_s": "0", "admitted_s": "2"})
        self.assertIsNone(out["complete_window_metrics"])
        self.assertIsNone(out["match_accepted"])
        out = audit(receipt(window=("0.75", "0.8"), caps=(1, 1)))
        self.assertEqual(out["coverage_a"]["over_gap_s"], "1/20")
        self.assertIsNone(out["match_accepted"])

    def test_partial_support_can_refute_but_cannot_certify_match(self):
        raw = receipt(a=((0, -2), (1, -2), (3, 2), (4, 2)),
                      b=((0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
                      window=(0, 4), caps=(1, 1), tolerances=(2, 3))
        self.assertIsNone(audit(raw)["match_accepted"])  # legacy contract
        raw["certify_partial_mismatch"] = True
        out = audit(raw)
        self.assertFalse(out["complete"])
        self.assertIs(out["match_accepted"], False)
        self.assertIsNone(out["complete_window_metrics"])
        self.assertEqual(out["partial_mismatch_certificate"], {
            "admitted_linf_lower_bound_v": "2", "admitted_abs_integral_lower_bound_vs": "4",
            "admitted_peak_time_s": "0", "violations": ["abs_integral_vs"]})
        # Opposite-signed observed lobes cannot cancel an absolute measure.
        raw["max_abs_integral_vs"] = "4"
        self.assertIsNone(audit(raw)["match_accepted"])
        raw["max_linf_v"] = "1"
        self.assertEqual(audit(raw)["partial_mismatch_certificate"]["violations"], ["linf_v"])
        raw["window_s"] = ["1.5", "2.5"]
        out = audit(raw)
        self.assertIsNone(out["match_accepted"])
        self.assertIsNone(out["partial_mismatch_certificate"])
        raw["certify_partial_mismatch"] = 1
        with self.assertRaisesRegex(ValueError, "must be true"):
            audit(raw)

    def test_rejected_point_is_a_barrier_not_a_deleted_knot(self):
        raw = receipt(a=((0, 0), (1, 0), (2, 0), (3, 0)),
                      b=((0, 0), (1, 0), (2, 0), (3, 0)),
                      window=(0, 3), caps=(3, 3), tolerances=(0, 0))
        self.assertIs(audit(raw)["match_accepted"], True)
        raw["sample_validity"] = {"a": [True, False, True, True], "b": [True] * 4}
        out = audit(raw)
        self.assertIsNone(out["match_accepted"])
        self.assertIsNone(out["complete_window_metrics"])
        self.assertEqual(out["coverage_a"]["invalid_endpoint_s"], "2")
        self.assertEqual(out["coverage_a"]["admitted_s"], "1")
        self.assertEqual(out["coverage_b"]["invalid_endpoint_s"], "0")
        self.assertEqual(out["common_admitted_s"], "1")
        raw["observed_a"][1][1] = "10000"  # rejected magnitude cannot drive a certificate
        raw["certify_partial_mismatch"] = True
        self.assertIsNone(audit(raw)["match_accepted"])
        raw["observed_a"][-1][1] = "1"
        self.assertIs(audit(raw)["match_accepted"], False)
        raw["sample_validity"]["b"][0] = 1
        with self.assertRaisesRegex(ValueError, "one boolean"):
            audit(raw)

    def test_exact_exhaustive_against_root_partition(self):
        def sample_row(points, t):
            for (l, lv), (r, rv) in zip(points, points[1:]):
                if l <= t <= r:
                    return Fraction((r - t) * lv + (t - l) * rv, r - l)
            raise AssertionError(t)

        for values in itertools.product((-1, 0, 1), repeat=6):
            a = list(zip((0, 1, 3), values[:3]))
            b = list(zip((0, 2, 3), values[3:]))
            tol = Fraction(1, 2)
            v = [sample_row(a, t) - sample_row(b, t) for t in range(4)]
            expected_area = expected_over = expected_signed = Fraction(0)
            for u, w in zip(v, v[1:]):
                delta = w - u
                roots = [Fraction(k - u, delta) for k in (-tol, 0, tol)] if delta else []
                cuts = [0, *sorted(t for t in roots if 0 < t < 1), 1]
                for l, r in zip(cuts, cuts[1:]):
                    midpoint = u + delta * (l + r) / 2
                    expected_area += abs(midpoint) * (r - l)
                    expected_signed += midpoint * (r - l)
                    if abs(midpoint) > tol:
                        expected_over += r - l
            m = audit(receipt(a, b, window=(0, 3), caps=(2, 2),
                              tolerances=("0.5", 3)))["complete_window_metrics"]
            self.assertEqual(m, {
                "linf_v": str(max(map(abs, v))), "abs_integral_vs": str(expected_area),
                "signed_integral_vs": str(expected_signed),
                "strictly_above_linf_tolerance_s": str(expected_over),
            }, values)

    def test_validation(self):
        for key, invalid in (("observed_a", [["0", "0"], ["0", "2"]]),
                             ("observed_b", [["0", "0"], ["1", float("nan")]]),
                             ("window_s", ["1", "1"]), ("max_gap_a_s", "0"),
                             ("max_abs_integral_vs", "-1")):
            raw = receipt()
            raw[key] = invalid
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(raw)

    def test_cli_status_and_duplicate_fields(self):
        tool = Path(__file__).resolve().parents[1] / "tools/audit_terminal_waveform_match.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            cases = ((json.dumps(receipt()), 0),
                     (json.dumps(receipt(caps=(1, 1))), 1),
                     ('{"observed_a": [], "observed_a": []}', 2))
            for raw, code in cases:
                path.write_text(raw)
                p = subprocess.run([sys.executable, str(tool), str(path)],
                                   check=False, capture_output=True)
                self.assertEqual(p.returncode, code, p.stderr)


if __name__ == "__main__":
    unittest.main()
