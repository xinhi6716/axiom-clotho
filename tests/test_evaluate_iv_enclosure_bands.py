from copy import deepcopy
from itertools import product
import unittest

from test_evaluate_iv_process_bands import fixture
from tools.evaluate_iv_enclosure_bands import evaluate_enclosures
from tools.evaluate_iv_process_bands import evaluate


def enclose(row, lo, hi):
    return dict(device_id=row["device_id"], branch_id=row["branch_id"],
                voltage_v=row["voltage_v"], lower_a=lo, upper_a=hi)


class EnclosureCoverage(unittest.TestCase):
    def test_misses_dominate_null_and_partial_overlap_is_not_a_hit(self):
        p, b, obs = fixture()
        # The third group's first interval straddles the boundary, even
        # though its midpoint is covered. The last group abstains.
        pairs = [(-1e-6, 0), (1e-6, 1e-6), (-3e-6, -2e-6), (None, None),
                 (-1.5e-6, .5e-6), (0, 0), (0, 0), (0, 0)]
        for row in b[-2:]:
            row.update(lower_a=None, upper_a=None, state="HOLD_UNKNOWN_RANK")
        out = evaluate_enclosures(p, b, [enclose(row, *ints) for row, ints in zip(obs, pairs)])
        self.assertEqual([g["status"] for g in out["groups"]],
                         ["COVERED", "MISSED", "UNKNOWN_OBSERVATION", "ABSTAINED"])
        self.assertEqual(out["finite_coverage_bounds_all_enrolled"], [.25, .5])
        self.assertEqual(out["coverage_bounds_among_finite"], [1/3, 2/3])
        self.assertEqual(out["knotwise_descriptive"],
                         dict(planned=8, finite=6, finite_truth_enclosures=7,
                              decisive_truth_in_finite_band=4, certainly_covered=3,
                              certainly_missed=1, partial_overlap_in_finite_band=1,
                              missing_truth_in_finite_band=1))

    def test_closed_endpoint_overlap(self):
        p, b, obs = fixture(knots=1, target_groups=1)
        for lo, hi, status in [(-1e-6, -1e-6, "COVERED"),
                               (-2e-6, -1e-6, "UNKNOWN_OBSERVATION"),
                               (1e-6, 2e-6, "UNKNOWN_OBSERVATION"),
                               (1.01e-6, 2e-6, "MISSED")]:
            with self.subTest(lo=lo, hi=hi):
                actual = evaluate_enclosures(p, b, [enclose(obs[0], lo, hi)])
                self.assertEqual(actual["groups"][0]["status"], status)

    def test_point_interval_group_parity(self):
        p, b, obs = fixture(knots=2, target_groups=2)
        b[-1].update(lower_a=-1.6e308, upper_a=1.6e308)
        for points in product((-2e-6, -1e-6, 0, 2e-6, None), repeat=4):
            truth = [dict(r, current_a=y) for r, y in zip(obs, points)]
            intervals = [enclose(row, value, value) for row, value in zip(obs, points)]
            classic = evaluate(p, b, truth)
            bounded = evaluate_enclosures(p, b, intervals)
            self.assertEqual([g["status"] for g in classic["groups"]],
                             [g["status"] for g in bounded["groups"]])
            for key in ("finite_coverage_bounds_all_enrolled",
                        "coverage_bounds_among_finite", "fully_scored_finite_groups"):
                self.assertEqual(classic[key], bounded[key])

    def test_target_issuance_and_enrollment_are_strict(self):
        p, b, obs = fixture(target_groups=1)
        intervals = [enclose(r, 0, 0) for r in obs]
        for values in (dict(lower_a=None), dict(current_a=True),
                       dict(lower_a=None, upper_a=None, state="HOLD"),
                       dict(state="FINITE_GROUP_BAND\n"), dict(lower_a=3e-6)):
            modified = deepcopy(b)
            modified[0].update(values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                evaluate_enclosures(p, modified, intervals)
        for invalid_bands in (b[:-1], [b[0], b[0]], b+[b[0]]):
            with self.assertRaises(ValueError):
                evaluate_enclosures(p, invalid_bands, intervals)
        for invalid_obs in ([dict(intervals[0], lower_a=None)],
                            [dict(intervals[0], device_id="cal0")],
                            [intervals[0], intervals[0]], [obs[0]]):
            with self.assertRaises(ValueError):
                evaluate_enclosures(p, b, invalid_obs)
