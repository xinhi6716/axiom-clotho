"""Certified interval scoring preserves the original whole-group score target."""

from copy import deepcopy
import math
import random
import sys
import unittest

from test_iv_group_band_scores import PLAN, fixture
from tools.compose_iv_physics_residual import _asinh_scaled
from tools.iv_group_band_scores import calibration_scores
from tools.iv_group_enclosure_scores import _distance_bounds, enclosure_scores


def points(rows):
    return [{k: v for k, v in r.items() if k != "current_a"} |
            {"lower_a": r["current_a"], "upper_a": r["current_a"]} for r in rows]


class EnclosureGroupScores(unittest.TestCase):
    def test_all_exact_observations_preserve_legacy_scores_bit_for_bit(self):
        p, t = fixture(PLAN)
        exact = calibration_scores(PLAN, p, t)
        enclosed = enclosure_scores(PLAN, p, points(t))
        self.assertEqual(
            enclosed["scores"],
            [{"group_id": r["group_id"], "lower_score": r["score"], "upper_score": r["score"]}
             for r in exact["scores"]],
        )
        self.assertEqual((enclosed["paired_knots"], enclosed["complete_groups"]), (8, 2))
        self.assertEqual(enclosed, enclosure_scores(PLAN, p[::-1], points(t)[::-1]))

    def test_unknown_carries_roster_and_retains_known_lower_evidence(self):
        p, t = fixture(PLAN)
        obs = points(t)
        # G1 loses one non-max knot; G2 loses a prediction and one observation.
        obs[3].update(lower_a=None, upper_a=None)
        p[4]["current_a"] = None
        report = enclosure_scores(PLAN, p, obs[:-1])
        self.assertEqual(report["expected_knots"], 8)
        self.assertEqual(report["paired_knots"], 5)
        self.assertEqual(report["complete_groups"], 0)
        for row in report["scores"]:
            self.assertIsNone(row["upper_score"])
            self.assertGreater(row["lower_score"], 0)
        self.assertAlmostEqual(report["scores"][0]["lower_score"], 1.5)

    def test_interval_score_is_nearest_and_farthest_not_midpoint(self):
        scale = 1e-6
        enclosure = (scale * math.sinh(-1.2), scale * math.sinh(2.2))
        bounds = _distance_bounds(scale * math.sinh(-2.2), enclosure, scale, .5)
        self.assertAlmostEqual(bounds[0], 2.0)
        self.assertAlmostEqual(bounds[1], 8.8)
        bounds = _distance_bounds(0.0, enclosure, scale, .5)
        self.assertEqual(bounds[0], 0)
        self.assertAlmostEqual(bounds[1], 4.4)

    def test_nonrepresentable_upper_still_has_saturated_lower(self):
        plan = deepcopy(PLAN)
        plan["grid"][0]["modulation"] = math.ulp(0.0)
        p, t = fixture(plan)
        result = enclosure_scores(plan, p, points(t))
        self.assertEqual(result["paired_knots"], 8)
        self.assertEqual(result["complete_groups"], 0)
        for row in result["scores"]:
            self.assertEqual(row["lower_score"], sys.float_info.max)
            self.assertIsNone(row["upper_score"])

    def test_underflow_rule_and_nonpoint_expansion_stay_local(self):
        lo, hi = _distance_bounds(0.0, (1e-300, 2e-300), 1.0, 1.0)
        self.assertAlmostEqual(lo / 1e-300, 1.0)
        self.assertAlmostEqual(hi / 2e-300, 1.0)
        self.assertEqual(_distance_bounds(0.0, (math.ulp(0.0),) * 2, 1.0, 2.0),
                         (math.ulp(0.0),) * 2)

    def test_branch_switch_to_overflow_safe_coordinate(self):
        for scale in [1e-300, 5e-200, .03, .1, .25, .5, .77, .99]:
            anchor = sys.float_info.max * scale
            left = anchor
            right = anchor
            for _ in range(64):
                left = math.nextafter(left, 0)
                right = math.nextafter(right, math.inf)
            for sign in [-1.0, 1.0]:
                bounds = tuple(sorted((sign * left, sign * right)))
                for p in [0, sign * anchor, sign * left, sign * right, -sign * anchor]:
                    lo, hi = _distance_bounds(p, bounds, scale, 1.0)
                    value = left
                    for _ in range(129):
                        distance = abs(_asinh_scaled(sign * value, scale) -
                                       _asinh_scaled(p, scale))
                        self.assertLessEqual(lo, distance)
                        self.assertLessEqual(distance, hi)
                        value = math.nextafter(value, math.inf)

    def test_sampled_interior_completions_are_not_excluded(self):
        rng = random.Random(34159)
        for _ in range(500):
            scale = math.ldexp(rng.uniform(.5, 1), rng.randint(-900, 900))
            factor = math.ldexp(rng.uniform(.5, 1), rng.randint(-900, 900))
            a, b = sorted((rng.uniform(-4, 4) * factor, rng.uniform(-4, 4) * factor))
            for p in [rng.uniform(-8, 8) * factor, a, b]:
                mod = 1.5
                lo, hi = _distance_bounds(p, (a, b), scale, mod)
                for i in range(9):
                    x = min(b, max(a, a + i * (b - a) / 8))
                    score = abs(_asinh_scaled(x, scale) - _asinh_scaled(p, scale)) / mod
                    self.assertLessEqual(lo, score)
                    self.assertLessEqual(score, hi)

    def test_strict_enrollment_rejects_out_of_scope_truth_or_prediction(self):
        p, t = fixture(PLAN)
        obs = points(t)
        for row in [dict(obs[0], device_id="t11"),
                    dict(obs[0], upper_a=None),
                    dict(obs[0], branch_id="unknown")]:
            with self.assertRaises(ValueError):
                enclosure_scores(PLAN, p, [row, *obs[1:]])
        with self.assertRaises(ValueError):
            enclosure_scores(PLAN, p[:-1] + p[:1], obs)
