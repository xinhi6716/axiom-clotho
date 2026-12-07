from copy import deepcopy
import unittest

from tools.evaluate_iv_process_bands import evaluate


def fixture(knots=2, target_groups=4):
    plan = {
        "schema_version": "clotho.iv_group_band_design.v1",
        "model_sha256": "a"*64,
        "alpha": "1/10",
        "current_scale_a": 1e-6,
        "roster": [{"device_id": "fit0", "group_id": "recipeF", "role": "fit"},
                   {"device_id": "cal0", "group_id": "recipeC", "role": "calibration"}],
        "grid": [{"branch_id": "up", "voltage_v": n/10, "modulation": 1.0}
                 for n in range(knots)],
    }
    bands, truth = [], []
    for g in range(target_groups):
        d = f"d{g}"
        plan["roster"].append({"device_id": d, "group_id": f"recipe{g}", "role": "target"})
        for v in plan["grid"]:
            key = {"device_id": d, "branch_id": v["branch_id"], "voltage_v": v["voltage_v"]}
            bands.append(dict(key, current_a=0, lower_a=-1e-6, upper_a=1e-6,
                              state="FINITE_GROUP_BAND"))
            truth.append(dict(key, current_a=0))
    return plan, bands, truth


class ProcessBandCoverage(unittest.TestCase):
    def test_95_percent_knot_coverage_is_not_joint_coverage(self):
        p, bands, obs = fixture(knots=20, target_groups=1)
        obs[-1]["current_a"] = -2e-6
        out = evaluate(p, bands, obs)
        self.assertEqual(out["knotwise_descriptive"]["coverage_among_observed_and_finite"], .95)
        self.assertEqual(out["known_covered_groups"], 0)
        self.assertEqual(out["known_missed_groups"], 1)
        self.assertEqual(out["finite_coverage_bounds_all_enrolled"], [0, 0])

    def test_sparse_missing_miss_and_abstention_are_distinct(self):
        p, bands, obs = fixture()
        # recipe0: boundaries included; recipe1: one missing and one miss;
        # recipe2: one missing but otherwise covered; recipe3: abstained.
        obs[0]["current_a"] = -1e-6
        obs[1]["current_a"] = 1e-6
        obs[2]["current_a"] = 1.1e-6
        obs[3]["current_a"] = None
        obs.pop(5)
        for b in bands[-2:]:
            b.update(lower_a=None, upper_a=None, state="HOLD_MISSING_RADIUS")
        result = evaluate(p, bands, obs)
        self.assertEqual([g["status"] for g in result["groups"]],
                         ["COVERED", "MISSED", "UNKNOWN_OBSERVATION", "ABSTAINED"])
        self.assertEqual(result["planned_groups"], 4)
        self.assertEqual(result["finite_groups"], 3)
        self.assertEqual(result["fully_scored_finite_groups"], 1)
        self.assertEqual(result["known_covered_groups"], 1)
        self.assertEqual(result["known_missed_groups"], 1)
        self.assertEqual(result["unknown_observation_groups"], 1)
        self.assertEqual(result["coverage_among_fully_scored_finite"], 1)
        self.assertEqual(result["coverage_bounds_among_finite"], [1/3, 2/3])
        self.assertEqual(result["finite_coverage_bounds_all_enrolled"], [.25, .5])
        self.assertEqual(result["groups"][1]["max_width_a"], 2e-6)
        self.assertIsNone(result["groups"][3]["max_width_a"])

    def test_incomplete_or_poisoned_issuance_is_refused(self):
        p, bands, obs = fixture()
        for alteration in (
            {"lower_a": None}, {"current_a": 2e-6},
            {"current_a": float("nan")}, {"state": "line\nbreak"},
            {"state": "HOLD_UNKNOWN_RANK"},
            {"lower_a": None, "upper_a": None},
        ):
            altered = deepcopy(bands)
            altered[0].update(alteration)
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                evaluate(p, altered, obs)
        for altered in (bands[:-1], bands+[bands[0]], bands[1:]+[bands[1]],
                        bands[1:]+[dict(bands[0], voltage_v=0.11)]):
            with self.assertRaises(ValueError):
                evaluate(p, altered, obs)
        with self.assertRaises(ValueError):
            evaluate(p, bands, obs[1:]+[dict(obs[0], device_id="cal0")])
        with self.assertRaises(ValueError):
            evaluate(p, bands, obs[1:]+[obs[1]])
        with self.assertRaises(ValueError):
            evaluate(p, bands, obs[1:]+[dict(obs[0], current_a=True)])

    def test_abstained_group_is_not_success_even_with_all_truth(self):
        p, rows, obs = fixture(target_groups=1)
        for row in rows:
            row.update(lower_a=None, upper_a=None, state="HOLD_INSUFFICIENT_GROUPS")
        out = evaluate(p, rows, obs)
        self.assertIsNone(out["coverage_bounds_among_finite"])
        self.assertEqual(out["finite_coverage_bounds_all_enrolled"], [0, 0])
        self.assertEqual(out["abstained_groups"], 1)
        self.assertEqual(out["knotwise_descriptive"]["observed"], 2)

    def test_large_finite_endpoints_not_confused_with_abstention(self):
        p, rows, obs = fixture(target_groups=1)
        rows[0].update(lower_a=-1.6e308, upper_a=1.6e308)
        out = evaluate(p, rows, obs)
        self.assertEqual(out["finite_groups"], 1)
        self.assertEqual(out["groups"][0]["width_status"], "OVERFLOW")
        self.assertIsNone(out["groups"][0]["max_width_a"])
        self.assertEqual(out["groups"][0]["status"], "COVERED")
