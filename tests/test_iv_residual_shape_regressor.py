import copy
import json
import math
import unittest

from tools.iv_residual_shape_regressor import fit_shape_map, predict_shape_map, validate_shape_map


def row(device, group, inputs, outputs):
    return dict(device_id=device, group_id=group, features=inputs, coefficients=outputs)


class ShapeMapTests(unittest.TestCase):
    def test_closed_form_multioutput_ridge(self):
        # Standardized x is exactly [-1,1]; ridge denominator is 1 + penalty.
        rows = [row("foreign-device-1", "process-1", [2, 91], [1, -9, 10]),
                row("foreign-device-2", "process-2", [4, 91], [5, -3, 10])]
        model = fit_shape_map(rows, 1.0)
        self.assertEqual(model["feature_means"], [3, 91])
        self.assertEqual(model["feature_scales"], [1, 1])
        self.assertEqual(model["coefficient_intercept"], [3, -6, 10])
        for actual, target in zip(predict_shape_map(model, [4, -999]), [4, -4.5, 10]):
            self.assertAlmostEqual(actual, target)
        self.assertTrue(all(r[-1] == 0 for r in model["coefficient_slopes"]))
        saved = json.dumps(model, allow_nan=False)
        self.assertNotIn("foreign-device", saved)
        self.assertNotIn("process-", saved)
        self.assertEqual(predict_shape_map(json.loads(saved), [3, 1]), [3, -6, 10])
        self.assertEqual(fit_shape_map(rows[::-1], 1), model)

    def test_duplicate_representatives_do_not_create_extra_group_weight(self):
        a = row("a", "p", [-1], [2, 9])
        b = row("b", "q", [1], [8, -1])
        model = fit_shape_map([a, b], .25)
        # Distinct physical IDs but identical observations within one process.
        inflated = fit_shape_map([a, b, *[dict(a, device_id=f"a{i}") for i in range(21)]], .25)
        self.assertAlmostEqual(inflated["feature_means"][0], 0.0)
        for q in [-1, 0, 1]:
            for base, extra in zip(predict_shape_map(model, [q]), predict_shape_map(inflated, [q])):
                self.assertAlmostEqual(base, extra)

    def test_multiple_nonidentical_devices_share_each_groups_weight(self):
        rows = [row("a", "g", [0], [0]), row("b", "g", [2], [8]), row("c", "h", [3], [6])]
        weights = [0.25, 0.25, 0.5]
        means = [2.0, 5.0]
        scale = math.sqrt(1.5)
        slope = sum(w * ((r["features"][0] - means[0]) / scale) *
                    (r["coefficients"][0] - means[1]) for w, r in zip(weights, rows)) / 1.4
        model = fit_shape_map(rows, 0.4)
        self.assertAlmostEqual(model["feature_means"][0], means[0])
        self.assertAlmostEqual(model["feature_scales"][0], scale)
        self.assertAlmostEqual(model["coefficient_intercept"][0], means[1])
        self.assertAlmostEqual(model["coefficient_slopes"][0][0], slope)
        self.assertAlmostEqual(predict_shape_map(fit_shape_map(rows, 1e10), [0])[0], means[1], 8)

    def test_wrong_identity_shape_metadata_or_numbers_rejected(self):
        a = row("a", "p", [0], [0])
        for altered in [
            {**a, "device_id": " a"}, {**a, "group_id": ""}, {**a, "other": 5},
            {**a, "coefficients": [float("inf")]}, {**a, "features": [True]},
            {**a, "features": [2**53 + 1]}, {**a, "features": []},
            {**a, "features": [10**400]},
        ]:
            with self.subTest(altered=altered):
                with self.assertRaises(ValueError):
                    fit_shape_map([altered], 1)
        for bad_penalty in [0, -1, True, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                fit_shape_map([a], bad_penalty)
        for rows in [[a, dict(a, group_id="q")], [a, row("b", "p", [1, 2], [1])], []]:
            with self.assertRaises(ValueError):
                fit_shape_map(rows, 1)

    def test_serialized_map_rejects_dimension_tamper_and_overflow(self):
        model = fit_shape_map([row("a", "p", [-1], [1]), row("b", "p", [1], [3])], .25)
        for fields in [{"feature_scales": [0]}, {"coefficient_slopes": [[1, 2]]},
                       {"coefficient_intercept": [1, 2]}, {"training_ids": ["a", "b"]}]:
            with self.assertRaises(ValueError):
                validate_shape_map({**model, **fields})
        with self.assertRaises(ValueError):
            predict_shape_map(model, [float("inf")])
        oversized = copy.deepcopy(model)
        oversized["feature_scales"][0] = 1e-200
        with self.assertRaises(ValueError):
            predict_shape_map(oversized, [1e200])
        oversized["feature_scales"][0] = 1.0
        oversized["coefficient_slopes"][0][0] = 1e250
        with self.assertRaises(ValueError):
            predict_shape_map(oversized, [1e100])

    def test_extreme_constant_values_stay_finite_without_square_overflow(self):
        model = fit_shape_map([row("a", "p", [1e300, -1e299], [1e299]),
                               row("b", "q", [1e300, 1e299], [1e299])], .5)
        self.assertEqual(model["feature_scales"], [1., 1e299])
        self.assertEqual(predict_shape_map(model, [1e300, 1e296]), [1e299])


if __name__ == "__main__":
    unittest.main()
