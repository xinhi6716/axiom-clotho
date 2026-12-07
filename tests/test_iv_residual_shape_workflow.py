"""Independent held-device/group experiment for branch-wise shape correction."""
import copy
import json
import math
import unittest

from tools.iv_residual_shape_workflow import (
    evaluate_shape_folds,
    fit_shape_workflow,
    predict_shape_workflow,
)


GRID = [("negative_down", -1.0), ("negative_down", -2.0), ("negative_down", -3.0),
        ("positive_up", 1.0), ("positive_up", 2.0), ("positive_up", 3.0)]
SETTINGS = dict(degree=2, encoding_penalty=1e-8, map_penalty=1e-8,
                current_scale_a=1e-6, clip_asinh=.3)


def amps(transformed):
    return SETTINGS["current_scale_a"] * math.sinh(transformed)


def z(current):
    return math.asinh(current / SETTINGS["current_scale_a"])


def fixture():
    """Predeclare six knots and a completely independent point backbone."""
    rows = []
    for group, coordinates in {"p0": [-1, -.75], "p1": [-.1, .1],
                               "p2": [.75, 1]}.items():
        for ordinal, f in enumerate(coordinates):
            # Different branches, opposite scan directions, and two residual
            # modes. The fitted model is given neither these formulas nor labels
            # for target devices before prediction.
            base = [(-1 if v < 0 else 1) * (.45 + abs(v) / 10 + f / 19)
                    for _, v in GRID]
            residual = []
            for _, v in GRID:
                x = v + 2 if v < 0 else v - 2
                p2 = (3 * x * x - 1) / 2
                residual.append((.08 + .02 * f) * p2 +
                                (.037 if v < 0 else -.052) * x)
            rows.append(dict(device_id=f"{group}_d{ordinal}", group_id=group,
                             features=[float(f)], baseline_a=list(map(amps, base)),
                             observed_a=[amps(a + b) for a, b in zip(base, residual)]))
    return rows


def mae(pairs, column):
    absolute = [abs(z(a) - z(b)) for pred, row in pairs
                for a, b in zip(pred[column], row["observed_a"])]
    return math.fsum(absolute) / len(absolute)


def reflect(row):
    return dict(row, observed_a=[amps(2 * z(a) - z(b))
                                 for a, b in zip(row["baseline_a"], row["observed_a"])])


class ShapeWorkflowIndependentTests(unittest.TestCase):
    def test_group_holdout_advantage_and_exact_reflection_failure(self):
        devices = fixture()
        train = [d for d in devices if d["group_id"] != "p1"]
        target = [d for d in devices if d["group_id"] == "p1"]
        model = fit_shape_workflow(GRID, train, SETTINGS)
        frozen = json.dumps(model, sort_keys=True, allow_nan=False)
        for private in ("device_id", "group_id", "observed_a", "p0_d0", "p2_d1"):
            self.assertNotIn(private, frozen)
        # Reload exactly the deployable serialization; no fitting is called here.
        model = json.loads(frozen)
        predicted = [dict(baseline_a=r["baseline_a"], current_a=predict_shape_workflow(
                          model, r["features"], r["baseline_a"])) for r in target]
        positive = list(zip(predicted, target))
        reflected = list(zip(predicted, map(reflect, target)))
        reference = mae(positive, "baseline_a")
        self.assertGreater(reference, .04)
        self.assertLess(mae(positive, "current_a"), 1e-7)
        self.assertAlmostEqual(mae(reflected, "baseline_a"), reference, places=13)
        # If held residual changes sign invisibly, exactly fitting the training
        # residual effectively doubles the error; the feature vector is same.
        self.assertAlmostEqual(mae(reflected, "current_a"), 2 * reference, places=7)
        self.assertEqual(json.dumps(model, sort_keys=True, allow_nan=False), frozen)

    def test_fold_outcome_canary_separates_device_and_group(self):
        rows = fixture()
        repeated = copy.deepcopy(rows)
        repeated = [reflect(r) if r["group_id"] == "p1" else r for r in repeated]
        def panel(data, axis):
            return {x["held_id"]: x for x in
                    evaluate_shape_folds(GRID, data, SETTINGS, axis)["folds"]}
        group = panel(rows, "group")
        changed = panel(repeated, "group")
        self.assertEqual(set(group), {"p0", "p1", "p2"})
        self.assertEqual(group["p1"]["forecasts"], changed["p1"]["forecasts"])
        self.assertEqual({r["device_id"] for r in group["p1"]["forecasts"]},
                         {"p1_d0", "p1_d1"})
        self.assertNotEqual(group["p0"]["forecasts"], changed["p0"]["forecasts"])
        individual = panel(rows, "device")
        self.assertEqual(len(individual), 6)
        for d in rows:
            self.assertEqual([r["device_id"] for r in
                              individual[d["device_id"]]["forecasts"]], [d["device_id"]])
        self.assertNotIn("observed_a", json.dumps(group))

    def test_rejects_incomplete_alignment_and_unsound_settings(self):
        rows = fixture()
        settings = {**SETTINGS, "map_penalty": float("inf")}
        with self.assertRaises((ValueError, ArithmeticError)):
            fit_shape_workflow(GRID, rows, settings)
        with self.assertRaises((ValueError, ArithmeticError)):
            fit_shape_workflow(GRID, [*rows, rows[0]], SETTINGS)
        malformed = [dict(rows[0], baseline_a=rows[0]["baseline_a"][:-1]), *rows[1:]]
        with self.assertRaises((ValueError, ArithmeticError)):
            fit_shape_workflow(GRID, malformed, SETTINGS)


if __name__ == "__main__":
    unittest.main()
