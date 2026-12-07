from copy import deepcopy
import json
import math
import os
from pathlib import Path
import unittest

from tools.run_iv_nested_physics_residual import SCHEMA, run


def fixture(magnitude=.2):
    roster = [{"device_id": f"d{g}-{r}", "process_id": f"g{g}", "features": [r-1.0]}
              for g in range(5) for r in range(3)]
    grid = [{"branch": b, "voltage": sign*v}
            for b, sign in (("p", 1), ("n", -1)) for v in (.2, .5, .8, 1.1, 1.4, 1.7, 2)]
    plan = dict(schema_version=SCHEMA, roster=roster, outer_axis="process",
                outer_fold_id="process:g4", grid=grid, voltage_scale_v=2,
                current_scale_a=1e-6, cap_asinh=1, ridge_alpha=.01,
                physics=dict(v0_volts=[1.2], min_devices=2, amplitude_ridge=1e-8),
                gate=dict(feature_scales=[1], radius=1, min_processes=2),
                selection=dict(lambdas=[0, .25, .5, 1], min_macro_improvement=.0001,
                               max_group_harm=.0001, min_groups=3))
    truth = []
    for device in roster:
        for g in grid:
            v = g["voltage"]
            current = 1e-6 * math.sinh(math.asinh(2*math.sinh(v/1.2)) +
                                       magnitude*v*(1-v*v/4))
            truth.append(dict(device_id=device["device_id"], branch_id=g["branch"],
                              voltage_v=v, current_a=current))
    return plan, truth


def payload(x):
    return json.dumps(x, allow_nan=False).encode()


def training(truth):
    return [r for r in truth if not r["device_id"].startswith("d4-")]


class NestedPhysicsForecast(unittest.TestCase):
    def test_outer_hold_labels_refused_before_any_fit(self):
        plan, truth = fixture()
        with self.assertRaisesRegex(ValueError, "held or unknown"):
            run(Path("not-used"), payload(plan), payload(truth))
        p = deepcopy(plan)
        p["roster"][-1]["current_a"] = 1
        with self.assertRaises(ValueError):
            run(Path("not-used"), payload(p), payload(training(truth)))

    def test_missing_selected_observation_cannot_earn_a_gain(self):
        plan, truth = fixture()
        train = training(truth)
        train[0] = {**train[0], "current_a": None}
        def provisional(_, fit, queries, **kw):
            return dict(rows=[dict(q, residual_asinh=.1) for q in queries],
                        fitted_model_sha256="0"*64)
        out = run(Path("not-used"), payload(plan), payload(train), provisional)
        self.assertEqual(out["selection"]["status"], "BASELINE_ONLY_INCOMPLETE_SUPPORT")
        self.assertEqual(out["selection"]["coverage"]["paired_knots"], 167)
        self.assertIsNone(out["final_residual_artifact_sha256"])
        self.assertEqual([p["current_a"] for p in out["rows"]],
                         [p["current_a"] for p in out["baseline"]])

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set native release binary")
    def test_real_native_selection_holdout_perturbation_and_fallback(self):
        binary = Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(strict=True)
        plan, truth = fixture()
        train = training(truth)
        p = payload(plan)
        result = run(binary, p, payload(train))
        self.assertEqual(result["selection"]["lambda"], 1.0)
        self.assertEqual(result["outer_fold"]["test_device_ids"], ["d4-0", "d4-1", "d4-2"])
        self.assertEqual({r["state"] for r in result["rows"]}, {"APPLIED"})
        changed = [{**r, "current_a": -r["current_a"]} if r["device_id"].startswith("d2-")
                   else r for r in train]
        perturb = run(binary, p, payload(changed))
        def info(out, group):
            return next(r for r in out["nested_validation_receipts"] if r["fold"] == f"process:{group}")
        # Compare model, standardized residual targets, and pre-label forecast.
        self.assertEqual(info(result, "g2"), info(perturb, "g2"))
        self.assertNotEqual(info(result, "g1"), info(perturb, "g1"))
        # Same voltage protocol but unseen preread, despite learned lambda=1.
        for device in plan["roster"][-3:]:
            device["features"] = [12]
        novel = run(binary, payload(plan), payload(train))
        self.assertEqual(novel["selection"]["lambda"], 1.0)
        self.assertEqual({r["state"] for r in novel["rows"]}, {"GATE_ROLLBACK"})
        self.assertEqual([r["current_a"] for r in novel["rows"]],
                         [r["current_a"] for r in novel["baseline"]])

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set native release binary")
    def test_true_backbone_is_not_replaced_for_numerical_dust(self):
        plan, truth = fixture(0)
        out = run(Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(strict=True),
                  payload(plan), payload(training(truth)))
        self.assertEqual(out["selection"]["lambda"], 0)
        self.assertEqual({r["state"] for r in out["rows"]}, {"ZERO_SHRINKAGE"})
