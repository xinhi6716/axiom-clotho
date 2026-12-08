"""Independent controls for detached repeat-aware voltage forecasts."""
import copy
import json
import math
import unittest
from unittest.mock import patch

from tools import iv_repeat_onset_workflow as workflow

EDGES = [0.0, 0.10, 0.20]
ADAPTIVE = dict(threshold_a=1e-5, feature_anchors=[0.0], ordinal_anchors=[1, 2],
                geometry_bandwidth=None, ordinal_bandwidth=0.15, pseudocount=0.05)
POOLED = dict(ADAPTIVE, ordinal_anchors=[1], ordinal_bandwidth=None)


def fixture():
    rows = []
    for group, device in (("g01", "hardware-alpha"), ("g02", "hardware-beta"),
                          ("g03", "hardware-gamma")):
        for k in (1, 2):
            rows.append(dict(device_id=device, group_id=group, repeat_id=f"repeat-{k}",
                             feature=0.0, ordinal=k, possible_bins=[k]))
    return rows


def rps(pmf, outcome):
    return sum((math.fsum(pmf[:k+1]) - float(outcome <= k))**2
               for k in range(len(pmf)-1)) / (len(pmf)-1)


def fit(rows, settings=ADAPTIVE):
    return workflow.fit_repeat_onset_workflow(EDGES, rows, settings)


class RepeatOnsetIndependentTests(unittest.TestCase):
    def test_detached_ordinal_prediction_and_invisible_schedule_reversal(self):
        model = fit(fixture())
        snapshot = json.dumps(model, sort_keys=True, allow_nan=False)
        for private in ("hardware-alpha", "hardware-beta", "hardware-gamma", "repeat-1",
                        "repeat-2", '"possible_bins"', '"device_id"', '"repeat_id"'):
            self.assertNotIn(private, snapshot)
        restored = json.loads(snapshot)
        pooled = fit(fixture(), POOLED)
        with patch.object(workflow, "fit_repeat_onset_workflow", side_effect=AssertionError("fit during predict")):
            p = [workflow.predict_repeat_onset_workflow(restored, 0.0, k) for k in (1, 2)]
            ref = [workflow.predict_repeat_onset_workflow(pooled, 0.0, k) for k in (1, 2)]
        self.assertEqual(snapshot, json.dumps(restored, sort_keys=True, allow_nan=False))
        self.assertTrue(all(x["state"] == "PREDICTED" for x in p+ref))
        p, ref = [[x["probabilities"] for x in axis] for axis in (p, ref)]
        self.assertEqual(ref[0], ref[1])
        self.assertGreater(p[0][1], 0.95)
        self.assertGreater(p[1][2], 0.95)
        stable = sum(rps(y, k) for k, y in enumerate(p, 1))/2
        reversed_world = sum(rps(y, 3-k) for k, y in enumerate(p, 1))/2
        c = sum(rps(y, k) for k, y in enumerate(ref, 1))/2
        self.assertAlmostEqual(c, sum(rps(y, 3-k) for k, y in enumerate(ref, 1))/2)
        self.assertLess(stable, 0.02*c)
        self.assertGreater(reversed_world, 3*c)

    def test_whole_device_holdout_canary(self):
        rows = fixture()
        changed = copy.deepcopy(rows)
        for r in changed:
            if r["device_id"] == "hardware-beta":
                r["possible_bins"] = [3-r["ordinal"]]

        def holdout_panel(panel, device):
            m = fit([r for r in panel if r["device_id"] != device])
            return [workflow.predict_repeat_onset_workflow(m, 0.0, k) for k in (1, 2)]
        self.assertEqual(holdout_panel(rows, "hardware-beta"), holdout_panel(changed, "hardware-beta"))
        self.assertNotEqual(holdout_panel(rows, "hardware-alpha"), holdout_panel(changed, "hardware-alpha"))

    def test_finite_fit_with_boundary_and_ambiguous_support(self):
        rows = fixture()
        for i, row in enumerate(rows):
            row["possible_bins"] = [0, 1, 2] if i % 2 == 0 else [1, 2, 3]
        out = workflow.predict_repeat_onset_workflow(fit(rows), 0.0, 2)
        self.assertEqual(out["state"], "PREDICTED")
        self.assertEqual(len(out["probabilities"]), 4)
        self.assertAlmostEqual(math.fsum(out["probabilities"]), 1.0)
        self.assertTrue(all(math.isfinite(y) and y > 0 for y in out["probabilities"]))

    def test_missing_group_does_not_become_zero_aperture_label(self):
        rows = fixture()
        for r in rows:
            if r["group_id"] == "g03":
                r["possible_bins"] = None
        out = workflow.predict_repeat_onset_workflow(fit(rows), 0.0, 1)
        self.assertEqual(out["state"], "HOLD_UNINFORMATIVE_OR_UNCONVERGED")
        self.assertIsNone(out["probabilities"])

    def test_repeated_device_must_keep_identity_and_ordinal(self):
        for change in (dict(group_id="g02"), dict(feature=1.0), dict(ordinal=1)):
            rows = fixture()
            rows[1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit(rows)
