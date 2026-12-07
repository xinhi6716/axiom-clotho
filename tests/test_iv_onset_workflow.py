"""Detached first-attainment forecasts with an explicit transport falsifier."""
import copy
import json
import math
import unittest
from unittest.mock import patch

from tools import iv_onset_workflow as workflow

GRID = [0.1, 0.25, 0.6, 1.0]
THRESHOLDS = [1e-6, 10e-6]
ANCHORS = [-1.0, 1.0]
EARLY = [0.2e-6, 2e-6, 15e-6, 16e-6]
LATE = [0.2e-6, 0.3e-6, 2e-6, 15e-6]


def fixture():
    return [
        dict(device_id="private-left", group_id="train-left", feature=-1.0, currents=EARLY[:]),
        dict(device_id="private-right", group_id="train-right", feature=1.0, currents=LATE[:]),
    ]


def fitted(rows):
    return workflow.fit_onset_workflow(GRID, THRESHOLDS, rows, ANCHORS, 1.0)


def rps(probabilities, true_bin):
    n = len(probabilities)
    return math.fsum((math.fsum(probabilities[:k + 1]) - (true_bin <= k)) ** 2
                     for k in range(n - 1)) / (n - 1)


class OnsetWorkflowIndependentTests(unittest.TestCase):
    def test_json_detached_forecasts_and_invisible_relation_reversal(self):
        model = fitted(fixture())
        snapshot = json.dumps(model, sort_keys=True, allow_nan=False)
        for secret in ('private-left', 'private-right', 'train-left', 'train-right', '"currents"'):
            self.assertNotIn(secret, snapshot)
        recovered = json.loads(snapshot)
        with patch.object(workflow, "fit_onset_workflow", side_effect=AssertionError("prediction tried to fit")):
            forecasts = [workflow.predict_onset_workflow(recovered, x) for x in ANCHORS]
        self.assertEqual(snapshot, json.dumps(recovered, sort_keys=True, allow_nan=False))
        self.assertTrue(all(r["state"] == "PREDICTED" for r in forecasts))

        stable, reflected, unconditional = [], [], []
        for index, forecast in enumerate(forecasts):
            records = forecast["thresholds"]
            self.assertEqual([r["threshold_a"] for r in records], THRESHOLDS)
            self.assertEqual([r["state"] for r in records], ["LATER_ON_GRID"] * 2)
            self.assertEqual([r["bin"] for r in records], [1 + index, 2 + index])
            self.assertEqual([r["bracket_v"] for r in records],
                             [GRID[index:index + 2], GRID[index + 1:index + 3]])
            for k in range(len(GRID)):
                self.assertGreaterEqual(
                    math.fsum(records[0]["probabilities"][:k + 1]) + 1e-14,
                    math.fsum(records[1]["probabilities"][:k + 1]))
            for j, record in enumerate(records):
                expected = 1 + j + index
                swapped = 2 + j - index
                stable.append(rps(record["probabilities"], expected))
                reflected.append(rps(record["probabilities"], swapped))
                pooled = [0.0] * (len(GRID) + 1)
                pooled[1 + j:3 + j] = [0.5, 0.5]
                unconditional.append(rps(pooled, expected))
        stable, reflected, unconditional = (math.fsum(s) / len(s)
                                             for s in (stable, reflected, unconditional))
        self.assertLess(stable, unconditional / 10)
        self.assertGreater(reflected, unconditional * 2)

    def test_held_label_canary_train_roster(self):
        panel = fixture() + [
            dict(device_id="private-held", group_id="held", feature=0.3, currents=EARLY[:])]
        changed = copy.deepcopy(panel)
        changed[-1]["currents"] = LATE[:]
        def predict_without(rows, group):
            target = next(r for r in rows if r["group_id"] == group)
            train = [r for r in rows if r["group_id"] != group]
            model = fitted(train)
            return json.dumps(workflow.predict_onset_workflow(model, target["feature"]),
                              sort_keys=True, allow_nan=False)
        self.assertEqual(predict_without(panel, "held"), predict_without(changed, "held"))
        self.assertNotEqual(predict_without(panel, "train-left"),
                            predict_without(changed, "train-left"))

    def test_unknown_entire_group_leaves_a_hold(self):
        rows = fixture()
        rows[-1]["currents"][0] = None
        result = workflow.predict_onset_workflow(fitted(rows), -1.0)
        self.assertEqual(result["state"], "HOLD_NO_COMPLETE_GROUPS")
        self.assertFalse(any(r.get("probabilities") is not None for r in result["thresholds"]))

    def test_outcomes_cannot_reorder_the_grid_or_thresholds(self):
        for grid, thresholds in (([GRID[0], GRID[2], GRID[1], GRID[3]], THRESHOLDS),
                                 (GRID[:2] + GRID[1:3], THRESHOLDS),
                                 (GRID, THRESHOLDS[::-1]),
                                 (GRID, [1e-6, 1e-6])):
            with self.subTest(grid=grid, thresholds=thresholds):
                with self.assertRaises(ValueError):
                    workflow.fit_onset_workflow(grid, thresholds, fixture(), ANCHORS, 1.0)
