from copy import deepcopy
import csv
import io
import json
import os
from pathlib import Path
import unittest

from tools.run_iv_native_fold import ARMS, _prepare, run


B = [{"branch_id": "positive", "direction": "UP", "voltage_v": [0.1, 0.5, 1]},
     {"branch_id": "negative", "direction": "DOWN", "voltage_v": [-0.1, -0.5, -1]}]
ROSTER = [{"device_id": f"d{i}", "process_id": f"p{i//2}", "features": [i - 2]}
          for i in range(6)]
PLAN = {"schema_version": "clotho.iv_native_fold.v1", "roster": ROSTER,
        "axis": "process", "fold_id": "process:p1", "branches": B,
        "voltage_scale_v": 1, "ridge_alpha": .01}


def train_for(plan=PLAN):
    own = {"p1": {2, 3}, "p2": {4, 5}}[plan["fold_id"].split(":")[-1]]
    return [{"device_id": r["device_id"], "branch_id": b["branch_id"], "voltage_v": v,
             "current_a": v * 1e-6 * (5 + v*v + r["features"][0])}
            for i, r in enumerate(ROSTER) if i not in own for b in B for v in b["voltage_v"]]


def blob(o):
    return json.dumps(o, allow_nan=False).encode()


class FoldTest(unittest.TestCase):
    def fake_native(self, binary, args):
        value = lambda k: args[args.index(k) + 1]
        self.assertEqual(value("--ridge-inference"), "true")
        path = Path(value("--csv"))
        lines = list(csv.reader(io.StringIO(path.read_text())))
        output = Path(value("--out"))
        if args[0] == "fit":
            self.assertEqual(len(lines), 25)
            self.assertEqual(lines[0][-1], "current_a")
            self.assertNotIn("device_id", lines[0])
            output.write_bytes(blob({"schema_version": "clotho.ridge_inference.v1",
                                     "features": lines[0][:-1], "target": "current_a",
                                     "model": "ridge", "state": {}}))
        elif args[0] == "predict":
            self.assertFalse((path.parent / "fit.csv").exists())
            self.assertEqual(len(lines), 13)
            self.assertNotIn("current_a", lines[0])
            self.assertNotIn("device_id", lines[0])
            self.assertTrue(Path(value("--artifact")).exists())
            writer = ["row_index,prediction", *(f"{i},{float(row[0])}" for i, row in
                                                 enumerate(lines[1:]))]
            output.write_text("\n".join(writer) + "\n")
        else:
            self.fail(f"unrecognized native command {args[0]}")

    def test_separate_saved_fit_inference_nested_queries(self):
        o = run(Path("native"), blob(PLAN), blob(train_for()), invoke=self.fake_native)
        self.assertEqual(o["fit_rows"], 24)
        self.assertEqual(o["fold"]["test_device_ids"], ["d2", "d3"])
        self.assertEqual(o["held_outside_train_marginal_feature_range"], [])
        self.assertEqual(o["prediction_scope"], "FROZEN_GRID_NOT_OBSERVED")
        self.assertEqual(set(o["fits"]), set(ARMS))
        self.assertEqual([r["voltage_v"] for r in o["rows"][:6]], [0.1, 0.5, 1, -0.1, -0.5, -1])
        self.assertEqual([r["current_a"] for r in o["rows"][:6]], [0.1, 0.5, 1, -0.1, -0.5, -1])

    def test_held_label_or_extra_query_field_never_reaches_native(self):
        rows = train_for()
        with self.assertRaisesRegex(ValueError, "held or unknown"):
            _prepare(PLAN, [*rows, {**rows[0], "device_id": "d2"}])
        with self.assertRaisesRegex(ValueError, "repeated raw knot"):
            _prepare(PLAN, [*rows, rows[0]])
        p = deepcopy(PLAN)
        p["roster"][2]["current_a"] = 1.0
        with self.assertRaisesRegex(ValueError, "only device_id"):
            _prepare(p, rows)

    def test_bad_frozen_design_and_fully_unlabeled_branch_fail(self):
        for change in [
            {"fold_id": "process:pY"},
            {"ridge_alpha": 0},
            {"voltage_scale_v": .1},
            {"branches": [{**B[1], "direction": "UP"}, B[0]]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                _prepare({**PLAN, **change}, train_for())
        rows = [{**r, "current_a": None} if r["branch_id"] == "negative" else r for r in train_for()]
        with self.assertRaisesRegex(ValueError, "lacks labeled support"):
            _prepare(PLAN, rows)

    def test_masked_training_knot_never_treated_as_zero(self):
        rows = train_for()
        rows[0]["current_a"] = None
        prep = _prepare(PLAN, rows)
        self.assertEqual(len(prep[-2]), 23)
        # Distinguish an actual observed zero from a null.
        rows[0]["current_a"] = 0
        self.assertEqual(len(_prepare(PLAN, rows)[-2]), 24)

    def test_reordered_predictions_are_not_used(self):
        def dishonor(binary, args):
            self.fake_native(binary, args)
            if args[0] == "predict":
                p = Path(args[args.index("--out") + 1])
                p.write_text(p.read_text().replace("\n1,", "\n0,"))
        with self.assertRaisesRegex(ValueError, "order/count"):
            run(Path("native"), blob(PLAN), blob(train_for()), invoke=dishonor)

    @unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set locally built native binary")
    def test_real_cli_and_outer_model_domain(self):
        p = {**PLAN, "fold_id": "process:p2"}
        o = run(Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(), blob(p), blob(train_for(p)))
        self.assertEqual(o["held_outside_train_marginal_feature_range"], ["d4", "d5"])
        self.assertEqual(len(o["rows"]), 24)
        self.assertLess(o["fits"]["ridge_branch_interactions"]["fitted_model_bytes"], 2_500)
        self.assertNotEqual(o["rows"][2]["current_a"], o["rows"][14]["current_a"])
        for i in range(0, 24, 6):
            self.assertGreater(o["rows"][i+2]["current_a"], 0)
            self.assertLess(o["rows"][i+5]["current_a"], 0)
