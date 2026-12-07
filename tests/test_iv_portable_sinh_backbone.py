from copy import deepcopy
import json
import math
import random
import unittest
from unittest.mock import patch

from tools.iv_portable_sinh_backbone import (
    fit_backbone, forecast_backbone, load_backbone, validate_backbone,
)
from tools.predict_curve_pooled_sinh import predict as former


def fixture():
    grid = [("pos", "1/10"), ("neg", -1), ("pos", "1/2"), ("neg", "-1/2"),
            ("pos", "3/2"), ("pos", 1), ("nil", 1)]
    plan = dict(grid=[dict(branch=b, voltage=v) for b,v in grid],
                v0_volts=["1/2", 1], amplitude_ridge=1e-8, min_devices=2)
    train = dict(rows=[dict(device_id=f"private-device-{i}", features=[x],
                            y=[1e-6*(x+5)*math.sinh(.2), -1e-5, 1e-6*(x+5)*math.sinh(1),
                               -2e-6, None, 1e-6*(x+5)*math.sinh(2), None])
                       for i,x in enumerate([-1.0, 1.0, 2.0, 3.0])])
    query = dict(rows=[dict(device_id=f"held-{i}", features=[x])
                       for i,x in enumerate([-300.0, -1.0, 2.0, 3.5])])
    return plan,train,query


class PortableBackbone(unittest.TestCase):
    def test_exact_replay_after_discard(self):
        plan,train,query = fixture()
        before = former(plan, train, query)
        raw = json.dumps(fit_backbone(plan,train), allow_nan=False).encode()
        self.assertNotIn(b"private-device", raw)
        self.assertNotIn(b"training_rows", raw)
        state = load_backbone(raw)
        self.assertEqual([m["branch"] for m in state["branches"]], ["pos", "neg", "nil"])
        self.assertEqual(state["branches"][0]["fit"]["kind"], "PREREAD_AFFINE_CLIPPED")
        self.assertEqual(state["branches"][1]["fit"]["kind"], "CONSTANT")
        train.clear()
        with patch("tools.iv_portable_sinh_backbone._fit", side_effect=AssertionError("refit")):
            after = forecast_backbone(state,query)
        self.assertEqual(json.dumps(after["curves"]), json.dumps(before["curves"]))
        self.assertEqual(after["grid"], before["grid"])
        self.assertEqual(after["curves"][0]["status"][4], "OUTSIDE_TRAINING_VOLTAGE_SUPPORT")
        self.assertEqual(after["curves"][0]["status"][-1], "NO_TRAINING_MODEL")
        self.assertIsNone(after["curves"][0]["curve"][-1])

    def test_reject_untrusted_states_and_query_labels(self):
        plan,train,query = fixture()
        state = fit_backbone(plan,train)
        raw = json.dumps(state,allow_nan=False).encode()
        with self.assertRaisesRegex(ValueError, "duplicate fitted"):
            load_backbone(raw.replace(b'"lo":',b'"lo":0,"lo":',1))
        mutations = [
            lambda s: s.update(rows=train["rows"]),
            lambda s: s.update(feature_count=True),
            lambda s: s["branches"].reverse(),
            lambda s: s["grid"][0].update(voltage="2/20"),
            lambda s: s["branches"][0]["fit"].update(shape_scale=0),
            lambda s: s["branches"][0]["fit"].update(current_scale=math.inf),
            lambda s: s["branches"][0]["fit"].update(beta=[0]),
            lambda s: s["branches"][0]["fit"].update(support=["0","1"]),
            lambda s: s["branches"][0]["fit"]["feature_stats"][0].update(center=-2),
        ]
        for edit in mutations:
            with self.subTest(edit=edit):
                modified = deepcopy(state)
                edit(modified)
                with self.assertRaises(ValueError):
                    validate_backbone(modified)
        query["rows"][0]["y"] = [None]*7
        with self.assertRaises(ValueError):
            forecast_backbone(state, query)

    def test_exact_parity_with_mixed_branch_masks_and_widths(self):
        rng = random.Random(618021)
        for attempt in range(60):
            plan,train,query = fixture()
            width = attempt % 4
            for i,row in enumerate(train["rows"]):
                row["features"] = [rng.randint(-5,5) for _ in range(width)]
                row["y"] = [None if rng.random() < .28 else (i+1)*rng.uniform(-2e-5,2e-5)
                            for _ in row["y"]]
            for row in query["rows"]:
                row["features"] = [rng.randint(-5,5) for _ in range(width)]
            old = former(plan,train,query)
            new = forecast_backbone(load_backbone(json.dumps(fit_backbone(plan,train)).encode()),
                                    query)
            self.assertEqual(json.dumps(new["curves"]), json.dumps(old["curves"]))

    def test_extended_canonical_fraction_replay(self):
        plan = dict(grid=[dict(branch="b", voltage="1e-120")],
                    v0_volts=["1e-121"], amplitude_ridge=1e-8, min_devices=2)
        train = dict(rows=[dict(device_id=f"d{i}", features=[], y=[1e-2]) for i in range(2)])
        query = dict(rows=[dict(device_id="held", features=[])])
        new = forecast_backbone(load_backbone(json.dumps(fit_backbone(plan, train)).encode()),
                                query)
        self.assertEqual(new["curves"], former(plan,train,query)["curves"])
        self.assertGreater(len(new["grid"][0]["voltage"]), 100)


if __name__ == "__main__":
    unittest.main()
