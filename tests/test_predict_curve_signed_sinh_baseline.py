from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.predict_curve_signed_sinh_baseline import predict


def plan(branches, v0=(.5, .8, 1.5)):
    return {"grid": [{"branch": b, "voltage": v} for b, v in branches],
            "v0_volts": list(v0), "min_devices": 2}


def train(rows):
    return {"rows": [{"device_id": key, "stratum": g, "y": y} for key, g, y in rows]}


def query(*rows):
    return {"rows": [{"device_id": key, "stratum": g} for key, g in rows]}


class SignedSinhBaseline(unittest.TestCase):
    def test_true_shape_and_training_only_models_in_distinct_physical_strata(self):
        grid = [("sweep", -1), ("sweep", -.5), ("sweep", 0),
                ("sweep", .5), ("sweep", 1), ("return", .25), ("return", .75)]
        p = plan(grid)
        data = []
        for g, v0, amplitude in (("thin", .5, 1e-4), ("thick", 1.5, 2e-4)):
            yy = [amplitude*math.sinh(v/v0) for _, v in grid]
            for d in range(2):
                data.append((g+str(d), g, yy))
        t = train(data)
        a = predict(p, t, query(("q1", "thin")))
        b = predict(p, t, query(("q1", "thin"), ("q2", "thick"), ("q3", "unseen")))
        self.assertEqual(a["models"], b["models"])
        self.assertEqual(a["curves"][0], b["curves"][0])
        for pred, truth in zip(b["curves"][:2], [data[0][2], data[2][2]], strict=True):
            self.assertEqual(pred["status"], ["PREDICTED"]*len(grid))
            for v, y in zip(pred["curve"], truth, strict=True):
                self.assertAlmostEqual(float(v), y, delta=abs(y)*1e-13 if y else 0)
        self.assertEqual(b["curves"][2]["curve"], [None]*len(grid))
        self.assertEqual(b["models"][0]["v0_volts"], "3/2")

    def test_macro_weight_and_masked_voltage_support(self):
        grid = [("set", -2), ("set", -1), ("set", 1), ("set", 2), ("set", 3),
                ("new-branch", 1)]
        p = plan(grid, (1,))
        s = [math.sinh(v) for _, v in grid]
        t = train([("a", "film", [-0.0, s[1], s[2], s[3], None, None]),
                   ("b", "film", [None, None, None, 3*s[3], None, None])])
        z = predict(p, t, query(("held", "film")))
        x = s[:4]
        y = [0, s[1], s[2], s[3]]
        expected = (math.fsum(a*b for a,b in zip(x,y)) / 4 + 3*s[3]**2) / (
            math.fsum(a*a for a in x) / 4 + s[3]**2)
        for v,w in zip(z["curves"][0]["curve"][:4], x, strict=True):
            self.assertAlmostEqual(float(v), w*expected, delta=2e-14)
        self.assertEqual(z["curves"][0]["status"][-2:],
                         ["OUTSIDE_TRAINING_VOLTAGE_SUPPORT", "NO_TRAINING_MODEL"])

    def test_static_constraint_naturally_fails_same_branch_sign_reversal(self):
        p = plan([("set", -1), ("set", 0), ("set", 1)])
        t = train([("a", "film", [1, 9, -1]), ("b", "film", [1, 9, -1])])
        z = predict(p, t, query(("held", "film")))
        self.assertTrue(all(float(v) == 0 for v in z["curves"][0]["curve"]))
        self.assertGreater(z["models"][0]["normalized_train_macro_mse"], .30)
        self.assertEqual(z["models"][0]["v0_volts"], "1/2")  # stable tie

    def test_group_overlap_unknown_fields_and_no_representable_candidate(self):
        p = plan([("set", -1), ("set", 1)], (.001,))
        t = train([("a", "film", [-1, 1]), ("b", "film", [-1, 1])])
        with self.assertRaisesRegex(ValueError, "overlap"):
            predict(p, t, query(("a", "another")))
        contaminated = query(("held", "film"))
        contaminated["rows"][0]["y"] = [-1, 1]
        with self.assertRaisesRegex(ValueError, "fields"):
            predict(p, t, contaminated)
        z = predict(p, t, query(("held", "film")))
        self.assertEqual(z["models"][0]["status"], "NO_REPRESENTABLE_TRAINING_SHAPE")
        self.assertEqual(z["curves"][0]["curve"], [None, None])

    def test_cli_bound_inputs_atomic_stdout(self):
        p = plan([("set", -1), ("set", 1)])
        t = train([("a", "f", [-1, 1]), ("b", "f", [-1, 1])])
        with TemporaryDirectory() as tmp:
            args = [sys.executable, "tools/predict_curve_signed_sinh_baseline.py"]
            for name, obj in (("plan", p), ("train", t), ("query", query(("z", "f")))):
                file = Path(tmp)/f"{name}.json"
                raw = json.dumps(obj).encode()
                file.write_bytes(raw)
                args.extend((f"--{name}", str(file), f"--{name}-sha256", sha256(raw).hexdigest()))
            ok = subprocess.run(args, capture_output=True, check=True)
            self.assertEqual(json.loads(ok.stdout)["curves"][0]["status"],
                             ["PREDICTED", "PREDICTED"])
            args[-1] = "0"*64
            fail = subprocess.run(args, capture_output=True)
            self.assertEqual(fail.returncode, 2)
            self.assertEqual(fail.stdout, b"")
            self.assertIn(b"pin mismatch", fail.stderr)
