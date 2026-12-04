import copy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.predict_curve_masked_ridge import predict

TOOL = Path(__file__).resolve().parents[1] / "tools" / "predict_curve_masked_ridge.py"


def fixture():
    plan = {"features": [{"name": "process", "scale": 1}],
            "grid": [{"branch": "up", "voltage": 0}, {"branch": "down", "voltage": 0},
                     {"branch": "up", "voltage": "1/3"}],
            "alpha": 1, "min_devices": 2}
    train = {"rows": [{"device_id": "A", "x": [0], "y": [0, 10, "1/3"]},
                      {"device_id": "B", "x": [2], "y": [2, 12, None]},
                      {"device_id": "C", "x": [1], "y": [None, None, None]}]}
    query = {"rows": [{"device_id": "D", "x": [2]}]}
    return plan, train, query


class MaskedRidge(unittest.TestCase):
    def test_fit_mask_not_zero_and_keep_branches(self):
        plan, train, query = fixture()
        result = predict(plan, train, query)
        self.assertEqual(result["curves"][0]["curve"], ["3/2", "23/2", None])
        self.assertEqual(result["models"][0], {"intercept": "1/2", "coefficients": ["1/2"],
                                                "observed_devices": 2})
        self.assertEqual(result["models"][-1]["observed_devices"], 1)

    def test_query_population_cannot_modify_fit(self):
        plan, train, query = fixture()
        first = predict(plan, train, query)
        query["rows"].append({"device_id": "O", "x": [10**15]})
        train["rows"].reverse()
        second = predict(plan, train, query)
        self.assertEqual(first["models"], second["models"])
        self.assertEqual(first["curves"][0], second["curves"][0])

    def test_scale_and_regularizer_work_in_scaled_coordinates(self):
        plan, train, query = fixture()
        plan["features"][0]["scale"] = 2
        self.assertEqual(predict(plan, train, query)["curves"][0]["curve"][0], "6/5")
        plan["alpha"] = Decimal("0.25")
        self.assertEqual(predict(plan, train, query)["curves"][0]["curve"][0], "3/2")

    def test_collinear_two_features_have_finite_ridge(self):
        plan, train, query = fixture()
        plan["features"].append({"name": "copy", "scale": 1})
        for row in train["rows"] + query["rows"]:
            row["x"] *= 2
        result = predict(plan, train, query)
        self.assertEqual(result["models"][0]["coefficients"], ["1/3", "1/3"])
        self.assertEqual(result["curves"][0]["curve"][0], "5/3")

    def test_reject_leakage_and_malformed_controls(self):
        plan, train, query = fixture()
        q = copy.deepcopy(query)
        q["rows"][0]["y"] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, "fields"):
            predict(plan, train, q)
        for value in [True, "1/0", "1e100000", Decimal("Infinity"), 0.1]:
            q = copy.deepcopy(query)
            q["rows"][0]["x"] = [value]
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "bounded"):
                predict(plan, train, q)
        query["rows"][0]["device_id"] = "A"
        with self.assertRaisesRegex(ValueError, "overlap"):
            predict(plan, train, query)

    def test_cli_three_pins(self):
        with TemporaryDirectory() as d:
            args = [sys.executable, str(TOOL)]
            pins = []
            for name, value in zip(["plan", "train", "queries"], fixture(), strict=True):
                path = Path(d, name)
                raw = json.dumps(value).encode()
                path.write_bytes(raw)
                args.append(str(path))
                pins.extend([f"--expected-{name}-sha256", sha256(raw).hexdigest()])
            res = subprocess.run(args + pins, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(res.stdout)["curves"][0]["curve"], ["3/2", "23/2", None])
            Path(d, "train").write_text("{}")
            res = subprocess.run(args + pins, capture_output=True, text=True)
            self.assertEqual(res.returncode, 2)
            self.assertIn("SHA-256 mismatch", res.stderr)
