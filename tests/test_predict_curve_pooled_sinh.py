import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.predict_curve_pooled_sinh import predict


def fixture():
    nodes = [("positive", 0.2), ("positive", 0.5), ("positive", 1.0),
             ("negative", -1.0), ("negative", -0.5), ("negative", -0.2)]
    plan = dict(grid=[dict(branch=b, voltage=v) for b, v in nodes],
                v0_volts=[0.2, 0.5, 0.8], min_devices=2, amplitude_ridge=1e-8)

    def currents(x):
        return [(2.0 + 0.5*x) * 1e-6 * math.sinh(v / 0.5) for _, v in nodes]

    train = dict(rows=[dict(device_id=f"train-{i}", features=[x], y=currents(x))
                       for i, x in enumerate([1.0, 2.0, 4.0, 5.0])])
    query = dict(rows=[dict(device_id="unseen-geometry", features=[6.0])])
    return plan, train, query, currents(6.0)


class PooledSinh(unittest.TestCase):
    def test_known_shape_and_affine_geometry_transfer(self):
        plan, train, query, expected = fixture()
        result = predict(plan, train, query)
        for model in result["models"]:
            self.assertEqual(model["v0_volts"], "1/2")
            self.assertEqual(model["amplitude_model"], "PREREAD_AFFINE_CLIPPED")
        row, = result["curves"]
        for actual, expect in zip(row["curve"], expected, strict=True):
            self.assertAlmostEqual(actual / expect, 1.0, places=6)
        self.assertEqual(row["status"], ["PREDICTED"]*6)
        self.assertEqual(row["preread_outside_marginal_training_range"], [True]*6)
        constant = predict(plan, dict(rows=[dict(r, features=[]) for r in train["rows"]]),
                           dict(rows=[dict(query["rows"][0], features=[])]))
        error = sum(abs(p-y) for p, y in zip(constant["curves"][0]["curve"], expected))
        self.assertGreater(error, 1e-5)

    def test_equal_weights_for_device_with_missing_cells(self):
        grid = [dict(branch="b", voltage=0.25), dict(branch="b", voltage=-0.25)]
        plan = dict(grid=grid, v0_volts=[0.5], min_devices=2, amplitude_ridge=1e-4)
        s = math.sinh(0.5)
        train = dict(rows=[dict(device_id="many", features=[], y=[s, -s]),
                           dict(device_id="one", features=[], y=[3*s, None])])
        query = dict(rows=[dict(device_id="new", features=[])])
        row, = predict(plan, train, query)["curves"]
        self.assertAlmostEqual(row["curve"][0], 2*s)
        self.assertAlmostEqual(row["curve"][1], -2*s)
        self.assertNotAlmostEqual(row["curve"][0], (5/3)*s)

    def test_missing_support_not_zero_and_no_voltage_extrapolation(self):
        plan, train, query, _ = fixture()
        for r in train["rows"]:
            r["y"][2:] = [None]*4
        row, = predict(plan, train, query)["curves"]
        self.assertEqual(row["status"], [
            "PREDICTED", "PREDICTED", "OUTSIDE_TRAINING_VOLTAGE_SUPPORT",
            "NO_TRAINING_MODEL", "NO_TRAINING_MODEL", "NO_TRAINING_MODEL",
        ])
        self.assertEqual(row["curve"][2:], [None]*4)

    def test_preread_projection_nonnegative(self):
        plan, train, query, _ = fixture()
        query["rows"][0]["features"] = [-100.0]
        row, = predict(plan, train, query)["curves"]
        self.assertEqual(row["curve"], [0.0]*6)

    def test_constant_is_nested(self):
        plan, train, query, _ = fixture()
        for r in train["rows"]:
            r["y"] = train["rows"][0]["y"]
        result = predict(plan, train, query)
        self.assertEqual([m["amplitude_model"] for m in result["models"]],
                         ["CONSTANT", "CONSTANT"])

    def test_fitted_details_independent_of_query_and_train_order(self):
        plan, train, query, _ = fixture()
        r = predict(plan, train, query)
        train["rows"].reverse()
        query["rows"] += [dict(device_id="other", features=[-4.0])]
        other = predict(plan, train, query)
        self.assertEqual(other["models"], r["models"])
        self.assertEqual(other["curves"][-1], r["curves"][0])

    def test_reject_leakage_bad_width_and_float_alias(self):
        plan, train, query, _ = fixture()
        variants = [
            (plan, train, dict(rows=[dict(query["rows"][0], y=[None]*6)])),
            (plan, train, dict(rows=[dict(query["rows"][0], device_id="train-0")])),
            (plan, train, dict(rows=[dict(query["rows"][0], features=[0, 1])])),
            (dict(plan, amplitude_ridge=0), train, query),
        ]
        copied = copy.deepcopy(plan)
        copied["grid"][2]["voltage"] = "0.500000000000000001"
        variants.append((copied, train, query))
        for args in variants:
            with self.subTest(args=args), self.assertRaises(ValueError):
                predict(*args)

    def test_cli_matches_python_and_pins_all_inputs(self):
        plan, train, query, _ = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            cli = [sys.executable, str(Path(__file__).resolve().parents[1] / "tools" /
                                     "predict_curve_pooled_sinh.py")]
            for k, value in zip(("plan", "train", "query"), (plan, train, query), strict=True):
                f = Path(tmp) / k
                raw = json.dumps(value).encode()
                f.write_bytes(raw)
                cli.extend(["--"+k, str(f), "--"+k+"-sha256", sha256(raw).hexdigest()])
            result = subprocess.run(cli, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout), predict(plan, train, query))
            (Path(tmp) / "query").write_text("{}")
            result = subprocess.run(cli, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("pin mismatch", result.stderr)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
