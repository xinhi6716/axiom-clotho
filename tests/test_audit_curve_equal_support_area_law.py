from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_curve_equal_support_area_law import predict


def fixture():
    plan = {"grid": [{"branch": "up", "voltage": 0},
                     {"branch": "down", "voltage": 0},
                     {"branch": "up", "voltage": 1}],
            "diameter_um": [25, 50, 100], "reference_diameter_um": 25, "min_devices": 2}
    train = {"rows": [
        {"device_id": "d1", "diameter_um": 25, "y": [-1, 0, 9]},
        {"device_id": "d2", "diameter_um": 50, "y": [-4, None, 8]},
        {"device_id": "d3", "diameter_um": 50, "y": [-4, None, None]},
        {"device_id": "d4", "diameter_um": 25, "y": [None, 2, 7]},
    ]}
    queries = {"rows": [{"device_id": f"q{d}", "diameter_um": d} for d in (25, 50, 100)]}
    return plan, train, queries


class AreaHypotheses(unittest.TestCase):
    def test_proportional_current_and_common_mask(self):
        p, t, q = fixture()
        out = predict(p, t, q)
        self.assertEqual(out["observed_training_devices"], [3, 2, 3])
        curves = {c["device_id"]: c for c in out["curves"]}
        self.assertEqual(curves["q25"]["area_law"], ["-1", "1", "6"])
        self.assertEqual(curves["q50"]["area_law"], ["-4", None, "24"])
        self.assertEqual(curves["q25"]["area_free"], ["-3", "1", "8"])
        self.assertEqual(curves["q50"]["area_free"], ["-3", None, "8"])
        self.assertEqual(curves["q100"]["area_law"], [None] * 3)
        self.assertEqual(curves["q100"]["area_free"], [None] * 3)

    def test_area_independence_is_different_hypothesis(self):
        p, t, q = fixture()
        for row in t["rows"]:
            row["y"] = [3, 3, 3]
        out = {c["device_id"]: c for c in predict(p, t, q)["curves"]}
        self.assertEqual(out["q25"]["area_free"], ["3"] * 3)
        self.assertEqual(out["q50"]["area_free"], ["3"] * 3)
        self.assertEqual(out["q25"]["area_law"], ["15/8"] * 3)
        self.assertEqual(out["q50"]["area_law"], ["15/2"] * 3)

    def test_reference_and_order_invariance(self):
        p, t, q = fixture()
        out = predict(p, t, q)
        p["reference_diameter_um"] = 50
        p["diameter_um"].reverse()
        t["rows"].reverse()
        q["rows"].reverse()
        self.assertEqual(out, predict(p, t, q))

    def test_locked_coordinate_floors_gate_both_arms_and_keep_denominator(self):
        p, t, q = fixture()
        legacy = predict(p, t, q)
        candidate = dict(p, min_same_diameter_devices=2, min_distinct_diameters=2)
        out = predict(candidate, t, q)
        self.assertEqual(legacy["observed_training_devices"], out["observed_training_devices"])
        self.assertEqual(out["observed_distinct_diameters"], [2, 1, 2])
        self.assertEqual(out["min_same_diameter_devices"], 2)
        curves = {row["device_id"]: row for row in out["curves"]}
        self.assertEqual(curves["q25"]["observed_same_diameter_devices"], [1, 2, 2])
        self.assertEqual(curves["q25"]["area_free"], [None, None, "8"])
        self.assertEqual(curves["q25"]["area_law"], [None, None, "6"])
        self.assertEqual(curves["q50"]["observed_same_diameter_devices"], [2, 0, 1])
        self.assertEqual(curves["q50"]["area_free"], ["-3", None, None])
        self.assertEqual(curves["q50"]["area_law"], ["-4", None, None])
        self.assertEqual(curves["q100"]["observed_same_diameter_devices"], [0, 0, 0])
        t["rows"].reverse()
        q["rows"].reverse()
        self.assertEqual(out, predict(candidate, t, q))

    def test_floor_validation_and_one_level_is_not_design_diversity(self):
        p, t, q = fixture()
        out = predict(dict(p, min_distinct_diameters=3), t, q)
        self.assertTrue(all(row[arm] == [None] * 3 for row in out["curves"]
                            for arm in ("area_free", "area_law")))
        for field, value in (("min_same_diameter_devices", True),
                             ("min_same_diameter_devices", 2049),
                             ("min_distinct_diameters", "2"),
                             ("min_distinct_diameters", 4)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                predict({**p, field: value}, t, q)

    def test_malformed_and_label_leakage(self):
        p, t, q = fixture()
        cases = [
            (dict(p, diameter_um=[25, "50.0", 50]), t, q),
            (dict(p, diameter_um=[25, 50, -100]), t, q),
            (dict(p, reference_diameter_um=30), t, q),
            (dict(p, min_devices=True), t, q),
            (dict(p, grid=[p["grid"][0], {"branch": "up", "voltage": "0.0"}]), t, q),
            (p, t, {"rows": [{"device_id": "d1", "diameter_um": 25}]}),
            (p, t, {"rows": [{"device_id": "q", "diameter_um": 25, "y": [1, 2, 3]}]}),
            (p, t, {"rows": [{"device_id": "q", "diameter_um": 75}]}),
            (p, {"rows": [t["rows"][0]] * 2}, q),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                predict(*args)

    def test_cli_pin_catches_byte_change(self):
        cli = Path(__file__).resolve().parents[1] / "tools/audit_curve_equal_support_area_law.py"
        with TemporaryDirectory() as tmp:
            paths, flags = [], []
            for name, f in zip(("plan", "train", "queries"), fixture(), strict=True):
                path = Path(tmp) / f"{name}.json"
                raw = json.dumps(f).encode()
                path.write_bytes(raw)
                paths.append(path)
                flags.extend([f"--expected-{name}-sha256", sha256(raw).hexdigest()])
            cmd = [sys.executable, str(cli), *map(str, paths), *flags]
            good = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["input_sha256"]["queries"], flags[-1])
            paths[-1].write_bytes(paths[-1].read_bytes() + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
