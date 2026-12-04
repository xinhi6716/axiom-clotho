import copy
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_saved_ridge_semantic_equivalence as audit
from tools.predict_curve_from_saved_ridge import FORMAT, predict_saved


def fixture():
    return {
        "format": FORMAT,
        "features": [{"name": "y", "scale": "5/2"}, {"name": "x", "scale": "3"}],
        "grid": [{"branch": "out", "voltage": "1"}, {"branch": "back", "voltage": "-1/2"}],
        "weights": [{"intercept": "2", "coefficients": ["4", "5"]}, None],
    }


class SavedRidgeEquivalenceTests(unittest.TestCase):
    def test_compensated_reorder(self):
        a = fixture()
        b = {
            "format": FORMAT,
            "features": [{"name": "x", "scale": "6"}, {"name": "y", "scale": "5/4"}],
            "grid": a["grid"][::-1],
            "weights": [None, {"intercept": "2", "coefficients": ["10", "2"]}],
        }
        r = audit.compare(a, b)
        self.assertEqual(r["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
        self.assertFalse(r["same_feature_order"])
        self.assertFalse(r["same_grid_order"])
        self.assertEqual(r["differing_coordinates"], [])
        self.assertIsNone(r["witness"])
        for x, y in itertools.product(range(-2, 3), repeat=2):
            qa = {"features": ["y", "x"], "rows": [{"device_id": "q", "x": [y, x]}]}
            qb = {"features": ["x", "y"], "rows": [{"device_id": "q", "x": [x, y]}]}
            self.assertEqual(predict_saved(a, qa)["curves"][0]["curve"],
                             predict_saved(b, qb)["curves"][0]["curve"][::-1])

    def test_slope_witness_uses_first_different_axis_in_name_order(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"][0]["coefficients"] = ["6", "9"]
        w = audit.compare(a, b)["witness"]
        self.assertEqual(w, {"coordinate": {"branch": "out", "voltage": "1"},
                             "x_by_feature": {"x": 1, "y": 0}, "left": "11/3", "right": "5",
                             "left_replay": "REPLAY_CONFIRMED", "right_replay": "REPLAY_CONFIRMED"})

    def test_mask_change_is_not_zero_and_precedes_intercept_by_coordinate(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"] = [{"intercept": "0", "coefficients": ["0", "0"]},
                        {"intercept": "0", "coefficients": ["0", "0"]}]
        r = audit.compare(a, b)
        self.assertEqual([c["branch"] for c in r["differing_coordinates"]], ["back", "out"])
        self.assertIsNone(r["witness"]["left"])
        self.assertEqual(r["witness"]["right"], "0")
        self.assertEqual(r["witness"]["x_by_feature"], {"x": 0, "y": 0})

    def test_intercept_difference_has_zero_witness(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"][0]["intercept"] = "-3/2"
        w = audit.compare(a, b)["witness"]
        self.assertEqual((w["left"], w["right"]), ("2", "-3/2"))
        self.assertEqual(w["x_by_feature"], {"x": 0, "y": 0})

    def test_feature_and_coordinate_mismatch_has_no_affine_witness(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["features"][0]["name"] = "z"
        b["grid"][0]["voltage"] = "2"
        r = audit.compare(a, b)
        self.assertEqual(r["status"], "SCHEMA_MISMATCH")
        self.assertEqual(r["left_only_features"], ["y"])
        self.assertEqual(r["right_only_features"], ["z"])
        self.assertEqual(r["left_only_coordinates"], [{"branch": "out", "voltage": "1"}])
        self.assertIsNone(r["witness"])

    def test_distinguishes_math_from_runtime_budget(self):
        a = fixture()
        a["features"][1]["scale"] = "1/" + str(2**1800)
        a["weights"][0]["coefficients"][1] = str(2**1800)
        b = copy.deepcopy(a)
        b["weights"][0]["coefficients"][1] = "0"
        r = audit.compare(a, b)
        self.assertEqual(r["status"], "AFFINE_MAP_DIFFERENT")
        self.assertEqual(r["witness"]["left"], str(2**3600 + 2))
        self.assertEqual(r["witness"]["left_replay"], "PREDICTOR_ARITHMETIC_LIMIT")
        self.assertEqual(r["witness"]["right_replay"], "REPLAY_CONFIRMED")

    def test_equivalent_maps_do_not_promise_same_intermediate_budget(self):
        big = str(2**2047)
        a = {"format": FORMAT, "features": [{"name": n, "scale": "1"} for n in "xyz"],
             "grid": [{"branch": "out", "voltage": "1"}],
             "weights": [{"intercept": "0", "coefficients": [big, big, "-" + big]}]}
        b = copy.deepcopy(a)
        b["features"] = [b["features"][i] for i in (0, 2, 1)]
        b["weights"][0]["coefficients"] = [big, "-" + big, big]
        self.assertEqual(audit.compare(a, b)["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
        query = {"features": list("xyz"), "rows": [{"device_id": "q", "x": [1, 1, 1]}]}
        with self.assertRaisesRegex(ValueError, "arithmetic budget"):
            predict_saved(a, query)
        query["features"] = list("xzy")
        self.assertEqual(predict_saved(b, query)["curves"][0]["curve"], [big])

    def test_strict_artifact_validation(self):
        a = fixture()
        b = copy.deepcopy(a)
        b["weights"][0]["coefficients"][0] = "4/1"
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            audit.compare(a, b)

    def test_real_cli_requires_byte_pins_and_rejects_duplicate_fields(self):
        tool = Path(audit.__file__)
        with tempfile.TemporaryDirectory() as path:
            l, r = Path(path) / "l.json", Path(path) / "r.json"
            l.write_bytes(json.dumps(fixture()).encode())
            r.write_bytes(b"\n" + l.read_bytes())
            dl, dr = (sha256(p.read_bytes()).hexdigest() for p in (l, r))

            def run(rd):
                return subprocess.run([sys.executable, str(tool), str(l), str(r),
                                       "--expected-left-sha256", dl, "--expected-right-sha256", rd],
                                      capture_output=True, text=True)

            good = run(dr)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["right_sha256"], dr)
            self.assertEqual(json.loads(good.stdout)["status"], "EXACT_AFFINE_MAP_EQUIVALENT")
            bad = run(dl)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("SHA-256 mismatch", bad.stderr)
            r.write_bytes(b'{"format":"fake",' + l.read_bytes()[1:])
            bad = run(sha256(r.read_bytes()).hexdigest())
            self.assertEqual(bad.returncode, 2)
            self.assertIn("duplicate", bad.stderr)
