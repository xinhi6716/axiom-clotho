from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import audit_saved_ridge_shared_input_box as box

from tools.audit_saved_ridge_shared_input_box import audit
from tools.predict_curve_from_saved_ridge import FORMAT, predict_saved, query_number


def fixture():
    grid = [{"branch": "forward", "voltage": "1/10"},
            {"branch": "return", "voltage": "1/10"},
            {"branch": "return", "voltage": "1/5"}]
    a = {"format": FORMAT, "features": [{"name": "w", "scale": "2"},
                                       {"name": "t", "scale": "3"}],
         "grid": grid,
         "weights": [{"intercept": "5", "coefficients": ["20", "-3"]},
                     {"intercept": "6", "coefficients": ["20", "-3"]}, None]}
    b = {"features": ["w", "t"], "device_boxes": [{"device_id": "01", "lo": [0, "1/3"],
                                                   "hi": [1, "1/3"]}],
         "contrasts": [{"id": "read-window", "first": grid[0], "second": grid[1]}]}
    return a, b


class SharedInputBox(unittest.TestCase):
    def test_shared_physical_vector_cancellation(self):
        a, b = fixture()
        row = audit(a, b)["rows"][0]
        self.assertEqual((row["lower"], row["upper"], row["sign"]), ("1", "1", "POSITIVE"))
        self.assertEqual(row["argmin"], ["0", "1/3"])
        self.assertEqual(row["argmax"], ["0", "1/3"])
        preds = predict_saved(a, {"features": b["features"], "rows": [
            {"device_id": "x0", "x": [0, "1/3"]}, {"device_id": "x1", "x": [1, "1/3"]}]})["curves"]
        self.assertEqual(Fraction(preds[0]["curve"][1]) - Fraction(preds[1]["curve"][0]), -9)
        self.assertEqual(Fraction(preds[1]["curve"][1]) - Fraction(preds[0]["curve"][0]), 11)

    def test_matches_exhaustive_vertices_and_replays_witnesses(self):
        for u, v in product((-2, 0, 3), repeat=2):
            a, b = fixture()
            a["weights"][1]["coefficients"] = [str(20 + u), str(-3 + v)]
            b["device_boxes"][0].update(lo=["-1/2", "-2"], hi=["3/2", "7/6"])
            result = audit(a, b)["rows"][0]

            def value(x):
                q = {"features": b["features"], "rows": [{"device_id": "X", "x": x}]}
                first, second, _ = predict_saved(a, q)["curves"][0]["curve"]
                return Fraction(second) - Fraction(first)

            points = product(*zip(b["device_boxes"][0]["lo"], b["device_boxes"][0]["hi"]))
            values = [value(list(x)) for x in points]
            self.assertEqual(Fraction(result["lower"]), min(values))
            self.assertEqual(Fraction(result["upper"]), max(values))
            self.assertEqual(value(result["argmin"]), min(values))
            self.assertEqual(value(result["argmax"]), max(values))

    def test_large_decimal_corner_roundtrips_through_saved_prediction(self):
        a, b = fixture()
        a["weights"][1]["coefficients"][0] = "22"
        b["device_boxes"][0].update(lo=["-100000e+36", 0],
                                    hi=[Decimal("9" * 36 + "e+36"), 0])
        row = audit(a, b)["rows"][0]
        for key, bound, expected in (("argmin", "lower", -10**41),
                                      ("argmax", "upper", (10**36 - 1) * 10**36)):
            with self.subTest(corner=key):
                self.assertEqual(row[key][0], str(expected))
                first, second, _ = predict_saved(a, {"features": b["features"], "rows": [
                    {"device_id": "witness", "x": row[key]}
                ]})["curves"][0]["curve"]
                self.assertEqual(Fraction(second) - Fraction(first), expected + 1)
                self.assertEqual(Fraction(row[bound]), expected + 1)

    def test_expanded_integer_only_admits_values_already_in_decimal_domain(self):
        for digits in ("1" + "0" * 40, "9" * 36 + "0" * 36):
            for sign in ("", "-"):
                expanded = sign + digits
                coefficient = digits.rstrip("0")
                exponent = len(digits) - len(coefficient)
                # Shift within the mantissa if the canonical exponent is wider.
                excess = max(0, exponent - 36)
                original = Decimal(sign + coefficient + "0" * excess + f"e+{exponent - excess}")
                self.assertEqual(query_number(expanded), query_number(original))
        for invalid in ("9" * 41, "9" * 37 + "0" * 4, "1" + "0" * 72,
                        "0" + "1" + "0" * 40, "+" + "1" + "0" * 40,
                        "1" + "0" * 40 + "/1"):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "bounded"):
                query_number(invalid)

    def test_artifact_grid_voltage_identity_can_exceed_feature_grammar(self):
        a, b = fixture()
        # These voltages would collapse to the same binary float, but select
        # different fitted coordinates on the same branch.
        a["grid"][0].update(branch="return", voltage=f"1/{10**50 + 1}")
        a["grid"][1]["voltage"] = f"1/{10**50 + 3}"
        first = a["grid"][0]["voltage"]
        self.assertEqual(float(Fraction(first)), float(Fraction(a["grid"][1]["voltage"])))
        row = audit(a, deepcopy(b))["rows"][0]
        self.assertEqual((row["lower"], row["upper"], row["sign"]), ("1", "1", "POSITIVE"))

        q = {"features": b["features"], "rows": [{"device_id": "witness", "x": row["argmax"]}]}
        replay = predict_saved(a, q)
        self.assertEqual(replay["grid"], a["grid"])
        lo, hi, _ = replay["curves"][0]["curve"]
        self.assertEqual(Fraction(hi) - Fraction(lo), Fraction(row["upper"]))

        missing = deepcopy(b)
        missing["contrasts"][0]["first"]["voltage"] = f"1/{10**50 + 2}"
        with self.assertRaises(ValueError):
            audit(a, missing)
        not_a_feature = deepcopy(b)
        not_a_feature["device_boxes"][0]["lo"][0] = first
        with self.assertRaisesRegex(ValueError, "bounded exact query number"):
            audit(a, not_a_feature)

    def test_missing_fit_is_not_zero_and_unknown_coordinate_fails(self):
        a, b = fixture()
        b["contrasts"][0]["second"] = a["grid"][2]
        row = audit(a, b)["rows"][0]
        self.assertEqual(row["status"], "HOLD_UNFITTED_COORDINATE")
        self.assertIsNone(row["lower"])
        self.assertIsNone(row["argmax"])
        b["contrasts"][0]["second"] = {"branch": "return", "voltage": "2"}
        with self.assertRaisesRegex(ValueError, "not present"):
            audit(a, b)

    def test_same_endpoint_zero_reversed_bounds_and_schema_mismatches(self):
        a, b = fixture()
        b["contrasts"][0]["second"] = b["contrasts"][0]["first"]
        self.assertEqual(audit(a, b)["rows"][0]["sign"], "ZERO")
        invalid = [dict(b, features=["t", "w"]), dict(b, device_boxes=b["device_boxes"] * 2),
                   dict(b, contrasts=b["contrasts"] * 2)]
        rev = deepcopy(b)
        rev["device_boxes"][0]["lo"][0] = 10
        invalid.append(rev)
        for bad in invalid:
            with self.assertRaises(ValueError):
                audit(a, bad)

    def test_sparse_contrast_caps_charge_actual_differences_and_all_output_rows(self):
        a, b = fixture()
        names = [f"x{i}" for i in range(12)]
        a["features"] = [{"name": name, "scale": "2"} for name in names]
        a["weights"][0]["coefficients"] = ["2"] * 12
        a["weights"][1]["coefficients"] = ["2"] * 11 + ["-2"]
        b["features"] = names
        b["device_boxes"] = [
            {"device_id": f"d{i:03}", "lo": [0] * 12, "hi": [1] * 12} for i in range(120)
        ]
        first, second, unfitted = a["grid"]
        b["contrasts"] = [
            {"id": "difference", "first": first, "second": second},
            *[{"id": f"same{i:02}", "first": first, "second": first} for i in range(49)],
            *[{"id": f"hold{i:02}", "first": first, "second": unfitted} for i in range(50)],
        ]
        self.assertGreater(120 * 100 * 12, box.MAX_WORK)
        with patch.object(box, "MAX_WORK", 120):
            rows = audit(a, b)["rows"]
        self.assertEqual(len(rows), 12_000)
        self.assertEqual((rows[0]["lower"], rows[0]["upper"]), ("-1", "1"))
        self.assertEqual(rows[0]["argmin"], ["0"] * 11 + ["1"])
        self.assertEqual(rows[0]["argmax"], ["0"] * 12)
        self.assertEqual(rows[1]["status"], "HOLD_UNFITTED_COORDINATE")
        self.assertEqual(rows[51]["argmin"], ["0"] * 12)
        with patch.object(box, "MAX_WORK", 119):
            with self.assertRaisesRegex(ValueError, "work budget"):
                audit(a, b)
        with patch.object(box, "MAX_ROWS", 11_999):
            with self.assertRaisesRegex(ValueError, "output row budget"):
                audit(a, b)
        b["device_boxes"][0]["lo"][0] = 2  # canceled feature still needs valid bounds
        with self.assertRaisesRegex(ValueError, "lower bound"):
            audit(a, b)

    def test_both_actual_byte_pins_and_cli_no_output_on_failure(self):
        a, b = fixture()
        a["grid"][0]["voltage"] = f"1/{10**50 + 1}"
        with tempfile.TemporaryDirectory() as tmp:
            artifact, plan = Path(tmp) / "model.json", Path(tmp) / "box.json"
            for value, path in ((a, artifact), (b, plan)):
                path.write_text(json.dumps(value))
            cmd = [sys.executable, "-m", "tools.audit_saved_ridge_shared_input_box",
                   str(artifact), str(plan), "--expected-artifact-sha256",
                   sha256(artifact.read_bytes()).hexdigest(), "--expected-plan-sha256",
                   sha256(plan.read_bytes()).hexdigest()]
            good = subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(good.stdout)["contrast_direction"], "SECOND_MINUS_FIRST")
            for path in (artifact, plan):
                raw = path.read_bytes()
                path.write_bytes(raw + b"\n")
                bad = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, "")
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
