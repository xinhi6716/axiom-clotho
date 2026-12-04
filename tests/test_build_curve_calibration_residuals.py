from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.build_curve_calibration_residuals import build
from tools.fit_held_device_curve_error_band import evaluate


def fixture():
    plan = {"alpha": "1/3", "level": "P", "support": [["up", "1/3"], ["down", 0]],
            "calibration_devices": ["b", "a"], "query_device": "h"}
    frozen = {"calibration_predictions": [["b", "P", "down", "0.0", 2],
                                           ["a", "P", "up", "2/6", "-2/3"],
                                           ["a", "P", "down", 0, 0],
                                           ["b", "P", "up", "1/3", -1]],
              "query": {"device": "h", "level": "P",
                        "predictions": [["up", "2/6", "-4/3"], ["down", 0, 1]]}}
    measured = {"rows": [["a", "P", "down", "0", 0],
                          ["b", "P", "down", 0, -2],
                          ["b", "P", "up", "2/6", -1],
                          ["a", "P", "up", "1/3", "-1/3"]]}
    return plan, frozen, measured


class CalibrationResiduals(unittest.TestCase):
    def test_join_exact_signed_and_consume(self):
        p = build(*fixture())
        self.assertEqual(p["calibration_rows"], [["a", "P", "down", "0", "0"],
                                                ["a", "P", "up", "1/3", "1/3"],
                                                ["b", "P", "down", "0", "-4"],
                                                ["b", "P", "up", "1/3", "0"]])
        self.assertEqual(p["query"]["predictions"], [["down", "0", "1"], ["up", "1/3", "-4/3"]])
        result = evaluate(p)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["radius_a"], "4")
        self.assertEqual(result["intervals_a"], [["down", "0", "-3", "5"],
                                                ["up", "1/3", "-16/3", "8/3"]])

    def test_missing_and_null_never_change_roster_or_become_zero(self):
        for target in ("frozen", "measured", "query"):
            for omit in (True, False):
                p, f, m = fixture()
                rows = {"frozen": f["calibration_predictions"], "measured": m["rows"],
                        "query": f["query"]["predictions"]}[target]
                if omit:
                    rows.pop()
                else:
                    rows[-1][-1] = None
                with self.subTest(target=target, omit=omit):
                    payload = build(p, f, m)
                    self.assertEqual(payload["calibration_devices"], ["a", "b"])
                    self.assertEqual(len(payload["calibration_rows"]), 4)
                    self.assertEqual(len(payload["query"]["predictions"]), 2)
                    self.assertEqual(evaluate(payload)["status"], "HOLD")

    def test_no_test_labels_or_forged_roles(self):
        for patch in ("held_label", "unknown_device", "wrong_level", "off_grid",
                      "query_role", "query_identity", "duplicate_truth", "duplicate_prediction",
                      "duplicate_query", "duplicate_grid", "duplicate_device", "extra_field"):
            p, f, m = fixture()
            if patch == "held_label": m["rows"].append(["h", "P", "down", "0", 99])
            if patch == "unknown_device": f["calibration_predictions"][0][0] = "unknown"
            if patch == "wrong_level": m["rows"][0][1] = "Q"
            if patch == "off_grid": m["rows"][0][3] = "1/2"
            if patch == "query_role": p["query_device"] = "b"
            if patch == "query_identity": f["query"]["device"] = "not-h"
            if patch == "duplicate_truth": m["rows"].append(["a", "P", "down", "0/1", 0])
            if patch == "duplicate_prediction": f["calibration_predictions"].append(["a", "P", "up", "3/9", -1])
            if patch == "duplicate_query": f["query"]["predictions"].append(["up", "1/3", -1])
            if patch == "duplicate_grid": p["support"].append(["up", "2/6"])
            if patch == "duplicate_device": p["calibration_devices"].append("a")
            if patch == "extra_field": f["query"]["measured"] = [-1, 1]
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                build(p, f, m)

    def test_input_reordering_has_no_effect(self):
        p, f, m = fixture()
        reference = build(p, f, m)
        p["support"].reverse()
        p["calibration_devices"].reverse()
        f["query"]["predictions"].reverse()
        f["calibration_predictions"].reverse()
        m["rows"].reverse()
        self.assertEqual(build(p, f, m), reference)

    def test_cli_sha_and_real_downstream(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        with TemporaryDirectory() as td:
            work = Path(td)
            args = [sys.executable, str(tools / "build_curve_calibration_residuals.py")]
            for name, data in zip(("plan", "frozen", "measured"), fixture(), strict=True):
                path = work / name
                raw = json.dumps(data).encode()
                path.write_bytes(raw)
                args += [str(path), f"--expected-{name}-sha256", sha256(raw).hexdigest()]
            join = subprocess.run(args, check=True, capture_output=True)
            payload = work / "receipt"
            payload.write_bytes(join.stdout)
            fit = subprocess.run([sys.executable, str(tools / "fit_held_device_curve_error_band.py"),
                                  str(payload)], check=True, capture_output=True)
            self.assertEqual(json.loads(fit.stdout)["radius_a"], "4")
            original = (work / "measured").read_bytes()
            (work / "measured").write_bytes(original + b" ")
            changed = subprocess.run(args, capture_output=True)
            self.assertEqual(changed.returncode, 2)
            self.assertEqual(changed.stdout, b"")
            duplicate = b'{"rows":[],"rows":[]}'
            (work / "measured").write_bytes(duplicate)
            args[-1] = sha256(duplicate).hexdigest()
            dup_run = subprocess.run(args, capture_output=True)
            self.assertEqual(dup_run.returncode, 2)
            self.assertEqual(dup_run.stdout, b"")


if __name__ == "__main__":
    unittest.main()
