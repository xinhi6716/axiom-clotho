"""Integration with real nested-PMF, rank, design and held-coverage tools."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_switch_wafer_joint_coverage as held
from tools import predict_switch_wafer_conformal as app

ROOT = Path(__file__).resolve().parents[1]


def raw(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return sha256(value).hexdigest()


def demo(n=9):
    protocol = dict(protocol_id="P", thermal_mk=298150, aperture_ns=[1, 2],
                    protocol_sha256="a"*64, planned_cells_per_wafer=2)
    p = {"grid": ["0", "1", "2"], "model_sha256": "b"*64,
         "design": {"alpha": "1/10", "protocols": [protocol], "wafers": []}, "pmfs": []}
    cal = {"observations": []}
    actual = []
    for i in range(n+2):
        role = "TRAIN" if i == 0 else "PROSPECTIVE" if i == n+1 else "CALIBRATION"
        w = f"w{i:02}"
        cells = [w+"a", w+"b"]
        p["design"]["wafers"].append(dict(role=role, wafer_id=w, lot_id="lot_"+w,
                                            protocol_id="P", planned_cell_ids=cells))
        if role == "TRAIN":
            continue
        for j, c in enumerate(cells):
            ids = {"wafer_id": w, "cell_id": c}
            p["pmfs"].append({**ids, "pmf": ["19/20", "49/1000", "1/1000"]})
            y = str(j)
            obs = {**ids, "interval": [y, y]}
            (actual if role == "PROSPECTIVE" else cal["observations"]).append(obs)
    return p, cal, actual


def run(plan, cal):
    p, c = raw(plan), raw(cal)
    return app.predict(p, digest(p), c, digest(c))


class PortableWaferWorkflowTest(unittest.TestCase):
    def test_preregistered_end_to_end_for_exact_wafer_coverage(self):
        p, cal, actual = demo()
        r = run(p, cal)
        self.assertEqual(r["status"], "CALIBRATED")
        self.assertEqual(r["calibration"]["k"], 9)
        self.assertEqual(r["calibration"]["q"], "19/20")
        self.assertEqual(r["held_plan_sha256"], digest(raw(r["held_plan"])))
        self.assertEqual([x["covered"] for x in r["held_plan"]["predictions"]],
                         [["0", "1"], ["0", "1"]])
        joined = raw({**r["held_plan"], "observations": actual})
        out = held.audit(joined, r["held_plan_sha256"], digest(joined))
        self.assertEqual(out["wafer_coverage_bounds"]["lower"], "1")
        actual[1]["interval"] = ["1", "2"]
        joined = raw({**r["held_plan"], "observations": actual})
        out = held.audit(joined, r["held_plan_sha256"], digest(joined))
        self.assertEqual(out["wafer_coverage_bounds"]["lower"], "0")
        self.assertEqual(out["wafer_coverage_bounds"]["upper"], "1")

    def test_unattainable_rank_delivers_full_not_false_point_interval(self):
        p, cal, _ = demo(8)
        r = run(p, cal)
        self.assertEqual(r["status"], "FULL_SUPPORT")
        self.assertIsNone(r["calibration"]["q"])
        self.assertTrue(all(x["covered"] == ["0", "1", "2"]
                            for x in r["held_plan"]["predictions"]))

    def test_both_seals_and_prospective_observation_scope(self):
        p, cal, actual = demo()
        a, b = raw(p), raw(cal)
        with self.assertRaises(ValueError):
            app.predict(a+b" ", digest(a), b, digest(b))
        with self.assertRaises(ValueError):
            app.predict(a, digest(a), b+b" ", digest(b))
        cal["observations"].append(actual[0])
        with self.assertRaises(ValueError):
            run(p, cal)
        cal["observations"].pop()
        cal["observations"].pop()
        with self.assertRaises(ValueError):
            run(p, cal)

    def test_lot_overlap_and_missing_pmf_fail_closed(self):
        p, cal, _ = demo()
        q = deepcopy(p)
        q["design"]["wafers"][-1]["lot_id"] = q["design"]["wafers"][1]["lot_id"]
        with self.assertRaises(ValueError):
            run(q, cal)
        p["pmfs"].pop()
        with self.assertRaises(ValueError):
            run(p, cal)

    def test_cli_prints_hold_without_a_prediction_plan(self):
        p, cal, _ = demo()
        with TemporaryDirectory() as t:
            a, b = Path(t)/"plan.json", Path(t)/"cal.json"
            a.write_bytes(raw(p))
            b.write_bytes(raw(cal))
            result = subprocess.run(
                [sys.executable, str(ROOT/"tools/predict_switch_wafer_conformal.py"),
                 str(a), str(b), "--expected-plan-sha256", "f"*64,
                 "--expected-calibration-sha256", digest(b.read_bytes())],
                capture_output=True, check=False, text=True,
            )
        self.assertEqual(result.returncode, 2)
        out = json.loads(result.stdout)
        self.assertEqual(out["status"], "HOLD")
        self.assertNotIn("held_plan", out)
