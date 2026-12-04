from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wgfmu_passive_load import audit


ROOT = Path(__file__).resolve().parents[1]


def toy(**edits):
    return {"drive_v": ["1/5", "1/5"], "return_v": ["0", "0"], "path_drop_v": ["0", "0"],
            "resistance_ohm": [100_000, 100_000],
            "return_current_a": ["-1/500000", "-1/500000"], "return_to_dut_sign": -1,
            "absolute_allowance_a": "0", **edits}


class WgfmuPassiveApertureTest(unittest.TestCase):
    def test_negative_instrument_direction_not_negative_dut_response(self):
        p = audit(toy())
        self.assertEqual(p["status"], "PASS")
        self.assertEqual(p["dut_voltage_v"], ["1/5", "1/5"])
        self.assertEqual(p["predicted_current_a"], ["1/500000", "1/500000"])
        self.assertEqual(p["residual_a"], ["0", "0"])
        self.assertEqual(audit(toy(return_to_dut_sign=1))["status"], "FAIL")

    def test_reference_and_fixture_drop_can_flip_naive_pass(self):
        p = audit(toy(return_v=["1/100", "1/100"], path_drop_v=["1/100", "1/100"]))
        self.assertEqual(p["status"], "FAIL")
        self.assertEqual(p["dut_voltage_v"], ["9/50", "9/50"])
        self.assertEqual(p["residual_a"], ["-1/5000000", "-1/5000000"])
        q = audit(toy(return_v=["0", "1/100"], path_drop_v=["0", "1/100"]))
        self.assertEqual(q["status"], "AMBIGUOUS")

    def test_signed_denominator_corner_and_closed_tolerance(self):
        p = audit(toy(drive_v=[-4, 2], resistance_ohm=[2, 4], return_current_a=[0, 0],
                      absolute_allowance_a=2))
        self.assertEqual(p["predicted_current_a"], ["-2", "1"])
        self.assertEqual(p["status"], "PASS")
        p = audit(toy(drive_v=[2, 3], resistance_ohm=[1, 1], return_current_a=[0, 0],
                      absolute_allowance_a=2))
        self.assertEqual(p["status"], "AMBIGUOUS")

    def test_independent_exhaustive_joint_corners(self):
        rng = Random(5101)
        for _ in range(330):
            names = ("drive_v", "return_v", "path_drop_v", "resistance_ohm", "return_current_a")
            bounds = [sorted(Q(rng.randrange(-30, 31), rng.randrange(1, 13)) for _ in range(2))
                      for _ in range(len(names))]
            bounds[3] = sorted(Q(rng.randrange(1, 30), rng.randrange(1, 13)) for _ in range(2))
            sign, tol = rng.choice((-1, 1)), Q(rng.randrange(0, 10), 4)
            inputs = {key: list(map(str, b)) for key, b in zip(names, bounds)}
            values = [(d-r-v)/ohm - sign*i for d, r, v, ohm, i in product(*bounds)]
            a = audit(toy(**inputs, return_to_dut_sign=sign, absolute_allowance_a=str(tol)))
            self.assertEqual(tuple(map(Q, a["residual_a"])), (min(values), max(values)))
            inside = [abs(v) <= tol for v in values]
            expected = ("PASS" if all(inside) else "FAIL" if
                        min(values) > tol or max(values) < -tol else "AMBIGUOUS")
            self.assertEqual(a["status"], expected)

    def test_malformed_numbers_or_unknown_fields_fail_closed(self):
        for edits in (
            {"resistance_ohm": [0, 1]}, {"drive_v": [1, 0]}, {"return_v": [0.5, 1]},
            {"absolute_allowance_a": "-1/100"}, {"return_to_dut_sign": True},
            {"path_drop_v": [1]}, {"drive_command_v": [0, 0]},
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                audit(toy(**edits))

    def test_cli_readback_and_duplicate_rejection(self):
        with TemporaryDirectory() as t:
            f = Path(t)/"aperture.json"
            f.write_text(json.dumps(toy()), encoding="utf-8")
            cmd = [sys.executable, str(ROOT/"tools/audit_wgfmu_passive_load.py"), str(f)]
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(p.returncode, 0)
            self.assertEqual(json.loads(p.stdout)["status"], "PASS")
            f.write_text(f.read_text(encoding="utf-8")[:-1] + ', "return_v":[0,0]}', encoding="utf-8")
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(p.returncode, 2)
            self.assertEqual(json.loads(p.stdout)["status"], "HOLD")


if __name__ == "__main__":
    unittest.main()
