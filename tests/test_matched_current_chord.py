"""Verify the paired current gate, nonuniform weights and sharp intervals."""
import json
from pathlib import Path
from subprocess import run
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/audit_matched_current_chord.py"
HEADER = "current_a_a,current_b_a,voltage_a_v,voltage_b_v\n"
AFFINE = HEADER + "10e-6,0.000010,.050,.075\n20e-6,20e-6,.095,.135\n40e-6,40e-6,.155,.225\n"
NONLINEAR = HEADER + "10e-6,10e-6,.050,.076\n20e-6,20e-6,.095,.139\n40e-6,40e-6,.155,.241\n"


class MatchedCurrentChordTest(unittest.TestCase):
    def cli(self, data: str, bound: str):
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp) / "pair.csv"
            f.write_text(data, encoding="utf-8")
            return run([sys.executable, str(TOOL), str(f), "--voltage-error-bound-v", bound],
                       capture_output=True, text=True, timeout=15)

    def test_unequal_current_spacing_annihilates_affine_path(self):
        r = self.cli(AFFINE, "0")
        self.assertEqual(r.returncode, 0, r.stderr)
        point = json.loads(r.stdout)
        self.assertEqual(point["endpoint_weights"], ["2/3", "1/3"])
        self.assertEqual(point["path_a_chord_v"], "1/100")
        self.assertEqual(point["path_b_chord_v"], "1/100")
        self.assertEqual(point["classification"], "not_falsified")

    def test_exact_inclusive_error_interval(self):
        t = self.cli(NONLINEAR, ".0005")
        self.assertEqual(t.returncode, 0, t.stderr)
        v = json.loads(t.stdout)
        self.assertEqual(v["delta_b_minus_a_v"], "-1/500")
        self.assertEqual(v["paired_delta_interval_v"], ["-1/250", "0"])
        r = self.cli(NONLINEAR, ".00049999999999999999999999")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertEqual(json.loads(r.stdout)["classification"], "affine_path_condition_falsified")

    def test_admission_rejects_currents_that_alias_as_floats_and_nonfinite(self):
        bad = (AFFINE.replace("10e-6,0.000010", "10e-6,0.000010000000000000000001"),
               AFFINE.replace("20e-6,20e-6", "10e-6,10e-6"),
               AFFINE.replace("20e-6,20e-6", "90e-6,90e-6"),
               AFFINE.replace(".155", "NaN"), AFFINE.replace("40e-6", "1e999"),
               AFFINE + "0,0,0,0\n",
               AFFINE.replace(".095", "0"*8200), AFFINE.replace(".095", '"bad'),
               AFFINE.replace("voltage_a_v", "voltage_unspecified"))
        for data in bad:
            with self.subTest(prefix=data[:110]):
                r = self.cli(data, "0")
                self.assertEqual(r.returncode, 2)
                self.assertEqual(r.stdout, "")
        self.assertEqual(self.cli(AFFINE, "-.0001").returncode, 2)
