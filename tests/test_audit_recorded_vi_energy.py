from fractions import Fraction as F
from itertools import product
import json
import subprocess
import sys
import unittest

from tools.audit_recorded_vi_energy import audit, segment_energy


class TestRecordedEnergy(unittest.TestCase):
    def payload(self, rows):
        return {"pairing":"EXTERNALLY_ESTABLISHED_COMMON_TIMEPOINTS",
                "ordered_time_voltage_current_samples": [list(map(str,r)) for r in rows]}

    def test_both_endpoint_powers_zero_but_positive_energy(self):
        r = audit(self.payload([(5,0,1),(6,1,0)]))
        self.assertEqual(r["signed_energy_j"],"1/6")
        self.assertEqual(r["endpoint_power_trapezoid_minus_exact_j"],"-1/6")

    def test_dual_and_repeated_roots(self):
        r = audit(self.payload([(0,-1,2),(1,2,-1)]))
        self.assertEqual((r["signed_energy_j"],r["positive_energy_j"],
                          r["negative_energy_magnitude_j"],r["absolute_energy_j"]),
                         ("-1/2","1/18","5/9","11/18"))
        r = audit(self.payload([(0,-1,-1),(1,1,1)]))
        self.assertEqual(r["signed_energy_j"],"1/3")
        self.assertEqual(r["negative_energy_magnitude_j"],"0")

    def test_signed_simpson_matches_primitive(self):
        for v0,i0,v1,i1 in product(map(F,range(-3,4)),repeat=4):
            dt = F(3,5)
            pos,neg,bias = segment_energy(v0,i0,v1,i1,dt)
            exact = dt*(v0*i0+(v0+v1)*(i0+i1)+v1*i1)/6
            self.assertEqual(pos-neg,exact)
            self.assertEqual(dt*(v0*i0+v1*i1)/2-exact,bias)

    def test_bad_pairing_missing_or_tied_reject(self):
        r = self.payload([(0,0,1),(1,1,0)])
        r["pairing"] = "MATCHING_LABELS_ONLY"
        for bad in (r,self.payload([(0,0,1),(0,1,0)]),
                    self.payload([(0,0,1),(1,1,None)])):
            with self.assertRaises(ValueError):
                audit(bad)

    def test_cli_fail_closed_on_duplicate_key(self):
        c = [sys.executable,"-m","tools.audit_recorded_vi_energy","/dev/stdin"]
        p = subprocess.run(c,input='{"pairing":1,"pairing":2}',capture_output=True,text=True)
        self.assertEqual(p.returncode,2)
        self.assertFalse(p.stdout)
        p = subprocess.run(c,input=json.dumps(self.payload([(0,0,1),(1,1,0)])),capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertEqual(json.loads(p.stdout)["signed_energy_j"],"1/6")
