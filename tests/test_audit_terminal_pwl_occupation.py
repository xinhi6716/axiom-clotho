import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_terminal_pwl_occupation import audit


def arm(*rows, path="AT_RISK_CONTROLLED_PWL"):
    return {"path": path, "segments": [dict(zip(("start_s", "end_s", "start_v", "end_v"), r))
                                       for r in rows]}


def plan(a, b, horizon=1):
    return {"reference_plane": "terminal", "horizon_s": horizon, "a": a, "b": b}


class PWLOccupationTest(unittest.TestCase):
    def test_equal_mean_extrema_endpoints_but_crossing(self):
        a = arm((0,"1/4",0,0),("1/4","3/4",0,1),("3/4",1,1,1))
        b = arm((0,1,0,1))
        for x,y in [(a,b),(b,a)]:
            r = audit(plan(x,y))
            self.assertEqual(r["w1_v"], "1/8")
            self.assertEqual(r["time_scaled_w1_v_s"], "1/8")

    def test_subdivision_reversal_and_triangle(self):
        a = arm((0,1,2,-2))
        b = arm((0,"1/4",-2,-1),("1/4",1,-1,2))
        c = arm((0,"1/4",-2,2),("1/4",1,2,-2))
        self.assertEqual(audit(plan(a,b))["w1_v"], "0")
        self.assertEqual(audit(plan(a,c))["w1_v"], "0")

    def test_shifts_against_analytic_ramp_oracle(self):
        for lo, hi, shift in itertools.product(range(-3, 0), range(1, 4), range(-3, 4)):
            a = arm((0,2,lo,hi))
            b = arm((0,2,lo+shift,hi+shift))
            r = audit(plan(a,b,2))
            self.assertEqual(r["w1_v"], str(abs(shift)))
            self.assertEqual(r["time_scaled_w1_v_s"], str(2*abs(shift)))
            # Distance to a point inside a ramp is mean absolute deviation.
            atom = arm((0,2,0,0))
            from fractions import Fraction
            expected = Fraction(lo**2+hi**2, 2*(hi-lo))
            self.assertEqual(audit(plan(a,atom,2))["w1_v"], str(expected))

    def test_missing_gap_overlap_discontinuity_and_provenance(self):
        good = arm((0,1,0,0))
        fixtures = [
            (None,"MISSING_TRACE"), (arm(),"MISSING_SEGMENTS"),
            (arm((0,1,None,0)),"MISSING_SEGMENT_VALUES"),
            (arm((0,"1/4",0,0),("1/2",1,0,0)),"GAP_OR_OVERLAP"),
            (arm((0,"3/4",0,0),("1/2",1,0,0)),"GAP_OR_OVERLAP"),
            (arm((0,"1/2",0,0),("1/2",1,1,1)),"VOLTAGE_DISCONTINUITY"),
            (arm((0,"1/2",0,1)),"HORIZON_MISMATCH"),
            (arm(path="DOWNSTREAM_FEEDBACK"),"DOWNSTREAM_FEEDBACK"),
            (arm(path="UNRESOLVED"),"UNRESOLVED"),
        ]
        for bad, why in fixtures:
            r = audit(plan(good,bad))
            self.assertEqual(r["hold_reasons"], {"b":why})
            self.assertIsNone(r["w1_v"])
        with self.assertRaises(ValueError):
            audit(plan(good,arm((0,0,0,1))))

    def test_cli_sha_pin(self):
        raw = json.dumps(plan(arm((0,1,0,1)),arm((0,1,1,2)))).encode()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d,"plan.json")
            p.write_bytes(raw)
            cmd = [sys.executable,"-m","tools.audit_terminal_pwl_occupation",str(p),
                   "--expected-plan-sha256",hashlib.sha256(raw).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd,capture_output=True,check=True).stdout)["w1_v"], "1")
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
