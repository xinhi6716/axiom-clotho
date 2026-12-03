from fractions import Fraction as F
from itertools import product
import json
import subprocess
import sys
import unittest

from tools.audit_recorded_charge import audit


class TestRecordedCharge(unittest.TestCase):
    def test_sign_cancellation_is_not_zero_transport(self):
        x = audit({"ordered_time_current_samples": [["0", "1"], ["2", "-1"]]})
        self.assertEqual(x["signed_polygon_charge_c"], "0")
        self.assertEqual(x["absolute_polygon_charge_c"], "1")
        self.assertEqual(x["positive_polygon_charge_c"], "1/2")
        self.assertEqual(x["negative_polygon_charge_magnitude_c"], "1/2")
        self.assertEqual(x["interior_zero_crossings"], 1)

    def test_split_at_zero_matches_polygon_exactly(self):
        # Insert an explicit zero before ordinary trapezoids, independently of implementation.
        for a,b,duration in product(range(-9,10),range(-9,10),range(1,5)):
            rows = [(F(0), F(a)), (F(duration), F(b))]
            if a*b < 0:
                rows.insert(1, (F(-a*duration,b-a), F(0)))
            areas = [(t1-t0)*(i1+i0)/2 for (t0,i0),(t1,i1) in zip(rows,rows[1:])]
            positive = sum(x for x in areas if x > 0)
            negative = -sum(x for x in areas if x < 0)
            got = audit({"ordered_time_current_samples": [["0",str(a)],[str(duration),str(b)]]})
            self.assertEqual(F(got["positive_polygon_charge_c"]), positive)
            self.assertEqual(F(got["negative_polygon_charge_magnitude_c"]), negative)
            self.assertEqual(F(got["absolute_polygon_charge_c"]), positive+negative)

    def test_reject_missing_reordered_duplicate_and_bad_cap(self):
        for rows in ([["3","1"],["3","2"]], [["3","1"],["2","2"]],
                     [["1","1"],["2",None]], [["1","1"],["2",2]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit({"ordered_time_current_samples": rows})
        with self.assertRaises(ValueError):
            audit({"ordered_time_current_samples":[["0","1"],["2","0"]],"max_polygon_absolute_charge_c":"-1"})

    def test_cli_limits_inclusively(self):
        command = [sys.executable,"-m","tools.audit_recorded_charge","/dev/stdin"]
        for cap, code, state in [("1",0,"POLYGON_WITHIN_CAP"),("0.9",1,"POLYGON_EXCEEDS_CAP")]:
            payload = {"ordered_time_current_samples":[["0","1"],["2","-1"]],"max_polygon_absolute_charge_c":cap}
            p = subprocess.run(command,input=json.dumps(payload),capture_output=True,text=True)
            self.assertEqual(p.returncode,code,p.stderr)
            self.assertEqual(json.loads(p.stdout)["status"],state)
