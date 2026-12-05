from itertools import combinations_with_replacement, product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_first_hit_read_age import audit


def plan(hit=(0,1), ap=(2,3), valid=(1,3), support=None):
    return {"hit": None if hit is None else list(hit), "aperture": None if ap is None else list(ap),
            "valid_age": list(valid), "clock": "SHARED_CONSTANT_SAME_ROUTE" if support is None else
            "DECLARED_DIFFERENTIAL_SUPPORT", "read_minus_hit_clock": support}


class FirstHitAgeTests(unittest.TestCase):
    def test_exact_closed_endpoints_and_pre_hit(self):
        self.assertEqual(audit(plan())["status"], "ALL_AGES_ADMITTED")
        result = audit(plan(hit=(1,4), ap=(3,4), valid=(1,2)))
        self.assertEqual(result["age_support"], [["-1","3"]])
        self.assertTrue(result["possibly_pre_hit"])
        self.assertEqual(result["status"], "SOME_AGES_ADMITTED")

    def test_disconnected_clock_no_hull(self):
        r = audit(plan(hit=(0,0), ap=(0,0), valid=(1,1), support=[[0,0],[2,2]]))
        self.assertEqual(r["age_support"], [["0","0"],["2","2"]])
        self.assertEqual(r["status"], "NO_AGE_ADMITTED")

    def test_absence_not_failure_and_bad_clock(self):
        r = audit({**plan(hit=None), "clock":"UNKNOWN"})
        self.assertEqual(r["missing"], ["FIRST_HIT_BRACKET", "CLOCK_RELATION"])
        self.assertIsNone(r["age_support"])
        for p in ({**plan(), "read_minus_hit_clock":[[0,0]]}, plan(valid=(-1,1)),
                  plan(support=[]), plan(hit=(3,2))):
            with self.assertRaises(ValueError):
                audit(p)

    def test_integer_box_enumeration(self):
        intervals = tuple(combinations_with_replacement(range(-1,3), 2))
        for h,r,c in product(intervals,repeat=3):
            got = audit(plan(hit=h, ap=r, valid=(0,2), support=[list(c)]))
            ages = {a-b+d for a,b,d in product(*(range(x,y+1) for x,y in (r,h,c)))}
            status = ("ALL_AGES_ADMITTED" if ages <= {0,1,2} else
                      "SOME_AGES_ADMITTED" if ages & {0,1,2} else "NO_AGE_ADMITTED")
            self.assertEqual(got["age_support"], [list(map(str,(min(ages),max(ages))))])
            self.assertEqual(got["status"], status)

    def test_externally_pinned_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plan.json"
            raw = json.dumps(plan()).encode()
            p.write_bytes(raw)
            cmd = [sys.executable,"-m","tools.audit_first_hit_read_age",str(p),
                   "--expected-plan-sha256",hashlib.sha256(raw).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd,capture_output=True,check=True).stdout)["status"],
                             "ALL_AGES_ADMITTED")
            p.write_bytes(raw + b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
