from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_terminal_pwl_uncertainty_match import audit

ROOT=Path(__file__).resolve().parents[1]


def tube(*values):
    return [{"t_s": t,"voltage_v":list(v)} for t,v in enumerate(values)]


def receipt(a,b,end=2,linf=2,area=3):
    return {"observed_a":a,"observed_b":b,"window_s":[0,end],
            "max_gap_a_s":2,"max_gap_b_s":2,"max_linf_v":linf,
            "max_abs_integral_vs":area}


class TestTubeMatch(unittest.TestCase):
    def test_switched_far_sign_has_exact_upper_supremum(self):
        a=[{"t_s":0,"voltage_v":[-2,0]},{"t_s":2,"voltage_v":[0,2]}]
        p=receipt(a,tube((0,0),(0,0),(0,0)))
        out=audit(p)
        self.assertEqual(out["status"],"PASS")
        self.assertEqual(out["linf_v"],["0","2"])
        self.assertEqual(out["abs_integral_vs"],["0","3"])
        p["max_abs_integral_vs"]="29/10"
        self.assertEqual(audit(p)["status"],"HOLD")

    def test_inevitable_difference_rejects_closed_tolerance(self):
        p=receipt(tube((2,3),(2,3),(2,3)),tube((0,1),(0,1),(0,1)),linf="9/10")
        out=audit(p)
        self.assertEqual(out["status"],"FAIL")
        self.assertEqual(out["linf_v"],["1","3"])
        self.assertEqual(out["abs_integral_vs"],["2","6"])

    def test_signed_means_equal_does_not_establish_waveform_match(self):
        p=receipt(tube((0,0),(0,0),(0,0),(0,0),(0,0)),
                  tube((0,0),(2,2),(0,0),(-2,-2),(0,0)),
                  end=4,linf=1,area=4)
        out=audit(p)
        self.assertEqual(out["linf_v"],["2","2"])
        self.assertEqual(out["abs_integral_vs"],["4","4"])
        self.assertEqual(out["status"],"FAIL")

    def test_no_reconnection_after_skipped_original_gap(self):
        p=receipt(tube((0,0),(0,0),(0,0)),
                  [{"t_s":0,"voltage_v":[0,0]},{"t_s":2,"voltage_v":[0,0]}])
        p["max_gap_b_s"]=1
        out=audit(p)
        self.assertEqual(out["admitted_s"],"0")
        self.assertIsNone(out["linf_v"])
        p["max_gap_b_s"]=2
        p["window_s"]=[-1,2]
        out=audit(p)
        self.assertEqual(out["admitted_s"],"2")
        self.assertIsNone(out["abs_integral_vs"])

    def test_exact_degenerate_tubes_against_independent_signed_area(self):
        rng=random.Random(303)
        for _ in range(240):
            a=[rng.randrange(-9,10) for i in range(5)]
            b=[rng.randrange(-9,10) for i in range(5)]
            ds=[Q(x-y) for x,y in zip(a,b)]
            area=Q()
            for u,v in zip(ds,ds[1:]):
                if u*v>=0:
                    area+=abs(u+v)/2
                else:
                    crossing=abs(u)/(abs(u)+abs(v))
                    area+=(crossing*abs(u)+(1-crossing)*abs(v))/2
            p=receipt(tube(*[(x,x) for x in a]),tube(*[(x,x) for x in b]),end=4)
            out=audit(p)
            self.assertEqual([Q(x) for x in out["linf_v"]],[max(map(abs,ds))]*2)
            self.assertEqual([Q(x) for x in out["abs_integral_vs"]],[area]*2)

    def test_clock_envelopes_require_strictly_ordered_knots_and_pin(self):
        p=receipt(tube((0,0),(0,0),(0,0)),tube((0,0),(0,0),(0,0)))
        q=deepcopy(p)
        q["observed_a"][1]["t_s"]=0
        with self.assertRaises(ValueError):
            audit(q)
        with TemporaryDirectory() as temp:
            file=Path(temp)/"trace.json"
            raw=json.dumps(p).encode()
            file.write_bytes(raw)
            cmd=[sys.executable,str(ROOT/"tools/audit_terminal_pwl_uncertainty_match.py"),
                 str(file),"--expected-sha256",sha256(raw).hexdigest()]
            self.assertEqual(subprocess.run(cmd,capture_output=True,check=False).returncode,0)
            file.write_bytes(raw+b" ")
            answer=subprocess.run(cmd,capture_output=True,check=False)
            self.assertEqual(answer.returncode,2)
            self.assertEqual(json.loads(answer.stdout)["status"],"HOLD")
