from fractions import Fraction as Q
from io import BytesIO, StringIO
from contextlib import redirect_stdout, redirect_stderr
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.audit_paired_current_gain import audit, main, policy_sha256


def make(a,b, gain=None, tolerance="1", window=None):
    return {"time_basis":"EXTERNALLY_ESTABLISHED_COMMON_CLOCK",
            "window_s":window or ["0","1"], "gain_b":gain or ["1/2","3/2"],
            "max_squared_integral_a2s":tolerance,
            "arm_a":{"samples":a, "max_adjacent_gap_s":"3"},
            "arm_b":{"samples":b, "max_adjacent_gap_s":"3"}}


def run(r):
    return audit(r, expected_policy_sha256=policy_sha256(
        r["gain_b"],r["max_squared_integral_a2s"]))


class GainAuditTest(unittest.TestCase):
    def test_interior_stationary_point_and_ties(self):
        a = [[0,1],[1,2]]
        b = [[0,1],[1,1]]
        result = run(make(a,b,["1","2"],"1/3"))["complete_window_mismatch"]
        self.assertEqual(result["squared_integral_bounds_a2s"],["1/12","1/3"])
        self.assertEqual((result["minimum_gain_b"],result["maximum_gain_b"]),("3/2","1"))
        self.assertEqual(result["decision"],"ALL_GAINS_MATCH")
        self.assertEqual(run(make(a,b,["1","2"],"1/12"))["complete_window_mismatch"][
            "decision"],"GAIN_SENSITIVE")
        self.assertEqual(run(make(a,b,["1","2"],"1/13"))["complete_window_mismatch"][
            "decision"],"NO_GAIN_MATCHES")
        self.assertEqual(run(make(a,[[0,0],[1,0]]))["complete_window_mismatch"][
            "squared_integral_bounds_a2s"],["7/3","7/3"])

    def test_coverage_and_external_pin(self):
        r = make([[0,1],[2,1]], [[0,1],[1,1]])
        pin = policy_sha256(r["gain_b"],r["max_squared_integral_a2s"])
        r["arm_a"]["max_adjacent_gap_s"]="1"
        self.assertIsNone(run(r)["complete_window_mismatch"])
        self.assertEqual(run(r)["common_admitted_s"],"0")
        r["gain_b"]=["0","2"]
        with self.assertRaises(ValueError):
            run(r)
        r["gain_b"]=["1/2","2"]
        with self.assertRaises(ValueError):
            audit(r, expected_policy_sha256=pin)
        self.assertEqual(policy_sha256(["0.5","2.00"],1),policy_sha256(["1/2","2"],"1"))

    def test_exact_reconstruction_of_quadratic_using_simpson(self):
        rng = random.Random(27162)

        def interp(rows,t):
            for (x0,y0),(x1,y1) in zip(rows,rows[1:]):
                if x0<=t<=x1:
                    return y0+(y1-y0)*(t-x0)/(x1-x0)
            raise AssertionError(t)

        for _ in range(1400):
            def rows():
                ts = [Q(-1), *sorted(rng.sample([Q(j,7) for j in range(-6,14)],4)), Q(2)]
                return [(t,Q(rng.randint(-12,12),rng.randint(1,7))) for t in ts]
            a,b=rows(),rows()
            lo,hi=Q(0),Q(1)
            cuts=sorted({lo,hi}|{t for t,_ in a+b if lo<t<hi})

            def independent(g):
                total=Q()
                for l,r in zip(cuts,cuts[1:]):
                    x,y,z=(interp(a,t)-g*interp(b,t) for t in (l,(l+r)/2,r))
                    total+=(r-l)*(x*x+4*y*y+z*z)/6
                return total

            l,h=sorted([Q(rng.randint(1,8),6),Q(rng.randint(1,8),6)])
            minus,zero,plus=map(independent,(-1,0,1))
            quad=(plus+minus-2*zero)/2
            linear=(plus-minus)/2
            inst=[l,h]
            if quad and l < -linear/(2*quad) < h:
                inst.append(-linear/(2*quad))
            expected=[min(map(independent,inst)),max(map(independent,inst))]
            raw=lambda rows:[list(map(str,r)) for r in rows]
            result=run(make(raw(a),raw(b),[str(l),str(h)]))["complete_window_mismatch"]
            self.assertEqual(result["squared_integral_bounds_a2s"],list(map(str,expected)))
            self.assertEqual(independent(Q(result["minimum_gain_b"])),expected[0])
            self.assertEqual(independent(Q(result["maximum_gain_b"])),expected[1])

    def test_cli_contract(self):
        r=make([[0,1],[1,1]],[[0,1],[1,1]],["1","1"],"0")
        pin=policy_sha256(r["gain_b"],0)
        for raw,key,status in [(json.dumps(r),pin,0),(json.dumps(r),"bad",2),
                               ('{"arm_a":0,"arm_a":0}',pin,2)]:
            with patch("sys.stdin",SimpleNamespace(buffer=BytesIO(raw.encode()))), \
                    redirect_stdout(StringIO()),redirect_stderr(StringIO()):
                self.assertEqual(main(["--expected-policy-sha256",key]),status)
        r["arm_a"]["max_adjacent_gap_s"]="1/2"
        with patch("sys.stdin",SimpleNamespace(buffer=BytesIO(json.dumps(r).encode()))), \
                redirect_stdout(StringIO()),redirect_stderr(StringIO()):
            self.assertEqual(main(["--expected-policy-sha256",pin]),1)


if __name__ == "__main__":
    unittest.main()
