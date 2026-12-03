import io
import json
from fractions import Fraction as F
from random import Random
import unittest
from unittest.mock import patch

from tools import audit_paired_current_affine as affine


def receipt(a, b, g=(1,3), c=(-2,2), tol=0):
    def arm(x):
        return {"samples":[list(map(str, row)) for row in x],"max_adjacent_gap_s":1}
    return {"time_basis":"EXTERNALLY_ESTABLISHED_COMMON_CLOCK","window_s":[0,1],
            "arm_a":arm(a),"arm_b":arm(b),"gain_b":list(map(str,g)),
            "offset_b_a":list(map(str,c)),"max_squared_integral_a2s":str(tol)}


def pin(r):
    return affine.policy_sha256(r["gain_b"],r["offset_b_a"],r["max_squared_integral_a2s"])


def evaluate(r):
    return affine.audit(r, expected_policy_sha256=pin(r))


def oracle(a,b,gl,gh,cl,ch):
    knots=sorted({t for rows in (a,b) for t,_ in rows})
    def interp(rows,t):
        l,x=rows[0]
        for r,y in rows[1:]:
            if l<=t<=r:
                return x+(y-x)*(t-l)/(r-l)
            l,x=r,y
        raise AssertionError("missing test support")
    def integrate(f):
        return sum((r-l)*(f(l)+4*f((l+r)/2)+f(r))/6 for l,r in zip(knots,knots[1:]))
    ma,mb=map(lambda rs:integrate(lambda t:interp(rs,t)),(a,b))
    def score(g,c):
        return integrate(lambda t:(interp(a,t)-g*interp(b,t)-c)**2)
    def profile(g):
        return score(g,max(cl,min(ch,ma-g*mb)))
    cuts={gl,gh}
    if mb:
        cuts|={g for c in (cl,ch) if gl < (g:=(ma-c)/mb) < gh}
    cuts=sorted(cuts)
    values=[profile(g) for g in cuts]
    for l,r in zip(cuts,cuts[1:]):
        x,y,z=profile(l),profile((l+r)/2),profile(r)
        q=2*(z+x-2*y)
        lin=z-x-q
        if q>0 and 0 < (s:=-lin/(2*q)) < 1:
            values.append(x+lin*s+q*s*s)
    return min(values),max(score(g,c) for g in (gl,gh) for c in (cl,ch)),score


class AffineCurrentTest(unittest.TestCase):
    def test_shared_interior_calibration_and_rank_one_degeneracy(self):
        r=receipt([(0,1),(1,3)],[(0,0),(1,1)],(1,3),(0,2),"1/3")
        got=evaluate(r)["complete_window_mismatch"]
        self.assertEqual(got["minimum_calibration"],["2","1"])
        self.assertEqual(got["maximum_calibration"],["1","0"])
        self.assertEqual(got["squared_integral_bounds_a2s"],["0","7/3"])
        self.assertEqual(got["decision"],"CALIBRATION_SENSITIVE")
        r=receipt([(0,2),(1,2)],[(0,1),(1,1)],(1,3),(-1,1),4)
        got=evaluate(r)["complete_window_mismatch"]
        self.assertEqual(got["squared_integral_bounds_a2s"],["0","4"])
        self.assertEqual(got["minimum_calibration"],["1","1"])
        self.assertEqual(got["decision"],"ALL_CALIBRATIONS_MATCH")

    def test_seeded_asynchronous_profile_oracle(self):
        rng=Random(53433)
        for k in range(640):
            a=[(t,F(rng.randint(-4,4),3)) for t in (F(0),F(1,3),F(1))]
            b=[(t,F(rng.randint(-4,4),3)) for t in (F(0),F(2,3),F(1))]
            gl,gh=F(1,rng.randint(1,4)),F(rng.randint(1,4))
            cl,ch=sorted(F(rng.randint(-5,5),2) for i in range(2))
            r=receipt(a,b,(gl,gh),(cl,ch))
            out=evaluate(r)["complete_window_mismatch"]
            lo,hi,score=oracle(a,b,gl,gh,cl,ch)
            self.assertEqual(out["squared_integral_bounds_a2s"],list(map(str,(lo,hi))),k)
            for key,expected in (("minimum_calibration",lo),("maximum_calibration",hi)):
                g,c=map(F,out[key])
                self.assertTrue(gl<=g<=gh and cl<=c<=ch)
                self.assertEqual(score(g,c),expected)

    def test_pin_gap_and_cli(self):
        r=receipt([(0,1),(1,3)],[(0,0),(1,1)],(1,3),(0,2),3)
        old=pin(r)
        with self.assertRaises(ValueError):
            affine.audit(dict(r,offset_b_a=[0,1]),expected_policy_sha256=old)
        with self.assertRaises(ValueError):
            evaluate(dict(r,gain_b=[0,1]))
        self.assertEqual(pin(dict(r,gain_b=["1.00",3])),old)
        def cli(raw,sha):
            with patch.object(affine.sys,"argv",["audit","--expected-policy-sha256",sha]), \
                 patch.object(affine.sys,"stdin",io.TextIOWrapper(io.BytesIO(raw))), \
                 patch("sys.stdout",new_callable=io.StringIO) as out, \
                 patch("sys.stderr",new_callable=io.StringIO):
                rc=affine.main()
                return rc,json.loads(out.getvalue()) if out.getvalue() else None
        self.assertEqual(cli(json.dumps(r).encode(),old)[0],0)
        self.assertEqual(cli(b'{"a":1,"a":2}',old)[0],2)
        r["arm_a"]["max_adjacent_gap_s"]="3/4"
        rc,out=cli(json.dumps(r).encode(),old)
        self.assertEqual(rc,1)
        self.assertFalse(out["complete_window"])
        self.assertIsNone(out["complete_window_mismatch"])


if __name__=="__main__":
    unittest.main()
