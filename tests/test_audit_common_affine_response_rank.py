from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import isqrt
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_common_affine_response_rank import audit


def receipt(mat, lo=-1, hi=1):
    return json.dumps({"offset_bounds": [str(lo),str(hi)],
                       "jacobian": [[list(map(str,x)) for x in row] for row in mat]}).encode()


def go(mat,lo=-1,hi=1):
    raw = receipt(mat,lo,hi)
    return audit(raw,sha256(raw).hexdigest())


def direct(mat,lo,hi):
    # Recover coefficients by evaluation at 0 and +/-1, and test roots
    # of one nonzero polynomial by factorization rather than polynomial GCD.
    def det(i,j,k,n,x):
        a,b,c,d = [mat[r][s][0]+x*mat[r][s][1] for r,s in ((i,k),(i,n),(j,k),(j,n))]
        return a*d-b*c
    polys=[]
    for i,j in combinations(range(len(mat)),2):
        for k,n in combinations(range(len(mat[0])),2):
            z,m,p = [F(det(i,j,k,n,x)) for x in (0,-1,1)]
            a,b = (p+m)/2-z,(p-m)/2
            if a or b or z:
                polys.append((a,b,z))
    if not polys:
        return True
    a,b,c=polys[0]
    if not a:
        roots=[-c/b] if b else []
    else:
        d=b*b-4*a*c
        if d<0:
            return False
        nr,dr=isqrt(d.numerator),isqrt(d.denominator)
        if nr*nr==d.numerator and dr*dr==d.denominator:
            roots=[(-b+s*F(nr,dr))/(2*a) for s in (-1,1)]
        else:
            if any((aa,bb,cc)!=(aa,aa*b/a,aa*c/a) for aa,bb,cc in polys):
                return False
            # Root r=(-b +/- sqrt(d))/(2a) lies in [lo,hi] exactly if
            # the corresponding signed square root lies in sorted [2a*lo+b,2a*hi+b].
            l,h=sorted((2*a*lo+b,2*a*hi+b))
            return ((h>=0 and max(l,0)**2<=d<=h*h) or
                    (l<=0 and max(-h,0)**2<=d<=l*l))
    return any(lo<=x<=hi and all((aa*x+bb)*x+cc==0 for aa,bb,cc in polys) for x in roots)


class CommonAffineRankTest(unittest.TestCase):
    def test_all_minors_individually_compatible_but_joint_impossible(self):
        got=go([[(1,0),(1,0),(1,0)],[(0,0),(0,1),(1,2)]])
        self.assertTrue(got["individual_zero_feasible_for_every_minor"])
        self.assertIsNone(got["shared_zero_evidence"])
        self.assertEqual(got["common_polynomial"],["1"])

    def test_quadratic_irrational_tangent_and_degenerate(self):
        mat=[[(0,1),(2,0),(4,0)],[(1,0),(0,1),(0,2)]]
        got=go(mat,1,2)
        self.assertEqual(got["common_polynomial"],["-2","0","1"])
        self.assertEqual(got["shared_zero_evidence"]["kind"],"SIGN_CHANGE_BRACKET")
        self.assertIsNone(go(mat,0,1)["shared_zero_evidence"])
        tangent=go([[(-1,1),(0,0)],[(0,0),(-1,1)]],0,2)
        self.assertEqual(tangent["shared_zero_evidence"]["offset"],"1")
        self.assertEqual(go([[(0,0)]*3]*3,2,2)["shared_zero_evidence"]["kind"],"ALL_OFFSETS")

    def test_exact_independent_factorizations(self):
        rng=random.Random(8371)
        for j in range(1000):
            rows,cols=rng.randint(2,4),rng.randint(2,4)
            mat=[[(rng.randint(-2,2),rng.randint(-2,2)) for _ in range(cols)] for _ in range(rows)]
            if j%4==0:  # Force common roots including cases with many zero minors.
                mat=[[(-b,b) for a,b in row] for row in mat]
            if j%4==1:
                mat=[mat[0]]*rows
            lo,hi=sorted(F(rng.randint(-3,3),rng.randint(1,4)) for _ in range(2))
            self.assertEqual(go(mat,lo,hi)["shared_zero_evidence"] is not None,direct(mat,lo,hi))

    def test_cli_and_failclosed(self):
        raw=receipt([[(0,1),(0,0)],[(0,0),(1,0)]])
        tool=Path(__file__).resolve().parents[1]/"tools/audit_common_affine_response_rank.py"
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"in.json";p.write_bytes(raw)
            cmd=[sys.executable,str(tool),str(p),"--expected-sha256",sha256(raw).hexdigest()]
            got=subprocess.run(cmd,capture_output=True)
            self.assertEqual(got.returncode,0,got.stderr)
            self.assertEqual(json.loads(got.stdout)["shared_zero_evidence"]["offset"],"0")
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
        for b in (b'{"jacobian":[],"offset_bounds":["0","1"]}',
                  b'{"jacobian":[],"offset_bounds":[],"offset_bounds":[]}'):
            with self.assertRaises(ValueError):
                audit(b,sha256(b).hexdigest())


if __name__ == "__main__":
    unittest.main()
