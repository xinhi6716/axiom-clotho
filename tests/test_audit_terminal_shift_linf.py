from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_terminal_shift_linf import audit


def receipt(a,b,w,shift,limit="0",gap="20"):
    def convert(z):
        return [list(map(str,p)) for p in z]
    return dict(observed_a=convert(a),observed_b=convert(b),window_s=list(map(str,w)),
                offset_s=list(map(str,shift)),max_gap_a_s=str(gap),max_gap_b_s=str(gap),
                max_linf_v=str(limit))


def linear(points,t):
    for (a,p),(b,q) in zip(points,points[1:]):
        if a<=t<=b:
            return p+(q-p)*Q(t-a,b-a)
    raise AssertionError((points,t))


def exact_oracle(a,b,w,shift):
    lo,hi=shift
    l,r=w
    fixed=[l,r]+[x for x,_ in a if l<x<r]
    cuts=sorted({lo,hi}|{t-s for t in fixed for s,_ in b if lo<t-s<hi})
    def signed(o, knots):
        ts=fixed+[s+o for s in knots]
        return [linear(a,t)-linear(b,t-o) for t in ts]
    def at(o):
        return max(map(abs,signed(o,[s for s,_ in b if l<s+o<r])))
    candidates=set(cuts)
    for x,y in zip(cuts,cuts[1:]):
        knots=[s for s,_ in b if l<s+(x+y)/2<r]
        v0=signed(x,knots)
        v1=signed(y,knots)
        lines=list(zip(v0+[-v for v in v0],v1+[-v for v in v1]))
        for (a0,a1),(b0,b1) in combinations(lines,2):
            if a1-a0!=b1-b0:
                q=(b0-a0)/(a1-a0-b1+b0)
                if 0<q<1:
                    candidates.add(x+(y-x)*q)
    return min(map(at,candidates)),max(map(at,candidates)),at


class TestShift(unittest.TestCase):
    def test_equal_means_do_not_match(self):
        a=[(0,"0.2"),(4,"0.2")]
        b=[(0,"0.2"),(1,"0.22"),(2,"0.2"),(3,"0.18"),(4,"0.2")]
        got=audit(receipt(a,b,(0,4),(0,0),limit="0.01"))
        self.assertEqual((got["status"],got["linf_v"]),("FAIL",["1/50","1/50"]))

    def test_interior_best_certifies_contingency(self):
        a=[(0,0),(1,1)]
        b=[(-2,-2),(2,2)]
        got=audit(receipt(a,b,(0,1),(-1,1),limit="0"))
        self.assertEqual(got["status"],"HOLD")
        self.assertEqual(got["linf_v"],["0","1"])
        self.assertEqual(got["offset_witness_s"],["0","-1"])
        self.assertEqual(audit(receipt(a,b,(0,1),(-1,1),limit="1"))["status"],"PASS")

    def test_swept_gap_or_truncation_never_silently_drops_offset(self):
        a=[(0,0),(1,1)]
        for b,gap in (([(0,0),(2,2)],20),([(-2,-2),(0,0),(2,2)],1)):
            got=audit(receipt(a,b,(0,1),(-1,1),limit="9",gap=gap))
            self.assertEqual(got,{"status":"HOLD","reason":"INCOMPLETE_SWEPT_TRACE_SUPPORT"})

    def test_signed_nonaligned_random_exact_vertex_oracle(self):
        rng=random.Random(1817)
        for i in range(210):
            ka=sorted(rng.sample(range(-2,7),rng.randint(1,5)))
            kb=sorted(rng.sample(range(-2,7),rng.randint(1,5)))
            a=[(Q(x),Q(rng.randint(-7,10),rng.randint(1,4))) for x in [-3,*ka,7]]
            b=[(Q(x),Q(rng.randint(-7,10),rng.randint(1,4))) for x in [-3,*kb,7]]
            cutoff=Q(rng.randint(-1,2),2)
            shift=(Q(-1),cutoff)
            w=(Q(0),Q(4))
            got=audit(receipt(a,b,w,shift))
            mn,mx,at=exact_oracle(a,b,w,shift)
            self.assertEqual(list(map(Q,got["linf_v"])),[mn,mx],i)
            self.assertEqual([at(Q(v)) for v in got["offset_witness_s"]],[mn,mx],i)

    def test_cli_requires_exact_raw_pin(self):
        tool=Path(__file__).resolve().parents[1]/"tools"/"audit_terminal_shift_linf.py"
        data=receipt([(0,0),(1,0)],[(-1,0),(2,0)],(0,1),(-1,1))
        raw=json.dumps(data).encode()
        with TemporaryDirectory() as d:
            p=Path(d)/"receipt"
            p.write_bytes(raw)
            cmd=[sys.executable,str(tool),str(p),"--expected-sha256",sha256(raw).hexdigest()]
            res=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(res.returncode,0,res.stdout)
            self.assertEqual(json.loads(res.stdout)["status"],"PASS")
            p.write_bytes(raw+b" ")
            res=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(res.returncode,2,res.stdout)
            self.assertIn("SHA-256",json.loads(res.stdout)["reason"])
