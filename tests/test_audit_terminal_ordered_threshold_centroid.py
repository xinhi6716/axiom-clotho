from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_terminal_ordered_threshold_centroid import audit


def receipt(a=None,b=None):
    pulse=["1/5","11/50","1/5","9/50","1/5"]
    return {"observed_a": a if a is not None else list(map(list,enumerate(pulse))),
            "observed_b": b if b is not None else list(map(list,enumerate(pulse[::-1]))),
            "window_s":[0,4],"split_s":2,"threshold_v":"21/100",
            "max_gap_a_s":1,"max_gap_b_s":1}


def independent(x,y,h,l,th,split):
    # Split at known roots and evaluate the resulting quadratic with exact
    # Simpson quadrature; independent of the affine moment expression.
    s,e=F(l),F(l+h)
    cuts=set([s,e])
    if s<split<e:
        cuts.add(split)
    if (x-th)*(y-th)<0:
        cuts.add(s+h*(th-x)/(y-x))
    mass=moment=early=late=dwell=F(0)
    v=lambda t: max(F(0),x+(y-x)*(t-s)/h-th)
    ordered=sorted(cuts)
    for a,b in zip(ordered,ordered[1:]):
        m=(a+b)/2
        area=(b-a)*(v(a)+4*v(m)+v(b))/6
        mass+=area
        moment+=(b-a)*(a*v(a)+4*m*v(m)+b*v(b))/6
        if b<=split:
            early+=area
        else:
            late+=area
        if v(m)>0:
            dwell+=b-a
    return mass,moment,early,late,dwell


class TestOrderedExposure(unittest.TestCase):
    def test_reversed_pulses_same_unordered_exposure(self):
        out=audit(receipt())
        a,b=out["arm_a"],out["arm_b"]
        self.assertEqual(out["status"],"BOUNDED")
        self.assertEqual((a["dwell_s"],b["dwell_s"]),("1","1"))
        self.assertEqual((a["excess_area_vs"],b["excess_area_vs"]),("1/200","1/200"))
        self.assertEqual((a["centroid_from_start_s"],b["centroid_from_start_s"]),("1","3"))
        self.assertEqual((a["early_area_vs"],b["early_area_vs"]),("1/200","0"))
        self.assertEqual(out["b_minus_a"]["first_moment_vs2"],"1/100")

    def test_zero_area_does_not_invent_centroid(self):
        p=receipt()
        p["threshold_v"]="11/50"
        out=audit(p)
        self.assertEqual(out["arm_a"]["dwell_s"],"0")
        self.assertIsNone(out["arm_a"]["centroid_from_start_s"])
        self.assertIsNone(out["b_minus_a"]["centroid_from_start_s"])

    def test_gap_hold_even_when_clip_is_short(self):
        p=receipt()
        p["window_s"]=["1/2","3/2"]
        p["split_s"]=1
        p["max_gap_b_s"]="9/10"
        out=audit(p)
        self.assertEqual(out["status"],"HOLD")
        self.assertEqual(out["coverage_s"]["b"]["over_gap"],"1")
        self.assertIsNone(out["b_minus_a"])

    def test_signed_threshold_and_nonzero_time_origin(self):
        p=receipt([[-2,-2],[2,2]],[[-2,-1],[2,-1]])
        p.update(window_s=[-1,1],split_s=0,max_gap_a_s=4,max_gap_b_s=4,threshold_v=0)
        out=audit(p)
        self.assertEqual(out["arm_a"]["excess_area_vs"],"1/2")
        self.assertEqual(out["arm_a"]["first_moment_vs2"],"5/6")
        self.assertEqual(out["arm_a"]["centroid_from_start_s"],"5/3")
        self.assertIsNone(out["b_minus_a"]["centroid_from_start_s"])

    def test_independent_exact_simpson_controls(self):
        g=Random(406)
        for _ in range(360):
            ys=[F(g.randint(-8,8),g.randint(1,9)) for _ in range(5)]
            th=F(g.randint(-8,8),g.randint(1,9))
            split=F(g.randint(1,15),4)
            p=receipt([[i,str(y)] for i,y in enumerate(ys)])
            p.update(split_s=str(split),threshold_v=str(th))
            arm=audit(p)["arm_a"]
            values=[independent(ys[i],ys[i+1],1,i,th,split) for i in range(4)]
            oracle=list(map(sum,zip(*values)))
            fields=("excess_area_vs","first_moment_vs2","early_area_vs","late_area_vs","dwell_s")
            self.assertEqual([F(arm[f]) for f in fields],oracle)
            self.assertEqual(arm["centroid_from_start_s"],
                             str(oracle[1]/oracle[0]) if oracle[0] else None)

    def test_cli_pin_and_validate(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"input.json"
            data=json.dumps(receipt()).encode()
            path.write_bytes(data)
            cmd=[sys.executable,str(Path(__file__).resolve().parents[1]/
                 "tools/audit_terminal_ordered_threshold_centroid.py"),str(path),
                 "--expected-sha256",sha256(data).hexdigest()]
            ok=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(ok.returncode,0,ok.stdout)
            path.write_bytes(data+b" ")
            no=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(no.returncode,2)
            self.assertEqual(json.loads(no.stdout)["status"],"HOLD")
        p=receipt()
        p["split_s"]=0
        with self.assertRaises(ValueError):
            audit(p)
