from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_bernoulli_runs_probability_box as app
from tools import audit_frozen_bernoulli_binary_runs as exact


ROOT=Path(__file__).resolve().parents[1]


def pack(obj):
    a=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
    return a,sha256(a).hexdigest()


def run(probs,labels,alpha="1/20"):
    return app.audit(*pack({"alpha":alpha,"probability_intervals":probs}),
                     *pack({"labels":labels}))


class ProbabilityBoxTest(unittest.TestCase):
    labels=[0]*6+[1]*6
    drift=[["1/5"]*2]*6+[["4/5"]*2]*6

    def test_uniform_and_nonstationary_fixed_risks_reverse_inference(self):
        a=run([["1/2"]*2]*12,self.labels)
        self.assertEqual(a["p_lower_range"],["1/462"]*2)
        self.assertEqual(a["decision"],"REJECT_ALL_DECLARED_NULLS")
        b=run(self.drift,self.labels)
        self.assertEqual(b["p_lower_range"],["16777217/70968129"]*2)
        self.assertEqual(b["decision"],"REJECT_NONE_AT_DECLARED_ALPHA")

    def test_intermediate_probability_can_flip_decision(self):
        box=[["1/5","4/5"]]+self.drift[1:]
        res=run(box,self.labels,"1/5")
        self.assertEqual(res["decision"],"SENSITIVE_TO_DECLARED_PROBABILITIES")
        self.assertEqual(res["vertex_count"],2)
        lo,hi=map(F,res["p_lower_range"])
        self.assertEqual((lo,hi),(F(61681,926247),F(16777217,70968129)))
        p_mid=("1/2",)+tuple(row[0] for row in box[1:])
        r=exact.audit({"probabilities":list(p_mid),"labels":self.labels})
        self.assertTrue(lo<F(r["p_lower"])<hi)

    def test_degenerate_support_not_silently_removed(self):
        a=run([["1/2","1"]]*4,[0,1,0,1])
        self.assertEqual(a["status"],"HOLD")
        self.assertNotIn("p_lower_range",a)
        a=run([["0","0"],["1","1"]],[0,1])
        self.assertEqual(a["status"],"HOLD")
        self.assertEqual(a["corner_status"],"NO_POWER")

    def test_size_and_shape_guard(self):
        with self.assertRaises(ValueError):
            run([["1/5","4/5"]]*7,[0,0,0,0,1,1,1])
        with self.assertRaises(ValueError):
            run([["4/5","1/5"]]*4,[0,0,1,1])
        with self.assertRaises(ValueError):
            run([["1/2"]*2]*3,[0,True,1])

    def test_independent_cli_pins(self):
        a,ha=pack({"alpha":"1/20","probability_intervals":self.drift})
        b,hb=pack({"labels":self.labels})
        with TemporaryDirectory() as d:
            p,r=Path(d)/"design",Path(d)/"labels"
            p.write_bytes(a);r.write_bytes(b)
            cmd=[sys.executable,str(ROOT/"tools/audit_bernoulli_runs_probability_box.py"),
                 str(p),str(r),"--expected-plan-sha256",ha,"--expected-labels-sha256",hb]
            good=subprocess.run(cmd,check=False,capture_output=True,text=True)
            self.assertEqual(good.returncode,0,good.stdout)
            for f,old in ((p,a),(r,b)):
                f.write_bytes(old+b" ")
                bad=subprocess.run(cmd,check=False,capture_output=True,text=True)
                self.assertEqual(bad.returncode,2,bad.stdout)
                self.assertEqual(json.loads(bad.stdout)["status"],"HOLD")
                f.write_bytes(old)
