from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_probe_detector_separation import audit

FILE=Path(__file__).resolve().parents[1]/"tools"/"audit_switch_probe_detector_separation.py"


def doc(a="1/5",b="4/5",s=("3/4","9/10"),c=("3/4","9/10"),t="3/10"):
    raw=json.dumps({"latent_early_probability_a":a,"latent_early_probability_b":b,
                    "shared_sensitivity":s,"shared_specificity":c,"minimum_tv":t}).encode()
    return raw,sha256(raw).hexdigest()


class DetectorSeparation(unittest.TestCase):
    def test_exact_calibration_scaled_and_inclusive(self):
        r=audit(*doc())
        self.assertEqual(r["total_variation_bounds"],["3/10","12/25"])
        self.assertEqual(r["status"],"CERTIFIED_THRESHOLD")
        self.assertEqual(audit(*doc(t="1/2"))["status"],"IMPOSSIBLE_THRESHOLD")

    def test_zero_is_coherent_shared_detector(self):
        r=audit(*doc(s=("1/5","4/5"),c=("1/5","4/5")))
        self.assertEqual(r["observed_positive_b_minus_a"],["-9/25","9/25"])
        self.assertEqual(r["total_variation_bounds"],["0","9/25"])
        self.assertEqual(r["status"],"CALIBRATION_DEPENDENT")
        w=r["minimum_witness"]
        self.assertEqual(Q(w["specificity"])+Q(w["sensitivity"]),1)
        self.assertEqual(w["observed_positive_a"],w["observed_positive_b"])

    def test_independent_direct_bernoulli_corner_oracle(self):
        rnd=random.Random(412)
        for _ in range(700):
            a,b=(Q(rnd.randrange(11),10) for __ in range(2))
            s=sorted(Q(rnd.randrange(11),10) for __ in range(2))
            c=sorted(Q(rnd.randrange(11),10) for __ in range(2))
            out=audit(*doc(str(a),str(b),list(map(str,s)),list(map(str,c))))
            def f(p,y,z):
                return sum(prob for focal,prob in [(True,p*y),(False,(1-p)*(1-z))])
            g=sorted(f(b,y,z)-f(a,y,z) for y,z in product(s,c))
            wanted=[0 if g[0]<=0<=g[-1] else min(abs(g[0]),abs(g[-1])),max(abs(g[0]),abs(g[-1]))]
            self.assertEqual(list(map(Q,out["observed_positive_b_minus_a"])),[g[0],g[-1]])
            self.assertEqual(list(map(Q,out["total_variation_bounds"])),wanted)

    def test_cli_and_pin(self):
        raw,pin=doc()
        with TemporaryDirectory() as d:
            f=Path(d)/"receipt.json"
            f.write_bytes(raw)
            cmd=[sys.executable,str(FILE),str(f),"--expected-sha256",pin]
            p=subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(json.loads(p.stdout),audit(raw,pin))
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)


if __name__=="__main__":
    unittest.main()
