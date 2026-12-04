from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from tools.replay_switch_interpolation_stress import audit

FILE=Path(__file__).resolve().parents[1]/"tools"/"replay_switch_interpolation_stress.py"


def row(x,e,n=10):
    return dict(process_value=x,early=e,total=n)


def receipt(scenarios=None):
    s={"linear":{"W1":row(1,3),"W3":row(3,7)},
       "reverse":{"W1":row(1,7),"W3":row(3,3)},
       "off_grid":{"W1":row(1,3),"W5":row(5,9)}} if scenarios is None else scenarios
    raw=json.dumps({"anchors":[[0,"1/10"],[4,"9/10"]],"pooled_probability":"1/2",
                    "scenarios":s}).encode()
    return raw,sha256(raw).hexdigest()


class TestInterpolationStress(unittest.TestCase):
    def test_exact_shape_transfer_and_failure(self):
        r=audit(*receipt())["scenarios"]
        a=r["linear"]["wafers"]["W1"]
        b=r["reverse"]["wafers"]["W1"]
        self.assertEqual(a["likelihood_ratio_interpolated_over_pooled"],"22235661/9765625")
        self.assertEqual(b["likelihood_ratio_interpolated_over_pooled"],"750141/9765625")
        self.assertEqual((a["brier_interpolated"],b["brier_interpolated"]),("21/100","37/100"))
        self.assertEqual(a["brier_pooled"],"1/4")

    def test_off_grid_never_called_full_roster(self):
        r=audit(*receipt())["scenarios"]["off_grid"]
        self.assertIsNone(r["whole_roster"])
        self.assertEqual((r["supported_chip_count"],r["enrolled_chip_count"]),(10,20))
        self.assertNotIn("interpolated_probability",r["wafers"]["W5"])

    def test_direct_binary_row_oracle(self):
        rng=random.Random(411)
        for _ in range(500):
            x=Q(rng.randrange(0,17),4)
            n=rng.randint(1,20)
            e=rng.randrange(n+1)
            y=[1]*e+[0]*(n-e)
            p=Q(1,10)+x/5
            a=audit(*receipt({"case":{"W":row(str(x),e,n)}}))["scenarios"]["case"]["whole_roster"]
            ratio=Q(1)
            for z in y:
                ratio*=2*(p if z else 1-p)
            self.assertEqual(a["likelihood_ratio_interpolated_over_pooled"],str(ratio))
            self.assertEqual(a["brier_interpolated"],str(sum((p-z)**2 for z in y)/n))

    def test_cli_and_pin(self):
        raw,pin=receipt()
        with TemporaryDirectory() as d:
            f=Path(d)/"stress.json"
            f.write_bytes(raw)
            cmd=[sys.executable,str(FILE),str(f),"--expected-sha256",pin]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(json.loads(p.stdout),audit(raw,pin))
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)


if __name__=="__main__":
    unittest.main()
