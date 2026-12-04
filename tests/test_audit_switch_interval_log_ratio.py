from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_interval_log_ratio import audit

FILE=Path(__file__).resolve().parents[1]/"tools"/"audit_switch_interval_log_ratio.py"


def receipt(chips,h=None):
    raw=json.dumps({"horizons":h if h is not None else [1,2,4],"chips":chips}).encode()
    return raw,sha256(raw).hexdigest()


def chip(lo,hi,a=None,b=None):
    return {"cdf_a":["1/10","1/2","1/2"] if a is None else a,
            "cdf_b":["3/10","3/10","7/10"] if b is None else b,
            "earliest_index":lo,"latest_index":hi}


class TestSwitchIntervalLogRatio(unittest.TestCase):
    def test_common_interval_mass_not_midpoint_or_independent_horizons(self):
        r=audit(*receipt({"a":chip(0,1),"b":chip(2,3)}))
        self.assertEqual([x["probability_a"] for x in r["chips"]],["1/2","1/2"])
        self.assertEqual([x["probability_b"] for x in r["chips"]],["3/10","7/10"])
        self.assertEqual(r["mean_b_minus_a_log_loss"],{"log_argument_product_a_over_b":"25/21","divide_log_by":2})
        self.assertEqual(r["winner"],"A")

    def test_complete_unknown_is_uninformative_not_missing_clock(self):
        r=audit(*receipt({"chip":chip(0,3)}))
        self.assertEqual(r["winner"],"TIE")
        self.assertEqual(r["chips"][0]["a_over_b"],"1")
        with self.assertRaises(ValueError):
            audit(*receipt({"chip":chip(0,None)}))

    def test_infinite_and_undefined_are_not_clipped(self):
        pos=chip(1,1)
        neg=chip(2,2)
        self.assertEqual(audit(*receipt({"chip":pos}))["winner"],"A")
        self.assertEqual(audit(*receipt({"chip":neg}))["winner"],"B")
        self.assertEqual(audit(*receipt({"chip":neg}))["mean_b_minus_a_log_loss"]
                         ["log_argument_product_a_over_b"],"0")
        self.assertEqual(audit(*receipt({"a":pos,"b":neg}))["status"],"HOLD_OPPOSITE_INFINITIES")
        self.assertEqual(audit(*receipt({"a":chip(1,1,[0,0,0],[0,0,0])}))["status"],
                         "HOLD_BOTH_ZERO_INTERVAL_PROBABILITY")

    def test_atomic_mass_oracle(self):
        rng=random.Random(48048)
        for _ in range(600):
            data={}
            want=F(1)
            for k in range(rng.randrange(1,8)):
                a=[rng.randint(1,20) for _ in range(4)]
                b=[rng.randint(1,20) for _ in range(4)]
                lo=rng.randrange(4)
                hi=rng.randrange(lo,4)
                cdf=lambda x: [str(F(sum(x[:i+1]),sum(x))) for i in range(3)]
                data[str(k)]=chip(lo,hi,cdf(a),cdf(b))
                want*=F(sum(a[lo:hi+1]),sum(a))/F(sum(b[lo:hi+1]),sum(b))
            r=audit(*receipt(data))
            self.assertEqual(r["mean_b_minus_a_log_loss"]["log_argument_product_a_over_b"],str(want))

    def test_cli_hold_and_bad_pin(self):
        out,pin=receipt({"a":chip(1,1),"b":chip(2,2)})
        with TemporaryDirectory() as d:
            file=Path(d)/"r.json"
            file.write_bytes(out)
            args=[sys.executable,str(FILE),str(file),"--expected-sha256",pin]
            p=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(p.returncode,1)
            self.assertEqual(json.loads(p.stdout)["status"],"HOLD_OPPOSITE_INFINITIES")
            file.write_bytes(out+b" ")
            self.assertEqual(subprocess.run(args,capture_output=True).returncode,2)
        with self.assertRaises(ValueError):
            audit(*receipt({"a":chip(0,3,[1,0,1])}))


if __name__=="__main__":
    unittest.main()
