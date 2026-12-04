from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.replay_switch_stratum_shift import audit

FILE=Path(__file__).resolve().parents[1]/"tools"/"replay_switch_stratum_shift.py"


def doc(train=None,held=None,weights=None):
    a={"W1":{"A":[9,10]},"W2":{"B":[1,10]}} if train is None else train
    b={"W3":{"A":[1,10],"B":[9,10]},"W4":{"A":[1,10],"B":[9,10]}} if held is None else held
    raw=json.dumps(dict(train=a,held=b,shrinkage_to_pool=[0,"1/2",1] if weights is None else weights)).encode()
    return raw,sha256(raw).hexdigest()


class TestRecipeShift(unittest.TestCase):
    def test_reversal_and_exact_heavy_shift(self):
        ans=audit(*doc())
        a,b,c=ans["cases"]
        self.assertEqual(a["train"]["likelihood_ratio_stratified_over_pooled"],str(Q(9**18,5**20)))
        self.assertEqual(a["held"]["wafers"]["W3"]["likelihood_ratio_stratified_over_pooled"],
                         str(Q(81,5**20)))
        self.assertEqual(a["held"]["likelihood_ratio_stratified_over_pooled"],str(Q(81,5**20)**2))
        self.assertTrue(a["strict_train_to_held_reversal"] and b["strict_train_to_held_reversal"])
        self.assertEqual(c["held"]["winner"],"TIE")

    def test_unseen_group_and_zero_prediction_are_explicit(self):
        r=audit(*doc({"W1":{"A":[2,2]},"W2":{"B":[0,2]}},{"W3":{"A":[0,2],"C":[2,2]}}))
        self.assertEqual(r["cases"][0]["held"]["likelihood_ratio_stratified_over_pooled"],"0")
        self.assertEqual(r["cases"][0]["held"]["pooled_fallback_chips"],2)
        self.assertEqual(r["cases"][0]["held"]["winner"],"POOLED")

    def test_expanded_ordered_binary_sequence_oracle(self):
        rnd=random.Random(410)
        def counts():
            return {k:[rnd.randrange(1,6),6] for k in ("A","B")}
        for _ in range(500):
            train={"W1":counts(),"W2":counts()}
            held={"W3":counts(),"W4":counts()}
            prob=Q(sum(e for w in train.values() for e,_ in w.values()),24)
            cond={k:Q(train["W1"][k][0]+train["W2"][k][0],12) for k in ("A","B")}
            for weight,r in zip((0,Q(1,2),1),audit(*doc(train,held))["cases"]):
                want=Q(1)
                for w in held.values():
                    for k,(e,n) in w.items():
                        p=(1-weight)*cond[k]+weight*prob
                        for y in ([1]*e+[0]*(n-e)):
                            want*=(p if y else 1-p)/(prob if y else 1-prob)
                self.assertEqual(r["held"]["likelihood_ratio_stratified_over_pooled"],str(want))

    def test_cli_and_hold_pattern(self):
        raw,pin=doc()
        with TemporaryDirectory() as d:
            f=Path(d)/"r.json"
            f.write_bytes(raw)
            cmd=[sys.executable,str(FILE),str(f),"--expected-sha256",pin]
            r=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads(r.stdout),audit(raw,pin))
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
        with self.assertRaisesRegex(ValueError,"disjoint"):
            audit(*doc(held={"W1":{"A":[1,10]}}))


if __name__=="__main__":
    unittest.main()
