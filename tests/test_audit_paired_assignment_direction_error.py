from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_paired_assignment_direction_error import audit

CLI=Path(__file__).resolve().parents[1]/"tools"/"audit_paired_assignment_direction_error.py"


def data(gaps, shift, alpha="1/20"):
    raw=json.dumps({"untreated_pair_gaps":gaps,"hypothetical_shift":shift,
                    "alpha_per_tail":alpha}).encode()
    return raw,sha256(raw).hexdigest()


class PairedDirectionError(unittest.TestCase):
    def test_four_vs_five_pairs(self):
        self.assertEqual(audit(*data([0]*4,1))["rejection"]["neither_tail"]["rate"],"1")
        self.assertEqual(audit(*data([0]*5,1))["rejection"]["correct_direction_only"]["rate"],"1")
        self.assertEqual(audit(*data([0]*5,-1))["rejection"]["negative_tail"]["rate"],"1")

    def test_wrong_direction_possible(self):
        x=audit(*data([5]*5,1))["rejection"]
        self.assertEqual(x["correct_direction_only"]["rate"],"1/32")
        self.assertEqual(x["wrong_direction_only"]["rate"],"1/32")
        self.assertEqual(x["neither_tail"]["rate"],"15/16")

    def test_duplicate_signed_statistics_are_inclusive(self):
        x=audit(*data([1]*5,1))["rejection"]
        self.assertEqual(x["correct_direction_only"]["rate"],"1/32")
        self.assertEqual(x["wrong_direction_only"]["rate"],"0")

    def test_cli_and_pin(self):
        raw,pin=data([1]*3,-2)
        with TemporaryDirectory() as d:
            file=Path(d)/"design.json"
            file.write_bytes(raw)
            args=[sys.executable,str(CLI),str(file),"--expected-sha256",pin]
            p=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(json.loads(p.stdout),audit(raw,pin))
            file.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(args,capture_output=True).returncode,2)

    def test_fail_closed(self):
        for args in (([True],1),([0],0),([1]*13,1),([1],2,"1/2"),([1],2,0.05)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                audit(*data(*args))

    def test_factorial_oracle(self):
        rng=random.Random(4707)
        for _ in range(600):
            gaps=[rng.randint(-4,4) for i in range(rng.randint(1,6))]
            shift=rng.choice((-2,-1,1,2))
            alpha=rng.choice((Fraction(1,8),Fraction(1,4),Fraction(3,8),Fraction(1,20)))
            actual=audit(*data(gaps,shift,str(alpha)))["rejection"]
            n=len(gaps)
            total=1<<n
            pos=neg=both=neither=correct=wrong=0
            for a in range(total):
                obs=[shift+(g if a&(1<<i) else -g) for i,g in enumerate(gaps)]
                observed=sum(obs)
                ref=[sum(v if b&(1<<i) else -v for i,v in enumerate(obs)) for b in range(total)]
                p=sum(x>=observed for x in ref)<=alpha*total
                q=sum(x<=observed for x in ref)<=alpha*total
                pos+=p
                neg+=q
                both+=p and q
                neither+=not(p or q)
                correct+=(p and not q) if shift>0 else (q and not p)
                wrong+=(q and not p) if shift>0 else (p and not q)
            labels=("positive_tail","negative_tail","both_tails","neither_tail",
                    "correct_direction_only","wrong_direction_only")
            self.assertEqual([actual[k]["assignments"] for k in labels],
                             [pos,neg,both,neither,correct,wrong])


if __name__ == "__main__":
    unittest.main()
