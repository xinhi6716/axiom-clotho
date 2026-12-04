from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import unittest

from tools.audit_frozen_bernoulli_binary_runs import audit


def direct(probs, labels):
    cells = defaultdict(Fraction)
    candidates = 0
    for bits in product((0,1),repeat=len(labels)):
        if sum(bits) != sum(labels):
            continue
        weight = prod(p if y else 1-p for p,y in zip(probs,bits))
        if weight:
            candidates += 1
            cells[1+sum(a!=b for a,b in zip(bits,bits[1:]))] += weight
    return candidates,cells


class FrozenRuns(unittest.TestCase):
    def test_drift_reversal_under_same_support(self):
        labels=[0]*6+[1]*6
        a=audit({"probabilities":["1/2"]*12,"labels":labels})
        b=audit({"probabilities":["1/5"]*6+["4/5"]*6,"labels":labels})
        self.assertEqual(a["p_lower"],"1/462")
        self.assertEqual(b["p_lower"],"16777217/70968129")
        self.assertEqual(a["positive_assignment_count"],b["positive_assignment_count"])
        self.assertEqual(b["positive_assignment_count"],"924")

    def test_exact_against_independent_enumeration(self):
        rng=Random(42107)
        for _ in range(250):
            n=rng.randrange(1,10)
            probabilities=[Fraction(rng.randrange(6),5) for _ in range(n)]
            labels=[rng.randrange(2) for _ in range(n)]
            actual=audit({"probabilities":list(map(str,probabilities)),"labels":labels})
            count,groups=direct(probabilities,labels)
            mass=sum(groups.values(),Fraction())
            supported=all(p if y else 1-p for p,y in zip(probabilities,labels))
            self.assertEqual(actual["status"],"HOLD" if not supported else "EXACT" if len(groups)>1 else "NO_POWER")
            self.assertEqual(Fraction(actual["conditioning_probability"]),mass)
            self.assertEqual(int(actual["positive_assignment_count"]),count)
            self.assertEqual(actual["conditional_run_distribution"],{
                str(k):str(v/mass) for k,v in groups.items()})
            tail=sum(v for k,v in groups.items() if k<=actual["observed_runs"])
            self.assertEqual(actual["p_lower"],str(tail/mass) if supported and len(groups)>1 else None)

    def test_degenerate_and_impossible_paths(self):
        a=audit({"probabilities":[0,1],"labels":[1,0]})
        self.assertEqual(a["reason"],"OBSERVED_PATH_OUTSIDE_NULL_SUPPORT")
        self.assertIsNone(a["p_lower"])
        self.assertEqual(audit({"probabilities":[0,0],"labels":[1,0]})["reason"],
                         "CONDITIONAL_COUNT_OUTSIDE_NULL_SUPPORT")
        a=audit({"probabilities":["1/3","2/3"],"labels":[0,1]})
        self.assertEqual(a["status"],"NO_POWER")
        self.assertEqual(a["positive_assignment_count"],"2")
        self.assertIsNone(a["p_lower"])

    def test_invalid_schema_probability_and_arithmetic_budget(self):
        for obj in ({"probabilities":[True],"labels":[1]}, {"probabilities":[1],"labels":[True]},
                    {"probabilities":["2/1"],"labels":[0]}, {"probabilities":[1],"labels":[]},
                    {"probabilities":["1/"+"9"*39]*128,"labels":[0]*128},
                    {"probabilities":[1]*129,"labels":[1]*129}):
            with self.assertRaises(ValueError):
                audit(obj)

    def test_cli_separate_plan_and_receipt_pins(self):
        with TemporaryDirectory() as d:
            script=Path(__file__).resolve().parents[1]/"tools/audit_frozen_bernoulli_binary_runs.py"
            plan,obs=Path(d)/"plan.json",Path(d)/"obs.json"
            p,l=b'{"probabilities":["1/2","1/2","1/2"]}',b'{"labels":[0,0,1]}'
            plan.write_bytes(p)
            obs.write_bytes(l)
            cmd=[sys.executable,str(script),str(plan),str(obs),"--expected-plan-sha256",sha256(p).hexdigest(),
                 "--expected-receipt-sha256",sha256(l).hexdigest()]
            a=subprocess.run(cmd,capture_output=True)
            self.assertEqual(a.returncode,0,a.stderr)
            self.assertEqual(json.loads(a.stdout)["p_lower"],"2/3")
            for path,original in ((plan,p),(obs,l)):
                path.write_bytes(original+b" ")
                a=subprocess.run(cmd,capture_output=True)
                path.write_bytes(original)
                self.assertEqual(a.returncode,2)
                self.assertEqual(json.loads(a.stdout)["status"],"HOLD")


if __name__=="__main__":
    unittest.main()
