from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_blocked_binary_runs import audit


def spec(*labels):
    ids = [f"b{i}" for i in range(len(labels))]
    return {"block_ids":ids, "blocks":[{"block_id":key,"labels":list(block)}
                                     for key,block in zip(ids,labels)]}


def transitions(seq):
    return sum(seq[i]!=seq[i+1] for i in range(len(seq)-1))


class BinaryRunsTest(unittest.TestCase):
    def test_false_persistence_and_explicit_no_power(self):
        a = [0]*6 + [1]*6
        r = audit(spec(a))
        self.assertEqual((r["status"],r["conditional_assignment_count"],r["lower_tail_count"],
                          r["p_lower"]), ("EXACT","924","2","1/462"))
        result = audit(spec(a[:6],a[6:]))
        self.assertEqual((result["status"],result["observed_within_block_transitions"],
                          result["conditional_assignment_count"],result["p_lower"]),
                         ("NO_POWER",0,"1",None))

    def test_nontrivial_blocks_and_boundaries(self):
        run = [0,0,0,1,1,1]
        r = audit(spec(run,run,run,run))
        self.assertEqual(r["p_lower"],"1/10000")
        self.assertEqual(r["observed_within_block_transitions"],4)
        self.assertEqual(r["conditional_assignment_count"],"160000")
        self.assertEqual(r["lower_tail_count"],"16")
        mixed = audit(spec([0,1],[0,1]))
        self.assertEqual(mixed["conditional_assignment_count"],"4")
        self.assertEqual(mixed["reference_distribution"],{"2":"4"})
        self.assertEqual(mixed["status"], "NO_POWER")
        self.assertIsNone(mixed["p_lower"])

    def test_independent_brute_force(self):
        controls=0
        # Enumerate all observed two-block sequences through lengths 4 and 3.
        for n in range(1,5):
            for m in range(1,4):
                A=list(product((0,1),repeat=n))
                B=list(product((0,1),repeat=m))
                for a,b in product(A,B):
                    law = Counter(transitions(c)+transitions(d) for c,d in product(A,B)
                                  if sum(a)==sum(c) and sum(b)==sum(d))
                    result = audit(spec(a,b))
                    self.assertEqual(result["reference_distribution"],
                                     {str(k):str(v) for k,v in law.items()})
                    if len(law)>1:
                        tail = sum(c for k,c in law.items() if k<=transitions(a)+transitions(b))
                        self.assertEqual(Fraction(result["p_lower"]),
                                         Fraction(tail,sum(law.values())))
                    controls+=1
        self.assertEqual(controls,420)

    def test_bad_roster_nonbinary_missing_and_bounds(self):
        for data in [spec([True]), spec([1.0]), spec([]), spec([1,None]), spec([1]*2049)]:
            with self.assertRaises(ValueError):
                audit(data)
        for data in [{"block_ids":["one"],"blocks":[]},
                     {"block_ids":["one"],"blocks":[{"block_id":"two","labels":[1]}]},
                     {"block_ids":["one","one"],"blocks":[{"block_id":"one","labels":[1]}]*2}]:
            with self.assertRaises(ValueError):
                audit(data)

    def test_real_cli_separate_pins(self):
        tool = Path(__file__).resolve().parents[1]/"tools"/"audit_blocked_binary_runs.py"
        payload = spec([0,0,1,1],[1,1,0,0])
        a,b = [json.dumps({k:v}).encode() for k,v in payload.items()]
        with TemporaryDirectory() as d:
            plan, obs = Path(d)/"plan.json", Path(d)/"obs.json"
            plan.write_bytes(a)
            obs.write_bytes(b)
            cmd = [sys.executable,str(tool),str(plan),str(obs),
                   "--expected-plan-sha256",sha256(a).hexdigest(),
                   "--expected-receipt-sha256",sha256(b).hexdigest()]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 0,r.stdout)
            self.assertEqual(json.loads(r.stdout)["p_lower"],"1/9")
            for p,raw in [(plan,a),(obs,b)]:
                p.write_bytes(raw+b" ")
                r = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual((r.returncode,json.loads(r.stdout)["status"]), (2,"HOLD"))
                p.write_bytes(raw)
