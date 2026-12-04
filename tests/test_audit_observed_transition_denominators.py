from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_observed_transition_denominators import audit

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_observed_transition_denominators.py"


def make(values, gap=20, b="B"):
    ids = [f"s{i}" for i in range(len(values))]
    return ({"block_id": b, "sample_ids": ids, "max_gap_s": gap},
            [{"block_id": b, "sample_id": k, "status": "QUALIFIED" if v else "MISSING",
              "time_s": str(v[0]) if v else None, "label": v[1] if v else None}
             for k, v in zip(ids, values)])


def doc(*rows):
    return {"blocks": [b for b, _ in rows], "samples": [s for _, rr in rows for s in rr]}


class TestEvidence(unittest.TestCase):
    def test_per_opportunity_and_per_elapsed_can_reverse(self):
        a = make([(0, 0), (10, 1), (20, 0), (30, 1)], b="slow")
        b = make([(0, 0), (Q(1, 10), 1), (Q(1, 5), 1), (Q(3, 10), 1)], b="fast")
        r = audit(doc(a,b))
        self.assertEqual(r["status"], "PASS")
        slow, fast = r["blocks"]
        self.assertEqual(slow["sampled_change_per_admitted_opportunity"], "1")
        self.assertEqual(fast["sampled_change_per_admitted_opportunity"], "1/3")
        self.assertEqual(slow["sampled_change_per_admitted_elapsed_s"], "1/10")
        self.assertEqual(fast["sampled_change_per_admitted_elapsed_s"], "10/3")
        self.assertEqual(r["pooled"]["admitted_elapsed_s"], "303/10")
        self.assertEqual(r["pooled"]["changed_labels"], 4)

    def test_gaps_and_missing_do_not_bridge(self):
        r = audit(doc(make([(0,0),(1,0),None,(3,1),(10,0),(11,1)], gap=1)))
        p = r["pooled"]
        self.assertEqual(r["status"], "HOLD")
        self.assertEqual(p["status"], "PARTIAL")
        self.assertEqual([p[k] for k in ("planned_opportunities","admitted_opportunities",
                                         "unqualified_endpoint_opportunities","over_gap_opportunities",
                                         "changed_labels")], [5,2,2,1,1])
        self.assertEqual(p["admitted_elapsed_s"], "2")
        zero = audit(doc(make([(0,0),None,(3,1)])))["pooled"]
        self.assertIsNone(zero["sampled_change_per_admitted_elapsed_s"])
        self.assertEqual(zero["admitted_elapsed_s"], "0")

    def test_reject_roster_rewrite_and_reversed_clock(self):
        d = doc(make([(0,0),None,(3,1)]))
        d["samples"].pop(1)
        with self.assertRaises(ValueError): audit(d)
        with self.assertRaises(ValueError): audit(doc(make([(3,0),None,(0,1)])))
        with self.assertRaises(ValueError): audit(doc(make([(0,True),(1,1)])))
        with self.assertRaises(ValueError): audit(doc(make([(0,0),(0,1)])))

    def test_random_independent_elapsed_oracle(self):
        rng = random.Random(632)
        for trial in range(320):
            t = 0
            values = []
            cap = rng.randint(1, 8)
            for i in range(12):
                t += rng.randint(1,10)
                values.append((t,rng.randrange(2)) if rng.randrange(4) else None)
            r = audit(doc(make(values, cap)))["pooled"]
            edges = [(i,j) for i in range(12) for j in range(12)
                     if j==i+1 and values[i] and values[j] and values[j][0]-values[i][0]<=cap]
            total = sum(values[j][0]-values[i][0] for i,j in edges)
            diff = sum(values[j][1]!=values[i][1] for i,j in edges)
            self.assertEqual(r["changed_labels"], diff, trial)
            self.assertEqual(r["admitted_opportunities"], len(edges),trial)
            self.assertEqual(Q(r["admitted_elapsed_s"]), total,trial)
            self.assertEqual(r["sampled_change_per_admitted_elapsed_s"],
                             str(Q(diff,total)) if edges else None, trial)

    def test_cli_requires_independent_pins(self):
        d=doc(make([(0,0),(2,1)]))
        with TemporaryDirectory() as dst:
            p,q = [Path(dst)/k for k in ("plan.json","sample.json")]
            raw = [json.dumps({k:v}).encode() for k,v in d.items()]
            for f, item in zip((p,q),raw): f.write_bytes(item)
            pins=[sha256(b).hexdigest() for b in raw]
            cmd=[sys.executable,str(TOOL),str(p),str(q),
                 "--expected-plan-sha256",pins[0],"--expected-readback-sha256",pins[1]]
            u=subprocess.run(cmd,check=False,capture_output=True,text=True)
            self.assertEqual(u.returncode,0,u.stdout)
            for f,item in zip((p,q),raw):
                f.write_bytes(item+b" ")
                u=subprocess.run(cmd,check=False,capture_output=True,text=True)
                self.assertEqual(u.returncode,2,u.stdout)
                f.write_bytes(item)
