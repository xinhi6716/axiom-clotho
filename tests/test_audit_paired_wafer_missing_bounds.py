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

from tools.audit_paired_wafer_missing_bounds import audit

SCRIPT = Path(__file__).resolve().parents[1] / "tools/audit_paired_wafer_missing_bounds.py"


def raw(obj):
    return json.dumps(obj).encode()


def digest(data):
    return sha256(data).hexdigest()


def evaluate(p, o):
    p, o = raw(p), raw(o)
    return audit(p, o, expected_policy_sha256=digest(p), expected_outcomes_sha256=digest(o))


def toy():
    return {"endpoint_bounds": [0, 12], "pairs": {
        "p": {"candidate": {"wafer_id": "a", "chips": {"ac": ["r1","r2"], "ad": ["r3"]}},
              "baseline": {"wafer_id": "b", "chips": {"bc": ["r4"]}}}
    }}, {"r1": 4, "r2": None, "r3": 10, "r4": None}


class MissingWafer(unittest.TestCase):
    def test_missing_repeats_keep_the_hierarchical_denominators(self):
        p, o = toy()
        ans = evaluate(p, o)
        self.assertEqual((ans["planned_slots"], ans["recorded_slots"], ans["missing_slots"]), (4,2,2))
        self.assertEqual(ans["pairs"][0]["candidate"]["endpoint_mean_bounds"], ["6","9"])
        self.assertEqual(ans["candidate_minus_baseline_mean_bounds"], ["-6","9"])
        self.assertNotIn("p_value", ans)

    def test_complete_and_point_identified_even_if_missing(self):
        p,o = toy()
        o.update(r2=0,r4=8)
        ans = evaluate(p,o)
        self.assertEqual(ans["status"],"COMPLETE_ROSTER")
        self.assertEqual(ans["candidate_minus_baseline_mean_bounds"],["-2","-2"])
        p["endpoint_bounds"] = [3,3]
        o = {k: None for k in o}
        ans = evaluate(p,o)
        self.assertEqual(ans["status"],"MISSING_OUTCOMES_BOUNDED")
        self.assertEqual(ans["candidate_minus_baseline_mean_bounds"],["0","0"])

    def test_full_roster_and_physical_bounds_required(self):
        p,o = toy()
        for incomplete in ({k:v for k,v in o.items() if k!="r2"}, dict(o,extra=None),
                           dict(o,r1=13), dict(o,r1=True)):
            with self.assertRaises(ValueError):
                evaluate(p,incomplete)
        p["pairs"]["p"]["baseline"]["chips"]["bc"] = ["r1"]
        with self.assertRaisesRegex(ValueError,"repeated repeat"):
            evaluate(p,o)

    def test_cli_requires_pins_and_rejects_duplicate_keys(self):
        p, o = map(raw,toy())
        with TemporaryDirectory() as d:
            pp, op = Path(d)/"p", Path(d)/"o"
            pp.write_bytes(p)
            op.write_bytes(o)
            cmd = [sys.executable,str(SCRIPT),str(pp),str(op),
                   "--expected-policy-sha256",digest(p),"--expected-outcomes-sha256",digest(o)]
            result = subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(result.stdout)["candidate_minus_baseline_mean_bounds"],["-6","9"])
            pp.write_bytes(p+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
            pp.write_bytes(p)
            op.write_bytes(o+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)
            payload = b'{"r1":4,"r2":null,"r2":1,"r3":10,"r4":null}'
            op.write_bytes(payload)
            cmd[-1] = digest(payload)
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)

    def test_exhaustive_extreme_completions(self):
        gen = random.Random(460408)
        lo, hi = Q(-3,2), Q(7,2)
        for _ in range(650):
            p = {"endpoint_bounds":[str(lo),str(hi)],"pairs":{}}
            o, miss, weights = {}, [], {}
            n = gen.randint(1,3)
            for j in range(n):
                pair={}
                for sign, name in ((1,"candidate"),(-1,"baseline")):
                    w=f"w{j}.{name}"
                    chips={}
                    count=gen.randint(1,3)
                    for c in range(count):
                        chip=f"{w}.{c}"
                        reps=gen.randint(1,3)
                        ids=[]
                        for m in range(reps):
                            r=f"{chip}.{m}"
                            ids.append(r)
                            weights[r]=Q(sign,n*count*reps)
                            if len(miss)<6 and gen.randrange(3)==0:
                                miss.append(r)
                                o[r]=None
                            else:
                                o[r]=str(Q(gen.randint(-3,7),2))
                        chips[chip]=ids
                    pair[name]={"wafer_id":w,"chips":chips}
                p["pairs"][f"pair.{j}"]=pair
            fixed=sum((Q(x)*weights[k] for k,x in o.items() if x is not None), Q())
            possible=[fixed+sum((v*weights[r] for r,v in zip(miss,options)), Q())
                      for options in product((lo,hi),repeat=len(miss))]
            actual=evaluate(p,o)["candidate_minus_baseline_mean_bounds"]
            self.assertEqual(tuple(map(Q,actual)),(min(possible),max(possible)))


if __name__ == "__main__":
    unittest.main()
