from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.fit_switch_stratified_baseline import audit, predict

FILE = Path(__file__).resolve().parents[1] / "tools/fit_switch_stratified_baseline.py"


def receipt(rows, **kwargs):
    obs = {chip: {"wafer_id": wafer, "stratum": s, "intervals": [
        {"earliest_index": i, "latest_index": j} for i,j in pairs]}
        for chip,wafer,s,pairs in rows}
    d = {"split": "TRAIN_ONLY", "horizons": [1,2], "observations": obs,
         "max_iterations": 100, "tolerance": "1/1000000000000", "min_distinct_wafers": 2,
         "fallback": "POOL", "shrinkage_to_pooled": "1/4"}
    d.update(kwargs)
    raw = json.dumps(d).encode()
    return raw, sha256(raw).hexdigest()


FIXTURE = [("a1","w1","fast",[(0,0)]), ("a2","w2","fast",[(0,0)]),
           ("b1","w3","slow",[(2,2)]), ("b2","w4","slow",[(2,2)]),
           ("m1","w5","small",[(1,1)]), ("m2","w5","small",[(1,1)])]


class TestStratifiedSwitch(unittest.TestCase):
    def test_shrinkage_eligible_and_sparse_known(self):
        result = audit(*receipt(FIXTURE))
        a = result["fit_artifact"]
        pool = list(map(F, a["pooled_pmf"]))
        fast = list(map(F, predict(a,"fast")))
        slow = list(map(F, predict(a,"slow")))
        self.assertEqual(fast,[x/4+F(3,4)*int(i==0) for i,x in enumerate(pool)])
        self.assertEqual(slow,[x/4+F(3,4)*int(i==2) for i,x in enumerate(pool)])
        roster = {"chips": {chip: wafer for chip, wafer, _, _ in FIXTURE}}
        raw = json.dumps(roster, sort_keys=True, separators=(",", ":")).encode()
        self.assertEqual(a["training_roster_canonical_sha256"], sha256(raw).hexdigest())
        self.assertEqual(a["stratum_pmfs"].keys(),{"fast","slow"})
        self.assertEqual(predict(a,"small"),predict(a,"unknown"))
        self.assertEqual(result["stratum_diagnostics"]["small"]["distinct_wafer_count"],1)
        self.assertNotIn("w5",json.dumps(result))

    def test_abstain_and_zero_preservation(self):
        a = audit(*receipt(FIXTURE, fallback="ABSTAIN", shrinkage_to_pooled=0))["fit_artifact"]
        self.assertEqual(predict(a,"fast"),["1","0","0"])
        self.assertIsNone(predict(a,"small"))
        self.assertIsNone(predict(a,"future"))
        b = audit(*receipt(FIXTURE, shrinkage_to_pooled=1))["fit_artifact"]
        self.assertEqual(predict(b,"fast"),predict(b,"future"))

    def test_gated_lineage_and_role(self):
        with self.assertRaisesRegex(ValueError, "cannot span"):
            audit(*receipt(FIXTURE+[("extra","w1","slow",[(0,0)])]))
        with self.assertRaisesRegex(ValueError, "TRAIN_ONLY"):
            audit(*receipt(FIXTURE,split="TEST"))
        with self.assertRaises(ValueError):
            audit(*receipt(FIXTURE,min_distinct_wafers=True))

    def test_rounding_and_exact_oracle(self):
        rng=random.Random(410)
        for _ in range(210):
            rows=[]
            for k in range(rng.randrange(3,12)):
                js=[rng.randrange(3) for _ in range(rng.randrange(1,6))]
                rows.append((f"chip{k}",f"w{k}",f"p{k%3}",[(j,j) for j in js]))
            shrink=F(rng.randrange(11),10)
            a=audit(*receipt(rows,shrinkage_to_pooled=str(shrink)))["fit_artifact"]
            def truth(rs,j):
                return sum(F(sum(x==j for x,_ in row[-1]), len(row[-1])) for row in rs)/len(rs)
            for s, pmf in a["stratum_pmfs"].items():
                group = [row for row in rows if row[2]==s]
                want=[shrink*truth(rows,j)+(1-shrink)*truth(group,j) for j in range(3)]
                actual=list(map(F,pmf))
                self.assertEqual(sum(actual),1)
                self.assertTrue(all(abs(x-y)<=F(3,10**15) for x,y in zip(actual,want)))

    def test_cli_and_finiteness_gate(self):
        raw, pin = receipt(FIXTURE)
        with TemporaryDirectory() as d:
            p=Path(d)/"train.json"
            p.write_bytes(raw)
            args=[sys.executable,str(FILE),str(p),"--expected-sha256",pin]
            r=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads(r.stdout),audit(raw,pin))
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(args,capture_output=True).returncode,2)
        slow=[("a","w1","p",[(0,1)]),("b","w2","p",[(1,2)])]
        got=audit(*receipt(slow,max_iterations=1))
        self.assertIsNone(got["fit_artifact"])
        self.assertTrue(got["status"].startswith("HOLD"))
