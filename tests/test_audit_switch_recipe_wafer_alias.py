from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_recipe_wafer_alias import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_recipe_wafer_alias.py"


def receipt(edges):
    rows = [{"chip_id": f"chip_{i}", "recipe_id": r, "wafer_id": w}
            for i, (r,w) in enumerate(edges)]
    raw = json.dumps({"chips": rows}).encode()
    return raw, sha256(raw).hexdigest()


def rank(rows, width):
    values = [list(map(Fraction, row)) for row in rows]
    pivot = 0
    for j in range(width):
        k = next((k for k in range(pivot, len(values)) if values[k][j]), None)
        if k is None:
            continue
        values[k], values[pivot] = values[pivot], values[k]
        ref = values[pivot]
        for i in range(pivot+1,len(values)):
            v = values[i][j]/ref[j]
            if v:
                values[i] = [x-v*y for x,y in zip(values[i],ref)]
        pivot += 1
    return pivot


class RecipeWaferAlias(unittest.TestCase):
    def test_replication_on_separate_wafers_does_not_remove_alias(self):
        out = audit(*receipt([("A","w1")]*8+[("B","w2")]*5))
        self.assertEqual(out["chips"],13)
        self.assertEqual(out["design_rank"],2)
        self.assertEqual(out["nullity"],2)
        self.assertFalse(out["recipe_pair_contrasts"][0]["estimable_fixed_effect_contrast"])

    def test_transitive_but_fragile_contrast_and_label_namespace(self):
        out = audit(*receipt([("A","A"),("B","A"),("B","w2"),("C","w2")]))
        pair = out["recipe_pair_contrasts"][1]
        self.assertEqual(pair["recipes"],["A","C"])
        self.assertEqual(pair["shared_wafers"],[])
        self.assertTrue(pair["estimable_fixed_effect_contrast"])
        self.assertEqual(pair["breaking_wafer_deletions"],["A","w2"])
        self.assertFalse(pair["remains_estimable_after_any_one_wafer_deletion"])
        self.assertEqual(out["design_rank"],4)

    def test_duplicate_or_unresolved_physical_roster(self):
        raw,_ = receipt([("A","w1"),("B","w2")])
        d=json.loads(raw)
        d["chips"][1]["chip_id"]=d["chips"][0]["chip_id"]
        raw=json.dumps(d).encode()
        with self.assertRaisesRegex(ValueError,"repeated physical chip"):
            audit(raw,sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError,"resolved"):
            audit(*receipt([("A","Unknown")]))

    def test_random_exact_rowspace_oracle(self):
        rng=random.Random(4103)
        for _ in range(420):
            edges=[(f"r{i}",f"w{j}") for i in range(rng.randint(1,4))
                   for j in range(4) if rng.random()<0.55]
            if not edges:
                continue
            rs=sorted({r for r,w in edges}); ws=sorted({w for r,w in edges})
            out=audit(*receipt(edges))
            expected={}
            for omitted in [None,*ws]:
                wn=[w for w in ws if w!=omitted]
                design=[[int(t==r) for t in rs]+[int(t==w) for t in wn]
                        for r,w in edges if w!=omitted]
                n=len(rs)+len(wn)
                k=rank(design,n)
                for a,b in combinations(rs,2):
                    contrast=[int(r==a)-int(r==b) for r in rs]+[0]*len(wn)
                    expected[omitted,a,b]=rank([*design,contrast],n)==k
                if omitted is None:
                    self.assertEqual(out["design_rank"],k)
            for actual in out["recipe_pair_contrasts"]:
                a,b=actual["recipes"]
                base=expected[None,a,b]
                self.assertEqual(actual["estimable_fixed_effect_contrast"],base)
                self.assertEqual(actual["breaking_wafer_deletions"],
                                 [w for w in ws if base and not expected[w,a,b]])
                self.assertEqual(actual["shared_wafers"],[w for w in ws
                                 if (a,w) in edges and (b,w) in edges])

    def test_cli_pins_exact_bytes(self):
        raw,pin=receipt([("A","w1"),("B","w1"),("A","w2"),("B","w2")])
        with TemporaryDirectory() as d:
            f=Path(d)/"r.json"; f.write_bytes(raw)
            cmd=[sys.executable,str(FILE),str(f),"--expected-sha256",pin]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertTrue(json.loads(p.stdout)["recipe_pair_contrasts"][0]
                            ["remains_estimable_after_any_one_wafer_deletion"])
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)


if __name__ == "__main__":
    unittest.main()
