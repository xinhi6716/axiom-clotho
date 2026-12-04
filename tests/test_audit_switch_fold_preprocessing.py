from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_fold_preprocessing import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_fold_preprocessing.py"


def fixture(chips=None, folds=None):
    chips = chips or {"a": "w1", "b": "w1", "c": "w2", "d": "w3"}
    folds = folds or {"outer1": ["w1"], "outer2": ["w2", "w3"]}
    stages = [{"id":"scale", "input":["temp","amp"], "output":["temp_s","amp_s"], "fit":"TRAIN_FULL"},
              {"id":"feature", "input":["temp_s","amp_s"], "output":["x"], "fit":"STATELESS"}]
    plan = {"chips":chips, "folds":folds, "stages":stages, "oof_required":True}
    manifest = {}
    for name, wh in folds.items():
        given = set(wh)
        train = [x for x,w in chips.items() if w not in given]
        held = [x for x,w in chips.items() if w in given]
        manifest[name] = {"train_chips":train, "held_chips":held, "predictions":held[:],
                          "stages":[{**stages[0], "fit_chips":train[:],
                                     "fit_wafers":sorted({chips[x] for x in train})},
                                    {**stages[1], "fit_chips":[], "fit_wafers":[]}]}
    return deepcopy(plan), deepcopy({"folds":manifest})


def seal(x):
    raw = json.dumps(x, separators=(",",":")).encode()
    return raw, sha256(raw).hexdigest()


def check(a, b):
    x, xp = seal(a)
    y, yp = seal(b)
    return audit(x, y, expected_plan_sha256=xp, expected_manifest_sha256=yp)


class TestGroupedPreflight(unittest.TestCase):
    def test_cover_whole_wafer_and_chain(self):
        r = check(*fixture())
        self.assertTrue(r["oof_complete"])
        self.assertEqual(r["stages"],2)
        self.assertEqual([x["held_wafers"] for x in r["folds"]],[1,2])
        self.assertEqual([x["held_chips"] for x in r["folds"]],[2,2])

    def test_fit_sources_independently_checked(self):
        for key, value in [("fit_chips","a"),("fit_wafers","w1")]:
            a,b=fixture()
            b["folds"]["outer1"]["stages"][0][key].append(value)
            with self.assertRaisesRegex(ValueError,"held identity"):
                check(a,b)
        a,b=fixture()
        b["folds"]["outer1"]["stages"][1]["fit_chips"]=["c"]
        with self.assertRaisesRegex(ValueError,"fitted roster"):
            check(a,b)

    def test_dimension_and_optional_prediction_contract(self):
        a,b=fixture()
        b["folds"]["outer1"]["stages"][0]["input"]=["amp","temp"]
        with self.assertRaisesRegex(ValueError,"dimensions"):
            check(a,b)
        a,b=fixture()
        a["stages"][1]["input"]=["amp_s","temp_s"]
        with self.assertRaisesRegex(ValueError,"chains"):
            check(a,b)
        a,b=fixture()
        b["folds"]["outer1"]["predictions"]=None
        with self.assertRaisesRegex(ValueError,"OOF roster is required"):
            check(a,b)
        a["oof_required"]=False
        self.assertFalse(check(a,b)["oof_complete"])
        b["folds"]["outer1"]["predictions"]=["a","a"]
        with self.assertRaises(ValueError):
            check(a,b)

    def test_partitions_and_cli(self):
        for value in [ ["w1","w2"], ["bogus"], ["w2"] ]:
            a,b=fixture()
            a["folds"]["outer1"]=value
            with self.assertRaises(ValueError):
                check(a,b)
        a,b=fixture()
        b["folds"]["outer1"]["held_chips"]=["a","c"]
        with self.assertRaisesRegex(ValueError,"whole-wafer"):
            check(a,b)
        a,b=fixture()
        x,xp=seal(a)
        y,yp=seal(b)
        with TemporaryDirectory() as d:
            m,p=Path(d)/"m.json",Path(d)/"p.json"
            m.write_bytes(y)
            p.write_bytes(x)
            cmd=[sys.executable,str(FILE),str(p),str(m),
                 "--expected-plan-sha256",xp,"--expected-manifest-sha256",yp]
            run=subprocess.run(cmd,text=True,capture_output=True,check=True)
            self.assertEqual(json.loads(run.stdout),check(a,b))
            m.write_bytes(y+b" ")
            run=subprocess.run(cmd,text=True,capture_output=True)
            self.assertEqual(run.returncode,2)
            self.assertIn("SHA-256 mismatch",run.stderr)

    def test_independent_synthetic_roster_mutations(self):
        rng=random.Random(1810)
        for _ in range(550):
            nw=rng.randrange(2,8)
            chips={f"c{w}.{j}":f"w{w}" for w in range(nw) for j in range(rng.randrange(1,6))}
            wafers=[f"w{w}" for w in range(nw)]
            rng.shuffle(wafers)
            cut=rng.randrange(1,nw)
            plan,manifest=fixture(chips,{"f0":wafers[:cut],"f1":wafers[cut:]})
            good=check(plan,manifest)
            self.assertEqual(sum(x["held_chips"] for x in good["folds"]),len(chips))
            fold=rng.choice(("f0","f1"))
            row=manifest["folds"][fold]
            a=rng.choice(row["held_chips"])
            field=rng.choice(("fit_chips","fit_wafers","predictions"))
            if field=="fit_chips":
                row["stages"][0][field].append(a)
            elif field=="fit_wafers":
                row["stages"][0][field].append(chips[a])
            else:
                row[field].remove(a)
            with self.assertRaises(ValueError):
                check(plan,manifest)


if __name__ == "__main__":
    unittest.main()
