from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_linear_recipe_margin import audit


def pack(obj):
    raw=json.dumps(obj).encode()
    return raw,sha256(raw).hexdigest()


def simple():
    return {"model":{"intercept":"2","coefficients":{"x":"1"}},
            "nuisances":{"offset":["-2","2"]},
            "recipes":{"baseline":{"x":{"nominal":"0","loadings":{"offset":"1"},"residual":["0","0"]}},
                       "candidate":{"x":{"nominal":"1","loadings":{"offset":"1"},"residual":["0","0"]}}}}


class FrozenRecipeTest(unittest.TestCase):
    def test_shared_calibration_cancels_in_pair_but_not_independent_arms(self):
        got=audit(*pack(simple()))
        self.assertEqual(got["independent_arm_relaxation"],["-3","5"])
        self.assertEqual(got["paired_margin"],{"minimum":"1","maximum":"1"})
        self.assertEqual(got["ordering"],"CANDIDATE_ALWAYS_HIGHER")
        self.assertEqual(got["fits_performed"],0)

    def test_exact_corners_and_witnesses(self):
        rng=random.Random(20261204)
        for _ in range(480):
            coef={f:str(rng.randint(-3,3)) for f in "xy"}
            shared={i:list(map(str, sorted(rng.choices(range(-3,4),k=2)))) for i in "uv"}
            rows={arm:{f:{"nominal":str(rng.randint(-3,3)),
                          "loadings":{i:str(rng.randint(-3,3)) for i in shared},
                          "residual":list(map(str,sorted(rng.choices(range(-3,4),k=2))))}
                       for f in coef} for arm in ("baseline","candidate")}
            model={"model":{"intercept":"0.125","coefficients":coef},"recipes":rows,"nuisances":shared}
            def score(arm,u,err):
                return Fraction("0.125")+sum(Fraction(coef[f])*(Fraction(rows[arm][f]["nominal"])
                    +sum(Fraction(rows[arm][f]["loadings"][i])*Fraction(u[i]) for i in shared)
                    +Fraction(err[f])) for f in coef)
            bounds=list(shared.values())+[row["residual"] for arm in rows.values() for row in arm.values()]
            scored=[(score("baseline",dict(zip(shared,z)),dict(zip(coef,z[2:4]))),
                     score("candidate",dict(zip(shared,z)),dict(zip(coef,z[4:])))) for z in product(*bounds)]
            got=audit(*pack(model))
            margins=[b-a for a,b in scored]
            self.assertEqual(got["paired_margin"],{"minimum":str(min(margins)),"maximum":str(max(margins))})
            for name in ("minimum","maximum"):
                w=got[name+"_witness"];u=w["shared_nuisances"]
                a,b=(score(arm,u,w[arm+"_residuals"]) for arm in rows)
                self.assertEqual(str(b-a),got["paired_margin"][name])

    def test_cli_pin_and_bad_receipt(self):
        root=Path(__file__).resolve().parents[1]
        raw,h=pack(simple())
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"receipt.json";p.write_bytes(raw)
            cmd=[sys.executable,str(root/"tools/audit_frozen_linear_recipe_margin.py"),str(p),"--expected-sha256"]
            q=subprocess.run(cmd+[h],capture_output=True)
            self.assertEqual(q.returncode,0,q.stderr)
            self.assertEqual(json.loads(q.stdout)["sha256"],h)
            self.assertEqual(subprocess.run(cmd+["0"*64],capture_output=True).returncode,2)
            modified=simple();modified["nuisances"].clear()
            with self.assertRaises(ValueError):audit(*pack(modified))
            arbitrary=simple();arbitrary["model"]["coefficients"]["x"]=True
            with self.assertRaises(ValueError):audit(*pack(arbitrary))
            duplicate=b'{"model":{},"model":{}}'
            with self.assertRaises(ValueError):audit(duplicate,sha256(duplicate).hexdigest())


if __name__=="__main__":
    unittest.main()
