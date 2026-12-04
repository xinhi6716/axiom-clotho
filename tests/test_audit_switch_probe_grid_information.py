from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_probe_grid_information import audit


def receipt(**changes):
    result = {"horizons":[1,2,3,4],"pmf_a":["1/10","2/5","1/10","3/10","1/10"],
              "pmf_b":["2/5","1/10","1/10","1/10","3/10"],
              "existing_boundaries":[1],"budget":1,
              "candidates":{"early":{"boundary":0,"cost":1},
                            "equal_cut":{"boundary":2,"cost":1},
                            "late":{"boundary":3,"cost":2}}}
    result.update(changes)
    raw = json.dumps(result).encode()
    return raw,sha256(raw).hexdigest()


class ProbePlan(unittest.TestCase):
    def test_real_split_equal_cdf_and_unaffordable_alternative(self):
        r = audit(*receipt())
        self.assertEqual(r["baseline_total_variation"],"0")
        self.assertEqual(r["candidates"]["equal_cut"]["total_variation"],"0")
        self.assertEqual(r["candidates"]["late"]["total_variation"],"1/5")
        self.assertFalse(r["candidates"]["late"]["within_budget"])
        self.assertEqual(r["best_affordable_total_variation"],"3/10")
        self.assertEqual(r["affordable_maximizers"],["early"])
        self.assertTrue(r["any_affordable_breaks_indistinguishability"])

    def test_no_affordable_and_already_identifiable(self):
        s = audit(*receipt(budget=0))
        self.assertIsNone(s["best_affordable_total_variation"])
        self.assertEqual(s["affordable_maximizers"],[])
        self.assertFalse(s["any_affordable_breaks_indistinguishability"])
        r = audit(*receipt(existing_boundaries=[0],candidates={"new":{"boundary":1,"cost":1}}))
        self.assertEqual(r["baseline_total_variation"],"3/10")
        self.assertFalse(r["candidates"]["new"]["breaks_baseline_indistinguishability"])

    def test_tied_budget_optima_and_strict_new_index(self):
        r = audit(*receipt(pmf_b=["1/10","2/5","1/10","3/10","1/10"],budget=2))
        self.assertEqual(r["affordable_maximizers"],["early","equal_cut","late"])
        for candidates in (
            {"duplicate":{"boundary":1,"cost":1}},
            {"one":{"boundary":0,"cost":1},"two":{"boundary":0,"cost":0}},
            {"boolean":{"boundary":True,"cost":1}},
        ):
            with self.assertRaisesRegex(ValueError,"candidate boundary"):
                audit(*receipt(candidates=candidates))

    def test_independent_subset_definition_of_total_variation(self):
        rng = random.Random(412412)
        for _ in range(350):
            n = rng.randrange(2,8)
            a = [rng.randrange(1,12) for _ in range(n)]
            b = [rng.randrange(1,12) for _ in range(n)]
            p,q = ([F(x,sum(v)) for x in v] for v in (a,b))
            cuts = [j for j in range(n-1) if rng.randrange(2)]
            added = {str(j):{"boundary":j,"cost":rng.randrange(5)}
                     for j in range(n-1) if j not in cuts}
            r = audit(*receipt(horizons=list(range(1,n)), pmf_a=list(map(str,p)), pmf_b=list(map(str,q)),
                               existing_boundaries=cuts,candidates=added,budget=2))
            want = {}
            for k, row in added.items():
                groups = sorted([*cuts,row["boundary"],n-1])
                assignment = [next(j for j,x in enumerate(groups) if i<=x) for i in range(n)]
                delta = max(abs(sum(p[i]-q[i] for i in range(n) if (mask >> assignment[i])&1))
                            for mask in range(1 << len(groups)))
                self.assertEqual(F(r["candidates"][k]["total_variation"]),delta)
                if row["cost"]<=2:
                    want[k]=delta
            self.assertEqual(r["affordable_maximizers"],sorted(k for k,d in want.items() if d==max(want.values())))

    def test_actual_cli_pin(self):
        raw,pin=receipt()
        script=Path(__file__).resolve().parents[1]/"tools"/"audit_switch_probe_grid_information.py"
        with TemporaryDirectory() as dest:
            p=Path(dest)/"test.json"
            p.write_bytes(raw)
            args=[sys.executable,str(script),str(p),"--expected-sha256",pin]
            done=subprocess.run(args,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            self.assertEqual(json.loads(done.stdout),audit(raw,pin))
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(args,capture_output=True).returncode,2)


if __name__=="__main__":
    unittest.main()
