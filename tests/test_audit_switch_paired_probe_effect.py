from fractions import Fraction
from hashlib import sha256
from itertools import product
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_paired_probe_effect import audit, DESCRIPTIVE, RANDOMIZED

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_paired_probe_effect.py"


def documents(rows, assignment=RANDOMIZED):
    d = {"assignment": assignment, "final_elapsed_s": "2.0", "pairs": {}}
    o = {"final_elapsed_s": 2, "pairs": {}}
    for i,(a,b) in enumerate(rows):
        pair, e, c = f"P{i}", f"E{i}", f"C{i}"
        ordering = [e,c] if i%2 else [c,e]
        d["pairs"][pair] = dict(early_unit=e, control_unit=c,
                                planned_acquisition_order=ordering.copy())
        o["pairs"][pair] = dict(early=a,control=b,
                                observed_acquisition_order=ordering.copy())
    return d,o


def sealed(d,o):
    data = [json.dumps(z, sort_keys=True).encode() for z in (d,o)]
    keys = dict(zip(("expected_design_sha256","expected_outcomes_sha256"),
                    [sha256(z).hexdigest() for z in data]))
    return data, keys


def run(d,o):
    data,k = sealed(d,o)
    return audit(*data, **k)


class ProbeTests(unittest.TestCase):
    def test_complete_descriptive_and_randomized(self):
        d,o = documents([(1,0)]*3+[(0,1),(1,1)])
        a = run(d,o)
        self.assertEqual(a["observed_whole_roster_risk_difference"],"2/5")
        self.assertEqual(a["sharp_null_increase_upper_tail_p"],"5/16")
        self.assertEqual(a["observed_order_counts"],{"EARLY_FIRST":2,"CONTROL_FIRST":3})
        d["assignment"] = DESCRIPTIVE
        self.assertEqual(run(d,o)["inference_status"],"NOT_RANDOMIZED")
        self.assertIsNone(run(d,o)["sharp_null_increase_upper_tail_p"])

    def test_unknown_retained_and_bad_order_withheld(self):
        d,o = documents([(1,0),(None,0),(None,None),(1,None)])
        a = run(d,o)
        self.assertEqual(a["whole_roster_early_minus_control_risk_difference_bounds"],["0","1"])
        self.assertEqual(a["pairs_with_unknown_endpoint"],3)
        self.assertIsNone(a["sharp_null_increase_upper_tail_p"])
        d,o = documents([(0,0)])
        o["pairs"]["P0"]["observed_acquisition_order"].reverse()
        a = run(d,o)
        self.assertEqual(a["order_protocol_deviations"],1)
        self.assertEqual(a["observed_whole_roster_risk_difference"],"0")
        self.assertIsNone(a["sharp_null_increase_upper_tail_p"])

    def test_external_checks_are_fail_closed(self):
        d,o = documents([(1,1),(0,0)])
        cases = [
            (d,{**o,"final_elapsed_s":3}),
            (d,{**o,"pairs":{"P0":o["pairs"]["P0"]}}),
            (d,{**o,"pairs":{**o["pairs"],"P1":{**o["pairs"]["P1"],"early":True}}}),
        ]
        duplicate = copy.deepcopy(d)
        duplicate["pairs"]["P1"]["early_unit"]="E0"
        cases.append((duplicate,o))
        for input_pair in cases:
            with self.assertRaises(ValueError):
                run(*input_pair)

    def test_independent_binary_completion_and_permutation_oracle(self):
        rng = random.Random(412)
        for v in range(700):
            n=rng.randint(1,6)
            choices=(0,1,None) if v%2 else (0,1)
            rows=[(rng.choice(choices),rng.choice(choices)) for _ in range(n)]
            unknown=sum(y is None for row in rows for y in row)
            result=run(*documents(rows))
            totals=[]
            for fill in product((0,1),repeat=unknown):
                it=iter(fill)
                valid=[tuple(next(it) if y is None else y for y in pair) for pair in rows]
                totals.append(sum(a-b for a,b in valid))
            self.assertEqual(result["whole_roster_early_minus_control_risk_difference_bounds"],
                             [str(Fraction(x,n)) for x in (min(totals),max(totals))])
            if not unknown:
                diffs=[a-b for a,b in rows]
                extreme=sum(sum(s*z for s,z in zip(signs,diffs))>=sum(diffs)
                            for signs in product((-1,1), repeat=n))
                self.assertEqual(result["sharp_null_increase_upper_tail_p"],str(Fraction(extreme,2**n)))

    def test_cli_verified_and_hash_tamper(self):
        d,o=documents([(None,1), (0,0)])
        data,pins=sealed(d,o)
        with TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"d.json",Path(tmp)/"o.json"
            a.write_bytes(data[0]); b.write_bytes(data[1])
            cmd=[sys.executable,str(FILE),str(a),str(b),
                 "--expected-design-sha256",pins["expected_design_sha256"],
                 "--expected-outcomes-sha256",pins["expected_outcomes_sha256"]]
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,1,p.stderr)
            self.assertEqual(json.loads(p.stdout)["planned_pairs"],2)
            b.write_bytes(data[1]+b" ")
            p=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,2,p.stderr)
            self.assertIn("SHA-256",p.stderr)

if __name__ == "__main__":
    unittest.main()
