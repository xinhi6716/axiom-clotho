from hashlib import sha256
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.fit_switch_interval_baseline import audit


FILE=Path(__file__).resolve().parents[1]/"tools"/"fit_switch_interval_baseline.py"


def receipt(chips, *, steps=120, split="TRAIN_ONLY", tolerance="1/100000000", h=None):
    doc={"horizons":[1,2,4] if h is None else h,"split":split,"tolerance":tolerance,
         "max_iterations":steps,"observations":{
             f"private-chip-{name}":[{"earliest_index":a,"latest_index":b} for a,b in data]
             for name,data in chips.items()}}
    raw=json.dumps(doc).encode()
    return raw,sha256(raw).hexdigest()


class TestSwitchIntervalFit(unittest.TestCase):
    def test_disjoint_partition_masses_not_within_bin_identification(self):
        r=audit(*receipt({"dense":[(0,1)]*9,"small-1":[(2,3)],"small-2":[(2,3)]}))
        self.assertEqual(r["status"],"APPROX_OBJECTIVE_GAP_WITHIN_TOLERANCE")
        pmf=r["fit_artifact"]["pmf"]
        for a,b in zip(pmf,[1/6,1/6,1/3,1/3]):
            self.assertAlmostEqual(a,b)
        self.assertAlmostEqual(sum(pmf[:2]),1/3)
        self.assertEqual(r["diagnostics"]["training_intervals"],11)
        self.assertNotIn("private-chip-",json.dumps(r))
        self.assertNotIn("earliest_index",json.dumps(r))

    def test_overlapping_intervals_converge_without_floor(self):
        r=audit(*receipt({"left":[(0,1)],"right":[(1,2)]}))
        self.assertEqual(r["status"],"APPROX_OBJECTIVE_GAP_WITHIN_TOLERANCE")
        p=r["fit_artifact"]["pmf"]
        self.assertGreaterEqual(p[1],1-2e-8)
        self.assertEqual(p[-1],0)
        self.assertGreater(r["diagnostics"]["final_mean_log_likelihood"],-1e-8)
        self.assertLessEqual(r["diagnostics"]["objective_gap_upper_bound_estimate"],1e-8)

    def test_nonconvergence_is_explicit_and_ambiguous_starts_remain_uniform(self):
        r=audit(*receipt({"left":[(0,1)],"right":[(1,2)]},steps=1))
        self.assertEqual(r["status"],"ITERATION_LIMIT_NO_CONVERGENCE_CERTIFICATE")
        self.assertGreater(r["diagnostics"]["objective_gap_upper_bound_estimate"],0)
        r=audit(*receipt({"all":[(0,3)]}))
        self.assertEqual(r["diagnostics"]["em_iterations"],0)
        self.assertEqual(r["fit_artifact"]["pmf"],[.25]*4)

    def test_exact_label_weight_oracle(self):
        rng=random.Random(49049)
        for _ in range(450):
            probs=[0.]*4
            chips={}
            n=rng.randint(1,12)
            for i in range(n):
                labels=[rng.randrange(4) for _ in range(rng.randint(1,8))]
                chips[i]=[(j,j) for j in labels]
                for j in labels:
                    probs[j]+=1/(n*len(labels))
            r=audit(*receipt(chips))
            self.assertAlmostEqual(sum(r["fit_artifact"]["pmf"]),1.)
            for p,q in zip(r["fit_artifact"]["pmf"],probs):
                self.assertAlmostEqual(p,q)
            self.assertAlmostEqual(sum(p*math.log(p) for p in probs if p),
                                   r["diagnostics"]["final_mean_log_likelihood"])

    def test_holdout_rejected_malformed_and_cli_codes(self):
        with self.assertRaises(ValueError):
            audit(*receipt({"one":[(0,0)]},split="HELD"))
        with self.assertRaises(ValueError):
            audit(*receipt({"one":[(2,1)]}))
        raw,pin=receipt({"left":[(0,1)],"right":[(1,2)]},steps=1)
        with TemporaryDirectory() as name:
            p=Path(name)/"train.json"
            p.write_bytes(raw)
            command=[sys.executable,str(FILE),str(p),"--expected-sha256",pin]
            process=subprocess.run(command,text=True,capture_output=True)
            self.assertEqual(process.returncode,1)
            self.assertEqual(json.loads(process.stdout),audit(raw,pin))
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(command,capture_output=True).returncode,2)


class PortableRationalPmfTests(unittest.TestCase):
    def test_deterministic_apportionment_preserves_exact_sum_and_support(self):
        from fractions import Fraction
        from tools.fit_switch_interval_baseline import portable_pmf
        pmf, delta = portable_pmf([0.0, 0.6, 0.4, 1e-200])
        self.assertEqual(sum(map(Fraction, pmf)),1)
        self.assertEqual(pmf[0],"0")
        self.assertEqual(pmf[-1],"1/1000000000000000")
        self.assertLess(Fraction(delta),Fraction(1,10**13))
        self.assertEqual(portable_pmf([0.0, 0.6, 0.4, 1e-200]),(pmf,delta))


if __name__=="__main__":
    unittest.main()
