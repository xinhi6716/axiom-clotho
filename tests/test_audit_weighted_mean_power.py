from fractions import Fraction as F
from itertools import combinations_with_replacement,product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_weighted_mean_power import signed_mean_power


class MeanPowerAudit(unittest.TestCase):
    def cli(self, data):
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest)/"evidence.json"
            path.write_text(json.dumps(data) if isinstance(data, dict) else data)
            return subprocess.run([sys.executable,"tools/audit_weighted_mean_power.py",str(path)],
                                  capture_output=True,text=True)

    def test_real_cli_signed_decision_and_exact_boundary(self):
        data = dict(weighting="DECLARED_IDENTICAL_NONNEGATIVE_NORMALIZED",
                    voltage_v_range=["-1","1"],current_a_range=["-1","1"],
                    mean_voltage_v="0",mean_current_a="0")
        for cap, code, status in [
            (None,0,"ENVELOPE_ONLY"),
            ("1",0,"GUARANTEED_WITHIN_BOUND"),
            ("0.999999999999999999999999999999",1, "NOT_GUARANTEED_BY_MARGINALS"),
        ]:
            with self.subTest(cap=cap):
                d = dict(data)
                if cap is not None:
                    d["max_abs_signed_mean_power_w"] = cap
                p = self.cli(d)
                self.assertEqual(p.returncode,code,p.stderr)
                self.assertEqual(json.loads(p.stdout),
                                 {**({"max_abs_signed_mean_power_w":str(F(cap))} if cap else {}),
                                  "status":status,"signed_mean_power_w":["-1","1"],"product_of_means_w":"0"})
        opposite = dict(data, voltage_v_range=["-2","-2"], mean_voltage_v="-2",
                        current_a_range=["1","3"], mean_current_a="2",max_abs_signed_mean_power_w="3")
        p = self.cli(opposite)
        self.assertEqual(p.returncode,1)
        self.assertEqual(json.loads(p.stdout)["status"],"EVERY_COMPATIBLE_LAW_VIOLATES")
        self.assertEqual(json.loads(p.stdout)["signed_mean_power_w"],["-4","-4"])
        for bad in (dict(data, weighting="SAME_ROW"), dict(data, mean_voltage_v="2"),
                    dict(data,mean_voltage_v=0),dict(data,max_abs_signed_mean_power_w="-1"),
                    '{"weighting":"SAME_ROW","weighting":"DECLARED_IDENTICAL_NONNEGATIVE_NORMALIZED"}'):
            self.assertEqual(self.cli(bad).returncode,2)

    def test_all_corner_mixtures_on_signed_box_grid(self):
        # Enumerate empirical laws on four equal atoms; for all attainable
        # marginal means, the extremizing corner laws are on this same grid.
        ranges = list(combinations_with_replacement([-3,-1,0,1,3],2))
        for (a,b),(c,d) in product(ranges,repeat=2):
            atoms = list(product((a,b),(c,d)))
            by_means = {}
            for roster in combinations_with_replacement(atoms,4):
                v,i = (F(sum(x),4) for x in zip(*roster))
                by_means.setdefault((v,i),[]).append(F(sum(x*y for x,y in roster),4))
            for (v,i),values in by_means.items():
                self.assertEqual(signed_mean_power((F(a),F(b)),(F(c),F(d)),v,i),(min(values),max(values)))
