from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations, permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_scalar_response_path import audit


def fixture(features=((0,0),(1,0),(1,1),(0,1)), radii=("1/10",)*4,
            gain=2, width=1):
    scope = dict(device_id="dev0", achieved_probe_id="checked-probe",
                 metric_id="frozen-two-coordinate-scaling")
    return dict(scope,scalar_budget=dict(scope,certificate_id="external-gain-and-range",
                         independent_of_test_responses=True,gain_upper=gain,state_range_upper=width),
                simultaneous_error_certificate=dict(scope,certificate_id="acquisition-bound",
                         simultaneous_bounds_verified=True),
                preparations=[dict(scope,preparation_id=key,features=list(p),radius=r)
                              for key,p,r in zip("ABCD",features,radii,strict=True)])


class ScalarResponsePathTest(unittest.TestCase):
    def test_square_detects_what_every_pair_misses(self):
        got = audit(fixture())
        self.assertEqual(got["status"],"EXCLUDES_BOUNDED_SCALAR_FAMILY")
        self.assertEqual(got["path_lower"],"12/5")
        self.assertEqual(got["budget"],"2")
        self.assertFalse(got["pair_excludes"])
        self.assertEqual(got["path_order"],list("ABCD"))
        self.assertEqual(got["path_edge_lower"],["4/5"]*3)
        self.assertEqual(got["max_edge_pairs"],[["A","C"],["B","D"]])
        self.assertEqual(got["order_count"],12)

    def test_upper_limit_equality_and_overlapping_errors_do_not_exclude(self):
        equal = audit(fixture(radii=("1/5",)*4,gain="9/5"))
        self.assertEqual(equal["path_lower"],equal["budget"])
        self.assertEqual(equal["status"],"INCONCLUSIVE")
        wider = audit(fixture(radii=(1,)*4,gain=0))
        self.assertEqual(wider["path_lower"],"0")
        self.assertEqual(wider["status"],"INCONCLUSIVE")
        self.assertFalse(wider["pair_excludes"])

    def test_constructed_scalar_trajectory_retains_its_actual_budget(self):
        # 3-4-5 trajectory and independently valid noisy shifts in y.
        features = [[3*i,4*i+offset] for i,offset in enumerate((1,-1,-1,1))]
        doc=fixture(features,(1,)*4,gain=5,width=3)
        out=audit(doc)
        self.assertEqual(out["status"],"INCONCLUSIVE")
        self.assertLessEqual(Fraction(out["path_lower"]),15)
        doc["preparations"].reverse()
        self.assertEqual(audit(doc),out)

    def test_rational_metric_rounds_down_even_just_below_limit(self):
        # All points repeated except one displaced by distance sqrt(2).
        d=fixture(((0,0),(0,0),(0,0),(1,1)),(0,)*4,gain="1.414213562373")
        out=audit(d)
        self.assertEqual(out["path_lower"],"1414213562373/1000000000000")
        self.assertEqual(out["status"],"INCONCLUSIVE")

    def test_literal_decimal_oracle_for_all_four_subsets_of_nine_points(self):
        samples = tuple(product(range(3),repeat=2))
        def edge(points,rs,i,j):
            n=sum((x-y)**2 for x,y in zip(points[i],points[j]))
            with localcontext() as ctx:
                ctx.prec=90
                floor=Fraction(int(Decimal(n).sqrt()*10**12),10**12)
            return max(0,floor-rs[i]-rs[j])
        seen=0
        for points in combinations(samples,4):
            for rs in product((Fraction(0),Fraction(1,10)),repeat=4):
                all_orders=[(sum(edge(points,rs,i,j) for i,j in zip(order,order[1:])),order)
                            for order in permutations(range(4))]
                independently=min(all_orders)
                got=audit(fixture(points,list(map(str,rs)),gain=3))
                self.assertEqual(Fraction(got["path_lower"]),independently[0])
                self.assertEqual(got["path_order"],["ABCD"[i] for i in independently[1]])
                self.assertEqual(got["status"],
                   "EXCLUDES_BOUNDED_SCALAR_FAMILY" if independently[0]>3 else "INCONCLUSIVE")
                seen+=1
        self.assertEqual(seen,2016)

    def test_closed_scope_and_qualification_contract(self):
        for path, value in [
            (("scalar_budget","device_id"),"other"),
            (("scalar_budget","gain_upper"),0.2),
            (("scalar_budget","state_range_upper"),"1/0"),
            (("scalar_budget","independent_of_test_responses"),1),
            (("simultaneous_error_certificate","metric_id"),"other"),
            (("simultaneous_error_certificate","simultaneous_bounds_verified"),False),
            (("preparations",0,"achieved_probe_id"),"nominal-not-achieved"),
            (("preparations",0,"preparation_id"),"B"),
            (("preparations",0,"radius"),"-1/20"),
            (("preparations",0,"features"),[False,0]),
        ]:
            doc=deepcopy(fixture())
            edit=doc
            for key in path[:-1]:
                edit=edit[key]
            edit[path[-1]]=value
            with self.subTest(path=path,value=value),self.assertRaises(ValueError):
                audit(doc)
        doc=fixture()
        doc["preparations"].pop()
        with self.assertRaises(ValueError):
            audit(doc)
        doc=fixture()
        doc["metric_id"]=None
        with self.assertRaises(ValueError):
            audit(doc)

    def test_cli_writes_strict_json_and_rejects_duplicate_keys(self):
        tool=Path(__file__).resolve().parents[1]/"tools/audit_scalar_response_path.py"
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"r.json"
            p.write_text(json.dumps(fixture()))
            result=subprocess.run([sys.executable,str(tool),str(p)],
                                  text=True,capture_output=True,check=True)
            self.assertEqual(json.loads(result.stdout),audit(fixture()))
            p.write_text('{"achieved_probe_id":"x","achieved_probe_id":"y"}')
            result=subprocess.run([sys.executable,str(tool),str(p)],
                                  text=True,capture_output=True)
            self.assertEqual(result.returncode,2)
            self.assertIn("duplicate JSON key",result.stderr)


if __name__ == "__main__":
    unittest.main()
