from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import robust_radius_after_source_losses


class SourceRadiusTests(unittest.TestCase):
    def test_independent_subsets_and_bisectors(self):
        offsets = list(map(F, ["-3","-1","0","2/3","3"]))
        targets = [[(F(-3),F(3))], [(F(-3),F(-2)),(F(1,3),F(3))],
                   [(F(-3),F(-3)),(F(1,3),F(1,3))]]
        count = 0
        for labels, support in product(product("ABC",repeat=5), targets):
            membership = dict(zip(offsets,labels))
            groups = sorted(set(labels))
            for k in range(len(groups)+1):
                actual = robust_radius_after_source_losses(support,membership,k)
                if k == len(groups):
                    self.assertIsNone(actual)
                else:
                    distances = []
                    for lost in combinations(groups,k):
                        left = [x for x in offsets if membership[x] not in lost]
                        candidates = [x for pair in support for x in pair]
                        for a,b in combinations(left,2):
                            mid = (a+b)/2
                            if any(lo<=mid<=hi for lo,hi in support):
                                candidates.append(mid)
                        distances += [min(abs(x-p) for x in left) for p in candidates]
                    r,p,removed,x = actual
                    self.assertEqual(r,max(distances))
                    self.assertEqual(len(set(removed)),k)
                    self.assertTrue(any(lo<=p<=hi for lo,hi in support))
                    remaining = [y for y in offsets if membership[y] not in removed]
                    self.assertIn(x,remaining)
                    self.assertEqual(abs(x-p),r)
                    self.assertEqual(min(abs(y-p) for y in remaining),r)
                count += 1
        self.assertEqual(count,2628)

    def test_cli_distinct_losses_and_gate_unchanged(self):
        cli = Path(__file__).resolve().parents[1]/"tools/audit_calibration_reference_support.py"
        with tempfile.TemporaryDirectory() as td:
            args = [sys.executable,str(cli),"--offset-low=-1","--offset-high=1",
                    "--max-invalid=0","--probe-grid-max-distance","0.5","--require-admissible"]
            files = {
                "references":b"reference,offset_lower,offset_upper\nR,-1,1\n",
                "probe-grid":b"offset,reservation\n-1,mandatory\n0,mandatory\n1,mandatory\n",
                "probe-source-groups":b"source_id,offset\nA,-1\nB,0\nC,1\n",
            }
            for key,value in files.items():
                path = Path(td)/key
                path.write_bytes(value)
                args += ["--"+key,str(path),"--"+key+"-sha256",sha256(value).hexdigest()]
            for k,r in ((0,"1/2"),(1,"1"),(2,"2"),(3,None)):
                run = subprocess.run(args+["--probe-source-loss-radius",str(k)],capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr)
                out = json.loads(run.stdout)["probe_grid_plan"]["reserved_radius_under_source_loss"]
                self.assertEqual(out["worst_distance_exact"],r)
                self.assertEqual(len(out["lost_source_witness_ids"]),k)
                self.assertIs(out["meets_requested_maximum_distance"],(k==0) if r else None)
            self.assertEqual(subprocess.run(args+["--probe-source-loss-radius","-1"],capture_output=True).returncode,2)
