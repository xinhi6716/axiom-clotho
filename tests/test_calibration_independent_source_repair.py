from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import repair_with_independent_source

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


def covered(target, probes, radius):
    if not probes:
        return False
    points = [p for pair in target for p in pair]
    for a, b in combinations(probes, 2):
        middle = (F(a)+b)/2
        if any(lo <= middle <= hi for lo, hi in target):
            points.append(middle)
    return all(min(abs(p-x) for x in probes) <= radius for p in points)


class IndependentRepairTests(unittest.TestCase):
    def test_exact_against_all_subsets_and_deletions(self):
        grid = list(map(F, ("-2", "-1.5", "-0.5", "0", "0.5", "1.5", "2")))
        targets = [
            [(F(-2), F(2))],
            [(F(-2), F("-0.5")), (F("0.5"), F(2))],
            [(F(-2), F(-2)), (F(0), F(0)), (F(2), F(2))],
            [(F(-2), F("-1.5")), (F(0), F(2))],
        ]
        n = 0
        for target in targets:
            active = [x for x in grid if any(lo <= x <= hi for lo, hi in target)]
            for state in product("AB+", repeat=len(active)):
                groups = dict((x,label) for x,label in zip(active,state) if label != "+")
                optional = [x for x,label in zip(active,state) if label == "+"]
                for r in (F(0),F("0.5"),F(1),F("2.5")):
                    got, chosen, _ = repair_with_independent_source(target, groups, optional, r)
                    if not covered(target, list(groups), r):
                        self.assertEqual(got, "NOMINAL_BASELINE_UNCOVERED")
                        self.assertIsNone(chosen)
                    else:
                        def holds(extra):
                            joined = {**groups, **dict.fromkeys(extra, "new")}
                            return all(covered(target, [p for p,g in joined.items() if g != f], r)
                                       for f in set(joined.values()))
                        best = next((k for k in range(len(optional)+1)
                                     if any(holds(c) for c in combinations(optional,k))), None)
                        if best is None:
                            self.assertEqual(got, "NO_GRID_REPAIR")
                            self.assertIsNone(chosen)
                        else:
                            self.assertEqual(got, "REPAIR_AVAILABLE" if best else "ALREADY_REDUNDANT")
                            self.assertEqual(len(chosen), best)
                            self.assertEqual(len(set(chosen)), best)
                            self.assertTrue(set(chosen) <= set(optional))
                            self.assertTrue(holds(chosen))
                    n += 1
        self.assertEqual(n, 14688)

    def test_cli_adds_frozen_backup_fails_closed_and_preserves_existing_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            refs=work/"refs.csv"
            refs.write_text("reference,offset_lower,offset_upper\nA,0,4\n")
            grid=work/"grid.csv"
            src=work/"groups.csv"
            sha=lambda x: sha256(x.read_bytes()).hexdigest()
            def run(data, mapping, plan=True, pin=True, radius="1"):
                grid.write_text("offset,reservation\n"+data)
                src.write_text("source_id,offset\n"+mapping)
                args=[sys.executable,str(CLI),"--references",str(refs),"--references-sha256",sha(refs),
                      "--offset-low=0","--offset-high=4","--max-invalid=0",
                      "--probe-grid",str(grid),"--probe-grid-sha256",sha(grid),"--probe-grid-max-distance",radius]
                if pin:
                    args += ["--probe-source-groups",str(src),"--probe-source-groups-sha256",sha(src)]
                if plan:
                    args += ["--plan-independent-probe-source"]
                return subprocess.run(args, capture_output=True, text=True, check=False)
            mandatory="0,mandatory\n2,mandatory\n4,mandatory\n"
            optional="0.5,optional\n2.5,optional\n3.5,optional\n"
            mapping="old,0\nold,2\nold,4\n"
            p=run(mandatory+optional,mapping)
            self.assertEqual(p.returncode,0,p.stderr)
            report=json.loads(p.stdout)["probe_grid_plan"]
            self.assertEqual(report.pop("independent_source_repair"),{
                "status":"REPAIR_AVAILABLE","minimum_additional_probe_count":3,
                "additional_offsets_exact":["1/2","5/2","7/2"],"uncovered_boundary_exact":None})
            unchanged=run(mandatory+optional,mapping,plan=False)
            self.assertEqual(report,json.loads(unchanged.stdout)["probe_grid_plan"])
            q=run(mandatory+optional,mapping,radius="0.9")
            self.assertEqual(json.loads(q.stdout)["probe_grid_plan"]["independent_source_repair"]["status"],
                             "NOMINAL_BASELINE_UNCOVERED")
            q=run(mandatory+"0.5,optional\n",mapping)
            self.assertEqual(json.loads(q.stdout)["probe_grid_plan"]["independent_source_repair"]["status"],
                             "NO_GRID_REPAIR")
            self.assertEqual(run(mandatory+optional,mapping,pin=False).returncode,2)


if __name__=="__main__":
    unittest.main()
