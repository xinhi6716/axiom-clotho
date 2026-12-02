from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import minimum_probe_source_coverage

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class SourceBudgetTests(unittest.TestCase):
    def test_exhaustive_deletion_oracle(self):
        offsets = list(map(F, ("-3", "-1", "0", "1/3", "3")))
        groups = set("ABC")
        support = [[(F(-3),F(3))], [(F(-3),F(-1)),(F(1,3),F(3))],
                   [(F(-3),F(-3)),(F(1,3),F(1,3))], [(F(-1),F(1,3))]]
        ncases = 0
        for labels in product(sorted(groups), repeat=len(offsets)):
            membership = dict(zip(offsets, labels))
            for pieces,radius in product(support, map(F, ("0", "1/3", "1", "11/6", "3"))):
                n,witness,loss = minimum_probe_source_coverage(pieces, membership, radius)
                self.assertTrue(any(a <= witness <= b for a,b in pieces))
                self.assertEqual(loss, sorted({g for x,g in membership.items() if abs(x-witness)<=radius}))
                # Delete each source subset; worst distance over a closed interval
                # occurs at an endpoint or at a surviving pair's bisector.
                smallest_failure = None
                for k in range(4):
                    for removed in combinations(sorted(set(labels)), k):
                        left = [x for x,g in membership.items() if g not in removed]
                        points = [x for ab in pieces for x in ab] + [
                            (x+y)/2 for x,y in combinations(left,2)
                            if any(a <= (x+y)/2 <= b for a,b in pieces)]
                        if not left or any(all(abs(y-x)>radius for x in left) for y in points):
                            smallest_failure = k
                            break
                    if smallest_failure is not None:
                        break
                self.assertEqual(n,smallest_failure)
                ncases += 1
        self.assertEqual(ncases,4860)

    def test_cli_closed_boundary_and_pinned_sources(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t)
            files = {}
            for name, data in {
                "references": b"reference,offset_lower,offset_upper\nR,-1,1\n",
                "probe-grid": b"offset,reservation\n-1,mandatory\n0,mandatory\n1,mandatory\n",
                "probe-source-groups": b"source_id,offset\nA,-1\nB,0\nC,1\n",
            }.items():
                path = work / (name + ".csv")
                path.write_bytes(data)
                files[name] = ["--" + name, str(path), "--" + name + "-sha256", sha256(data).hexdigest()]
            base = [sys.executable, str(CLI), "--offset-low=-1", "--offset-high=1",
                    "--max-invalid=0", "--audit-probe-source-loss-budget"]
            def run(radius, declared=True):
                return subprocess.run(base + ["--probe-grid-max-distance", radius] +
                                      sum((flags for name,flags in files.items()
                                           if declared or name != "probe-source-groups"), []),
                                      text=True, capture_output=True)
            for radius, expected, minimum in [("2",2,3),("1",1,2),("0.49",None,0)]:
                out = run(radius)
                self.assertEqual(out.returncode, 0, out.stderr)
                budget = json.loads(out.stdout)["probe_grid_plan"]["reserved_source_loss_budget"]
                self.assertEqual(budget["maximum_guaranteed_source_losses"], expected)
                self.assertEqual(budget["minimum_distinct_covering_sources"], minimum)
                self.assertEqual(len(budget["losing_all_of_these_sources_breaks_coverage"]),minimum)
            self.assertEqual(run("1", False).returncode, 2)


if __name__ == "__main__":
    unittest.main()
