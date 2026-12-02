from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import worst_after_one_probe_source_loss

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class ProbeSourceTests(unittest.TestCase):
    def test_exact_correlated_loss_against_explicit_deletion(self):
        grid = [-3, F(-5, 2), F(-1, 3), F(4, 7), 1, F(5, 2)]
        support = [
            [(F(-3), F(3))],
            [(F(-3), F(-1, 3)), (F(4, 7), F(5, 2))],
            [(F(-3), F(-3)), (F(-1, 3), F(1))],
            [(F(0), F(0)), (F(3, 2), F(3, 2))],
            [(F(-2), F(-1, 2)), (F(7, 8), F(3))],
        ]
        total = 0
        for pieces in support:
            for labels in product("ABC", repeat=len(grid)):
                group_at = dict(zip(grid, labels))
                actual = worst_after_one_probe_source_loss(pieces, group_at)
                if len(set(labels)) < 2:
                    self.assertIsNone(actual)
                    continue
                expected = F(-1)
                for failed in set(labels):
                    remaining = [F(x) for x, g in group_at.items() if g != failed]
                    points = [p for pair in pieces for p in pair]
                    # Independent all-pairs crossings, even nonadjacent.
                    points += [(x+y)/2 for x,y in combinations(remaining,2)
                               if any(a <= (x+y)/2 <= b for a,b in pieces)]
                    expected = max(expected, *(min(abs(p-x) for x in remaining) for p in points))
                distance, target, failed, survivor = actual
                rem = {x for x in group_at if group_at[x] != failed}
                self.assertEqual(distance, expected)
                self.assertTrue(any(lo <= target <= hi for lo,hi in pieces))
                self.assertIn(survivor, rem)
                self.assertEqual(distance, abs(target-survivor))
                self.assertEqual(distance, min(abs(target - x) for x in rem))
                total += 1
        self.assertEqual(total, 3630)

    def test_cli_grouped_loss_vs_single_offset_and_pinned_partition(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t)
            refs = work / "refs.csv"
            grid = work / "grid.csv"
            groups = work / "groups.csv"
            refs.write_bytes(b"reference,offset_lower,offset_upper\nL,-4,-2\nR,2,4\n")
            grid.write_bytes(b"offset,reservation\n-4,mandatory\n-2,mandatory\n2,mandatory\n4,mandatory\n3,optional\n")
            good = b"source_id,offset\nA,-4\nA,-2.00\nB,2\nB,4\n"
            sha = lambda x: sha256(x).hexdigest()
            base = [sys.executable, str(CLI), "--references", str(refs), "--references-sha256", sha(refs.read_bytes()),
                    "--offset-low=-5", "--offset-high=5", "--max-invalid=1",
                    "--probe-grid", str(grid), "--probe-grid-sha256", sha(grid.read_bytes()),
                    "--probe-grid-max-distance=2", "--probe-grid-audit-reservations"]
            def run(raw, digest=None):
                groups.write_bytes(raw)
                return subprocess.run(base + ["--probe-source-groups", str(groups),
                                      "--probe-source-groups-sha256", digest or sha(raw)],
                                      text=True, capture_output=True, check=False)
            p = run(good)
            self.assertEqual(p.returncode, 0, p.stderr)
            out = json.loads(p.stdout)["probe_grid_plan"]
            self.assertEqual(out["single_loss_on_reserved_schedule"]["status"], "COVERED_AFTER_ANY_SINGLE_LOSS")
            self.assertEqual(out["single_source_loss_on_reserved_schedule"], {
                "status": "UNCOVERED_AFTER_SOURCE_LOSS", "source_groups_sha256": sha(good),
                "source_count": 2, "reserved_probe_count": 4, "worst_distance_exact": "6",
                "target_offset_witness_exact": "-4", "lost_source_witness_id": "A",
                "lost_offsets_exact": ["-4", "-2"], "nearest_surviving_probe_exact": "2",
            })
            p = run(good.replace(b"B,", b"A,"))
            self.assertEqual(p.returncode, 0, p.stderr)
            same = json.loads(p.stdout)["probe_grid_plan"]["single_source_loss_on_reserved_schedule"]
            self.assertEqual((same["status"], same["lost_source_witness_id"], same["worst_distance_exact"]),
                             ("NO_SURVIVING_PROBE", "A", None))
            self.assertEqual(run(good, "f"*64).returncode, 2)
            self.assertEqual(run(good.replace(b"B,4\n", b"")).returncode, 2)
            self.assertEqual(run(good + b"C,-2\n").returncode, 2)
            self.assertEqual(run(good + b"C,3\n").returncode, 2)
            self.assertEqual(subprocess.run(base + ["--probe-source-groups", str(groups)],
                                           capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
