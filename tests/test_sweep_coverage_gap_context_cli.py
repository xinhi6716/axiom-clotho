import hashlib
from itertools import chain, combinations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"
PLAN = "sub_sweep_id,expected_points,termination\n"
SAMPLES = "sub_sweep_id,ordinal,current_status,current_A\n"


class OrdinalGapContextTests(unittest.TestCase):
    def run_cli(self, plan, samples, *args):
        with tempfile.TemporaryDirectory() as folder:
            p, s = Path(folder) / "plan.csv", Path(folder) / "samples.csv"
            p.write_bytes((PLAN + plan).encode())
            s.write_bytes((SAMPLES + samples).encode())
            return subprocess.run([
                sys.executable, str(TOOL), str(p), str(s),
                "--plan-sha256", hashlib.sha256(p.read_bytes()).hexdigest(),
                "--samples-sha256", hashlib.sha256(s.read_bytes()).hexdigest(), *args,
            ], capture_output=True, text=True, timeout=10)

    def test_exhaustive_subsets_against_ordinal_oracle(self):
        keys = {}
        plan, samples = [], []
        for n in range(1, 8):
            for ordinals in chain.from_iterable(combinations(range(1, n + 1), k)
                                               for k in range(n + 1)):
                key = f"s{len(keys)}"
                keys[key] = (n, ordinals)
                plan.append(f"{key},{n},completed\n")
                # Demonstrate that row presence alone, even without current, locates gaps.
                samples.extend(f"{key},{i},missing,\n" for i in ordinals)
        unchecked = self.run_cli("".join(plan), "".join(samples), "--sequential-plan-order")
        checked = self.run_cli("".join(plan), "".join(samples), "--sequential-plan-order",
                               "--ordinal-gap-context")
        self.assertEqual((unchecked.returncode, checked.returncode), (0, 0), checked.stderr)
        baseline, report = json.loads(unchecked.stdout), json.loads(checked.stdout)

        def expanded(ranges):
            return set(chain.from_iterable(range(lo, hi + 1) for lo, hi in ranges))

        for row in report["sub_sweeps"]:
            n, present = keys[row["sub_sweep_id"]]
            absent = set(range(1, n + 1)) - set(present)
            ctx = row.pop("ordinal_gap_context")
            first, last = next(iter(present), None), next(iter(reversed(present)), None)
            self.assertEqual(ctx["first_present_ordinal"], first)
            self.assertEqual(ctx["last_present_ordinal"], last)

            def points(field):
                return expanded([ctx[field]]) if ctx[field] is not None else set()

            self.assertEqual(points("absent_with_no_present_rows"), absent if not present else set())
            self.assertEqual(points("absent_before_first_present"),
                             {i for i in absent if present and i < first})
            self.assertEqual(points("absent_after_last_present"),
                             {i for i in absent if present and i > last})
            self.assertEqual(expanded(ctx["absent_between_present_ranges"]),
                             {i for i in absent if present and first < i < last})
        self.assertEqual(report, baseline)

    def test_large_gaps_and_completeness_exit_unchanged(self):
        result = self.run_cli(
            "x,999999999,truncated\ny,1,completed\n",
            "x,2,invalid,-1\nx,999999998,unknown,\n",
            "--ordinal-gap-context", "--require-complete",
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        x, y = (row["ordinal_gap_context"] for row in json.loads(result.stdout)["sub_sweeps"])
        self.assertEqual(x, {
            "first_present_ordinal": 2,
            "last_present_ordinal": 999999998,
            "absent_before_first_present": [1, 1],
            "absent_between_present_ranges": [[3, 999999997]],
            "absent_after_last_present": [999999999, 999999999],
            "absent_with_no_present_rows": None,
        })
        self.assertEqual(y["absent_with_no_present_rows"], [1, 1])
