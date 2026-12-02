import csv
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_sweep_coverage.py"


class AdjacentCoverageTest(unittest.TestCase):
    def replay(self, plans, samples, *opts, pinned=False):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.csv"
            sample = Path(tmp) / "samples.csv"
            for path, header, rows in (
                (plan, ["sub_sweep_id", "expected_points", "termination"], plans),
                (sample, ["sub_sweep_id", "ordinal", "current_status", "current_A"], samples),
            ):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(header)
                    writer.writerows(rows)
            if pinned:
                opts += ("--plan-sha256", hashlib.sha256(plan.read_bytes()).hexdigest(),
                         "--samples-sha256", hashlib.sha256(sample.read_bytes()).hexdigest())
            run = subprocess.run([sys.executable, str(TOOL), str(plan), str(sample), *opts],
                                 text=True, capture_output=True, timeout=8)
            self.assertEqual(run.stderr, "")
            return run.returncode, json.loads(run.stdout)

    def test_every_status_layout_against_direct_pair_oracle(self):
        plans, samples, expected = [], [], {}
        states = (None, "observed", "invalid", "missing", "unknown")
        for n in range(1, 5):
            for index, layout in enumerate(itertools.product(states, repeat=n)):
                sid = f"{n}_{index}"
                plans.append((sid, n, "completed"))
                for i, status in reversed(list(enumerate(layout, 1))):
                    if status is not None:
                        samples.append((sid, i, status, "0" if status != "missing" else ""))
                obs = [status == "observed" for status in layout]
                pair_sizes = [a + b for a, b in zip(obs, obs[1:])]
                expected[sid] = (n - 1, *[pair_sizes.count(k) for k in (2, 1, 0)], obs)
        code, output = self.replay(plans, samples, "--adjacent-current-coverage",
                                   "--require-complete", pinned=True)
        self.assertEqual(code, 1)
        self.assertIn("plan_sha256", output)
        self.assertIn("samples_sha256", output)
        for block in output["sub_sweeps"]:
            result = block["adjacent_current_coverage"]
            total, both, one, neither, obs = expected[block["sub_sweep_id"]]
            self.assertEqual([result[k] for k in (
                "planned_adjacent_pairs", "both_observed_pairs", "one_observed_pairs",
                "neither_observed_pairs")], [total, both, one, neither])
            reconstructed = [False] * len(obs)
            previous = -1
            for lo, hi in result["observed_current_runs"]:
                self.assertGreater(lo, previous + 1)
                reconstructed[lo - 1:hi] = [True] * (hi - lo + 1)
                previous = hi
            self.assertEqual(reconstructed, obs)
            self.assertEqual(block["eligible_for_complete_sweep_scoring"], all(obs))

    def test_huge_sparse_plan_does_not_expand_absent_pairs_and_default_unchanged(self):
        plans = [("large", 999999999, "truncated"), ("other", 1, "unknown")]
        samples = [("large", 1, "observed", "0"), ("large", 2, "observed", "1"),
                   ("large", 999999999, "observed", "-1"), ("other", 1, "observed", "1")]
        code, base = self.replay(plans, samples)
        self.assertEqual(code, 0)
        code, new = self.replay(plans, samples, "--sequential-plan-order",
                                "--adjacent-current-coverage", "--require-complete")
        self.assertEqual(code, 1)
        got = new["sub_sweeps"][0].pop("adjacent_current_coverage")
        self.assertEqual(got, {
            "planned_adjacent_pairs": 999999998,
            "both_observed_pairs": 1, "one_observed_pairs": 2,
            "neither_observed_pairs": 999999995,
            "observed_current_runs": [[1, 2], [999999999, 999999999]],
        })
        self.assertEqual(new["sub_sweeps"][1].pop("adjacent_current_coverage")
                         ["both_observed_pairs"], 0)
        self.assertEqual(base["sub_sweeps"], new["sub_sweeps"])
