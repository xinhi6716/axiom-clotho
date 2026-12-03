from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

from test_audit_joint_response_rank import receipt
from tools.audit_response_rank_feature_budget import audit, max_consensus


def oracle(rows):
    # A line meets a box exactly when its signed linear form spans zero.
    # Check corner-ratio cells, not the implementation's interval intersections.
    corners = [list(product(x, y)) for x, y in rows]
    cuts = sorted({F(0)} | {y / x for row in corners for x, y in row if x})
    ks = cuts + [cuts[0] - 1, cuts[-1] + 1]
    ks += [(a + b) / 2 for a, b in zip(cuts, cuts[1:])]
    finite = [sum(min(vals := [y - k * x for x, y in row]) <= 0 <= max(vals)
                  for row in corners) for k in ks]
    vertical = sum(x[0] <= 0 <= x[1] for x, _ in rows)
    return max(*finite, vertical)


def run(rows, k):
    return audit(dict(receipt(rows), feature_drop_budget=k))


class FeatureBudgetTests(unittest.TestCase):
    def test_distinct_offline_row_requires_one_drop(self):
        rows = [((1, 1), (2, 2)), ((2, 2), (4, 4)), ((1, 1), (3, 3))]
        a, b = run(rows, 0), run(rows, 1)
        self.assertEqual(a["minimum_feature_drops"], 1)
        self.assertEqual(a["decision"], "EXCLUDED_RANK_AT_MOST_ONE_UNDER_FEATURE_BUDGET")
        self.assertEqual(b["decision"], "RANK_AT_MOST_ONE_COMPATIBLE_UNDER_FEATURE_BUDGET")
        self.assertEqual(b["witness"]["omitted_feature_ids"], ["response_2"])
        self.assertEqual(b["witness"], a["witness"])

    def test_closed_endpoint_shared_by_two_intervals(self):
        rows = [((1, 1), (1, 2)), ((1, 1), (2, 3)), ((1, 1), (4, 5))]
        report = run(rows, 1)
        self.assertEqual(report["minimum_feature_drops"], 1)
        self.assertEqual(report["witness"]["slope"], "2")

    def test_vertical_strictly_outperforms_every_finite_slope(self):
        rows = [((0, 0), (2, 3)), ((0, 0), (-3, -2)), ((1, 1), (0, 1))]
        report = run(rows, 1)
        self.assertEqual(report["witness"]["kind"], "vertical")
        self.assertEqual(report["witness"]["omitted_feature_ids"], ["response_2"])

    def test_all_zero_compatible_and_budget_cannot_be_boolean(self):
        rows = [((-1, 1), (0, 1))] * 3
        self.assertEqual(run(rows, 0)["witness"]["kind"], "zero_matrix")
        for k in (True, 2, -1, "0"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                run(rows, k)

    def test_inconsistent_step_bound_is_not_a_free_drop(self):
        raw = dict(receipt([((1, 1), (0, 0))] * 3), feature_drop_budget=1)
        features = dict(raw["axes"][0][0]["features"])
        features["response_0"] = dict(features["response_0"], plus="4", minus="-4")
        raw["axes"][0].append(dict(h="2", features=features))
        report = audit(raw)
        self.assertEqual(report["decision"], "HOLD_INCONSISTENT_ENTRY_BOUNDS")
        self.assertIsNone(report["minimum_feature_drops"])
        self.assertIsNone(report["witness"])

    def test_seeded_exact_oracle_and_witness(self):
        rng = random.Random(20819)
        for _ in range(800):
            rows = [tuple(tuple(sorted(F(rng.randint(-7, 7), rng.randint(1, 4))
                                        for _ in range(2))) for _ in range(2))
                    for _ in range(rng.randint(3, 16))]
            retained, (_, _, points) = max_consensus(rows)
            self.assertEqual(len(retained), oracle(rows))
            for i, (x, y) in zip(retained, points):
                (a, b), (c, d) = rows[i]
                self.assertTrue(a <= x <= b and c <= y <= d)
            self.assertTrue(all(x*v == y*u for (x, y), (u, v) in combinations(points, 2)))

    def test_cli_success_and_duplicate_field(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_response_rank_feature_budget.py"
        raw = dict(receipt([((1, 1), (0, 0))] * 3), feature_drop_budget=0)
        out = subprocess.run([sys.executable, str(script)], input=json.dumps(raw),
                             capture_output=True, text=True, check=False)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout)["minimum_feature_drops"], 0)
        out = subprocess.run([sys.executable, str(script)],
                             input='{"feature_drop_budget":0,"feature_drop_budget":1}',
                             capture_output=True, text=True, check=False)
        self.assertEqual(out.returncode, 2)
        self.assertFalse(out.stdout)


if __name__ == "__main__":
    unittest.main()
