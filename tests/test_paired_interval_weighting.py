"""Weight sensitivity checks on the real paired interval score entry point."""
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench.interval_evaluation import compare_saved_interval_scores


def paired(sizes, differences, *, width=8, miss=False):
    rows = []
    for group, size in enumerate(sizes):
        for i in range(size):
            rows.append({"row_id": f"{group}/{i}", "group": str(group), "status": "ok",
                         "observed": 0, "lower": 0, "upper": width})
    a = {"schema_version": 1, "alpha": 0.5, "rows": rows,
         "expected_row_ids": [row["row_id"] for row in rows],
         "metadata": {"target_definition": "test y", "value_unit": "unit",
                      "group_definition": "fixed strata", "cohort_definition": "frozen rows"}}
    b = deepcopy(a)
    for row in b["rows"]:
        diff = differences[int(row["group"])]
        if miss:
            row["lower"] = row["upper"] = abs(diff)
        else:
            row["upper"] += diff
    return a, b


def score(row):
    y, lo, hi = (row[k] for k in ("observed", "lower", "upper"))
    return hi - lo + 4 * max(lo - y, y - hi, 0)


def preference(margin):
    return "b" if margin < 0 else "a" if margin > 0 else "tie"


def reported_preference(audit, weight):
    if audit["tie_weights"] == "all":
        return "tie"
    if audit["tie_weights"] == "none":
        return audit["row_weighted_preference"]
    root = Fraction(audit["unique_tie_equal_group_weight_exact"])
    if weight == root:
        return "tie"
    return audit["row_weighted_preference"] if weight < root else audit["equal_group_preference"]


class PairedIntervalWeightsTests(unittest.TestCase):
    def test_cli_reports_strict_ranking_flip_and_exact_break_even(self):
        a, b = paired((1, 3), (4, -2), width=2**60)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.json").write_text(json.dumps(a))
            (root / "b.json").write_text(json.dumps(b))
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
                       PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
            output = subprocess.run(
                [sys.executable, "-m", "mlworkflow", "tabular", "compare-intervals", "a.json", "b.json"],
                cwd=root, env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual((output.returncode, output.stderr), (0, ""))
        report = json.loads(output.stdout)
        self.assertEqual(report["row_weighted"]["a"]["interval_score_approx"],
                         report["row_weighted"]["b"]["interval_score_approx"])
        self.assertEqual(report["row_weighted"]["b_minus_a"]["interval_score_exact"], "-1/2")
        self.assertEqual(report["equal_group"]["b_minus_a"]["interval_score_exact"], "1")
        audit = report["interval_score_weight_sensitivity"]
        self.assertEqual(audit["row_weighted_preference"], "b")
        self.assertEqual(audit["equal_group_preference"], "a")
        self.assertEqual(audit["tie_weights"], "unique")
        self.assertEqual(audit["unique_tie_equal_group_weight_exact"], "1/3")

    def test_exhaustive_rational_row_mixture_oracle(self):
        cases = ((sizes, differences) for sizes in product(range(1, 4), repeat=2)
                 for differences in product(range(-2, 3), repeat=2))
        for sizes, differences in cases:
            a, b = paired(sizes, differences)
            audit = compare_saved_interval_scores(a, b)["interval_score_weight_sensitivity"]
            # Independent oracle evaluates each frozen row's direct mixture weight.
            weights = {Fraction(i, 23) for i in range(24)}
            root = audit["unique_tie_equal_group_weight_exact"]
            if root is not None:
                exact_root = Fraction(root)
                self.assertTrue(0 <= exact_root <= 1)
                weights.add(exact_root)
                if exact_root > 0:
                    weights.add(exact_root / 2)
                if exact_root < 1:
                    weights.add((1 + exact_root) / 2)

            for w in weights:
                margin = sum((score(v) - score(u)) *
                             ((1 - w) / sum(sizes) + w / (2 * sizes[int(u["group"])]))
                             for u, v in zip(a["rows"], b["rows"]))
                self.assertEqual(reported_preference(audit, w), preference(margin),
                                 (sizes, differences, w))
            if root is not None:
                w = Fraction(root)
                self.assertEqual(sum((score(v) - score(u)) *
                                     ((1 - w) / sum(sizes) + w / (2 * sizes[int(u["group"])]))
                                     for u, v in zip(a["rows"], b["rows"])), 0)

    def test_endpoint_tie_all_ties_and_miss_penalty(self):
        for diff, unique in (((1, -1), "1"), ((2, -1), "0"), ((0, 0), None)):
            a, b = paired((1, 2), diff)
            audit = compare_saved_interval_scores(a, b)["interval_score_weight_sensitivity"]
            self.assertEqual(audit["tie_weights"], "all" if unique is None else "unique")
            self.assertEqual(audit["unique_tie_equal_group_weight_exact"], unique)
        a, b = paired((1, 3), (4, -1), width=8, miss=True)
        # B's interval width is always zero, but the miss penalty yields
        # row-weighted -1 and group-balanced +2, reversing the conclusion.
        audit = compare_saved_interval_scores(a, b)["interval_score_weight_sensitivity"]
        self.assertEqual(audit["unique_tie_equal_group_weight_exact"], "1/3")
        self.assertEqual((audit["row_weighted_preference"], audit["equal_group_preference"]),
                         ("b", "a"))
