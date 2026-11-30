"""Pairwise budget comparisons must retain who changes preference."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from groupbench.budget_comparison import compare_saved_budgets, load_document
from test_budget_comparison import fixture


def cohort(rows):
    document = fixture()
    document["rows"] = []
    for unit, repeat, low, high in rows:
        for budget, gain in zip(document["budgets"], (low, high)):
            for method, value in zip(document["methods"], (10, 10 - gain)):
                document["rows"].append({
                    "unit_id": unit, "repeat_id": repeat, "budget": budget, "method": method,
                    "value": value, "status": "ok",
                    "metric_definition": document["metadata"]["metric_definition"],
                    "value_unit": document["metadata"]["value_unit"],
                })
    return document


class SavedBudgetPreferenceTransitions(unittest.TestCase):
    def test_identical_marginals_can_hide_complete_reversal_via_cli(self):
        stationary = cohort([("A", "r", 1, 1), ("B", "r", -1, -1)])
        reversing = cohort([("A", "r", 1, -1), ("B", "r", -1, 1)])
        src = Path(__file__).resolve().parents[1] / "src"

        def invoke(document):
            result = subprocess.run(
                [sys.executable, "-S", "-m", "mlworkflow", "tabular", "compare-budgets", "--stdin"],
                input=json.dumps(document), text=True, capture_output=True, check=True, timeout=12,
                env=dict(os.environ, PYTHONPATH=str(src), PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(result.stderr, "")
            return json.loads(result.stdout)

        first, second = map(invoke, (stationary, reversing))
        self.assertEqual(first["by_budget"], second["by_budget"])
        self.assertEqual(first["mean_selector_by_budget_interaction"],
                         second["mean_selector_by_budget_interaction"])
        stable, reversed_ = (report["outcome_transitions"]["unit_counts"] for report in (first, second))
        self.assertEqual((stable["win"]["win"], stable["harm"]["harm"]), (1, 1))
        self.assertEqual((reversed_["win"]["harm"], reversed_["harm"]["win"]), (1, 1))

    def test_exhaustive_exact_sign_oracle_keeps_unit_and_repeat_denominators_separate(self):
        outcomes = ("harm", "tie", "win")
        for a, b, c, d in itertools.product((-1, 0, 1), repeat=4):
            # Unit A contains two equally weighted repeats, B one.
            row_gains = [(a, b), (c, d), (1, -1)]
            unit_gains = [(a + c, b + d), (1, -1)]
            doc = cohort([("A", "0", a, b), ("A", "1", c, d), ("B", "0", 1, -1)])
            for direction in ("minimize", "maximize"):
                doc["metadata"]["direction"] = direction
                sign = 1 if direction == "minimize" else -1
                for budget_order in range(2):
                    doc["budgets"] = ["small", "large"][::1 if not budget_order else -1]
                    report = compare_saved_budgets(doc)["outcome_transitions"]
                    self.assertEqual((report["low_budget"], report["high_budget"]), tuple(doc["budgets"]))
                    for name, expected_gains in (("repeat_counts", row_gains), ("unit_counts", unit_gains)):
                        expected = {key: dict.fromkeys(outcomes, 0) for key in outcomes}
                        for low, high in expected_gains:
                            if budget_order:
                                low, high = high, low
                            expected[outcomes[1 + ((low > 0) - (low < 0)) * sign]][
                                outcomes[1 + ((high > 0) - (high < 0)) * sign]] += 1
                        self.assertEqual(report[name], expected)

    def test_decimal_tiny_gain_can_be_smaller_than_output_resolution_on_original_value(self):
        doc = cohort([("A", "r", 0, 0)])
        doc["rows"][1]["value"] = "SMALL"
        doc["rows"][3]["value"] = "LARGE"
        raw = json.dumps(doc).replace('"SMALL"', '9.99999999999999999999999999').replace(
            '"LARGE"', '10.00000000000000000000000001')
        report = compare_saved_budgets(load_document(raw))
        self.assertEqual(report["units"][0]["method_means"]["small"], {"baseline": 10, "selector": 10})
        self.assertEqual(report["units"][0]["method_means"]["large"], {"baseline": 10, "selector": 10})
        for name in ("repeat_counts", "unit_counts"):
            self.assertEqual(report["outcome_transitions"][name]["win"]["harm"], 1)
