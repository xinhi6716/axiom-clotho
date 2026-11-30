"""Small independent oracles for scoped, order-free donor assignment."""

from copy import deepcopy
from itertools import permutations, product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from groupbench.projected_occurrence_capacity import audit_projected_occurrence_capacity


ROOT = Path(__file__).resolve().parents[1]


def manifest(source, derived):
    return {
        "schema_version": 1,
        "source_columns": [["integer", "tick"], ["text", "dimensionless"], ["decimal", "mA"]],
        "derived_columns": [["decimal", "mA"], ["integer", "tick"]],
        "source_indices_for_derived": [2, 0],
        "source_rows": source,
        "derived_rows": derived,
    }


class ProjectedOccurrenceCapacityTests(unittest.TestCase):
    def test_projection_ignores_row_and_column_order_but_restricts_scope(self):
        source = [["cell-A", [0, "ab", "5.000"]], ["cell-A", [0, "bc", "0.5e1"]],
                  ["cell-B", [0, "cd", "2"]], ["cell-A", [0, "de", "2.0"]]]
        derived = [["cell-A", ["2e0", 0]], ["cell-A", ["+5", 0]]]
        for source_order, derived_order in ((source, derived), (source[::-1], derived[::-1])):
            result = audit_projected_occurrence_capacity(manifest(source_order, derived_order))
            self.assertEqual(result["source_occurrences"], 4)
            self.assertEqual(result["maximum_matchable_derived_occurrences"], 2)
            self.assertEqual(result["complete_assignment_status"], "ambiguous")
        # Two matching value rows exist, but not in the same declared scope.
        repeated = [["cell-A", ["2.0", 0]]] * 2
        result = audit_projected_occurrence_capacity(manifest(source, repeated))
        self.assertEqual(result["maximum_matchable_derived_occurrences"], 1)
        self.assertEqual(result["unmatchable_derived_occurrences"], 1)
        self.assertEqual(result["complete_assignment_status"], "impossible")
        self.assertEqual(audit_projected_occurrence_capacity(
            manifest(source, [derived[0]]))["complete_assignment_status"], "unique")

    def test_decimal_match_does_not_round_through_float(self):
        source = [["cell", [0, "v", "1.00000000000000000001"]],
                  ["cell", [0, "v", "-0.0000000"]]]
        derived = [["cell", ["1.00000000000000000002", 0]], ["cell", ["0", 0]]]
        self.assertEqual(audit_projected_occurrence_capacity(
            manifest(source, derived))["maximum_matchable_derived_occurrences"], 1)

    def test_all_short_ordered_rosters_against_labeled_permutation_oracle(self):
        rosters = [s for length in range(6) for s in product((0, 1), repeat=length)]
        for source in rosters:
            native = [["scope", [key, f"native-{i}", str(key + 1)]] for i, key in enumerate(source)]
            for derived in rosters:
                observed = [["scope", [str(key + 1), key]] for key in derived]
                expected_complete = 0
                for donors in permutations(range(len(source)), len(derived)):
                    if all(source[donor] == key for donor, key in zip(donors, derived)):
                        expected_complete += 1
                        if expected_complete >= 2:
                            break
                # Maximum support independent of the production counter:
                # recursively spend a donor or skip a derived occurrence.
                def max_support(i, available):
                    if i == len(derived):
                        return 0
                    return max([max_support(i + 1, available)] + [
                        1 + max_support(i + 1, available[:j] + available[j+1:])
                        for j, donor in enumerate(available) if source[donor] == derived[i]
                    ])
                got = audit_projected_occurrence_capacity(manifest(native, observed))
                self.assertEqual(got["complete_assignments_capped_at_two"], expected_complete)
                self.assertEqual(got["maximum_matchable_derived_occurrences"],
                                 max_support(0, tuple(range(len(source)))))

    def test_invalid_type_unit_scope_and_projection_are_rejected(self):
        original = manifest([["cell", [0, "text", "1"]]], [["cell", ["1", 0]]])
        cases = (
            ("schema_version", True),
            ("source_indices_for_derived", [True, 0]),
            ("source_indices_for_derived", [2, 2]),
            ("source_indices_for_derived", [-1, 0]),
            ("source_indices_for_derived", [0, 2]),
            ("derived_columns", [["decimal", "A"], ["integer", "tick"]]),
            ("derived_columns", [["integer", "mA"], ["integer", "tick"]]),
            ("source_rows", [["Unknown", [0, "text", "1"]]]),
            ("source_rows", [["cell", [0, "text", "Infinity"]]]),
            ("source_rows", [["cell", [0, "text", "6e99999"]]]),
            ("source_rows", [["cell", [0, ["hidden"], "1"]]]),
            ("source_rows", [["cell", [0, "text"]]]),
            ("source_rows", [["cell\ud800", [0, "text", "1"]]]),
            ("derived_rows", [["cell", [1, 0]]]),
            ("derived_rows", [["cell", ["1", False]]]),
            ("derived_rows", [["cell", ["1", 2**63]]]),
        )
        for field, bad in cases:
            doc = deepcopy(original)
            doc[field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                audit_projected_occurrence_capacity(doc)

    def test_large_class_stays_bounded_and_has_no_factorial_output(self):
        n = 20_000
        doc = manifest([["scope", [8, "discarded", "1"]]] * n,
                       [["scope", ["1", 8]]] * n)
        report = audit_projected_occurrence_capacity(doc)
        self.assertEqual(report["maximum_matchable_derived_occurrences"], n)
        self.assertEqual(report["complete_assignments_capped_at_two"], 2)
        doc["source_rows"].append(doc["source_rows"][0])
        with self.assertRaises(ValueError):
            audit_projected_occurrence_capacity(doc)

    def test_public_module_cli_has_aggregate_output_and_quiet_errors(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "protected-path.json"
            cmd = [sys.executable, "-m", "groupbench.projected_occurrence_capacity", str(path)]
            valid = manifest([["private-scope", [9, "private-value", "1"]]],
                             [["private-scope", ["1", 9]]])
            path.write_text(json.dumps(valid), encoding="utf-8")
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout), audit_projected_occurrence_capacity(valid))
            self.assertNotIn("private", run.stdout)
            path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(run.stdout, "")
            self.assertNotIn(str(path), run.stderr)
