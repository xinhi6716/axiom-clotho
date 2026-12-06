import json
from itertools import combinations_with_replacement, product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_retention_three_visit_support as support


PATTERNS = tuple(product((0, 1), repeat=3))
PAIRS = ((0, 1), (0, 2), (1, 2))


def payload(n=4, marginals=(2, 2, 2), pairs=(1, 1, 1)):
    return {
        "cohort_id": "synthetic",
        "same_complete_cohort": True,
        "visits": ["initial", "middle", "late"],
        "enrolled": n,
        "marginal_success": list(marginals),
        "pair_success_01_02_12": list(pairs),
    }


def observations(roster):
    return (
        tuple(sum(row[i] for row in roster) for i in range(3)),
        tuple(sum(row[i] * row[j] for row in roster) for i, j in PAIRS),
    )


class ThreeVisitSupportTest(unittest.TestCase):
    def test_even_odd_parity_ambiguity(self):
        report = support.audit(payload())
        self.assertFalse(report["count_identified"])
        self.assertEqual(report["triple_success_count"],
                         {"lower_inclusive": 0, "upper_inclusive": 1})
        self.assertEqual(report["endpoint_witnesses"]["lower"],
                         dict(zip((f"{i:03b}" for i in range(8)), (1, 0, 0, 1, 0, 1, 1, 0))))
        self.assertEqual(report["endpoint_witnesses"]["upper"],
                         dict(zip((f"{i:03b}" for i in range(8)), (0, 1, 1, 0, 1, 0, 0, 1))))

    def test_sharp_integer_support_against_small_rosters(self):
        for n in range(1, 5):
            possibilities = {}
            for roster in combinations_with_replacement(PATTERNS, n):
                possibilities.setdefault(observations(roster), set()).add(roster.count((1, 1, 1)))
            for candidate in product(range(n + 1), repeat=6):
                expected = possibilities.get((candidate[:3], candidate[3:]))
                data = payload(n, candidate[:3], candidate[3:])
                if expected is None:
                    with self.assertRaises(ValueError):
                        support.audit(data)
                    continue
                report = support.audit(data)
                interval = report["triple_success_count"]
                lo, hi = interval["lower_inclusive"], interval["upper_inclusive"]
                self.assertEqual(set(range(lo, hi + 1)), expected)
                self.assertEqual(report["count_identified"], len(expected) == 1)
                for which, t in (("lower", lo), ("upper", hi)):
                    witness = report["endpoint_witnesses"][which]
                    self.assertEqual(witness["111"], t)
                    self.assertTrue(all(k >= 0 for k in witness.values()))
                    roster = [tuple(map(int, key)) for key, count in witness.items()
                              for _ in range(count)]
                    self.assertEqual(len(roster), n)
                    self.assertEqual(observations(roster), (candidate[:3], candidate[3:]))

    def test_pairwise_feasible_but_jointly_impossible(self):
        with self.assertRaisesRegex(ValueError, "counts conflict"):
            support.audit(payload(2, (1, 1, 1), (0, 0, 0)))

    def test_invalid_types_and_cohort(self):
        for changes in (
            {"cohort_id": " "}, {"same_complete_cohort": 1},
            {"same_complete_cohort": False}, {"visits": ["a", "a", "c"]},
            {"visits": ["a", 2, "c"]}, {"enrolled": True},
            {"marginal_success": [True, 2, 2]},
            {"pair_success_01_02_12": [1, 1, 5]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                support.audit(dict(payload(), **changes))

    def test_large_integer_exactness(self):
        n = 2 ** 80 + 1
        report = support.audit(payload(n, (n, n, n), (n, n, n)))
        self.assertTrue(report["count_identified"])
        self.assertEqual(report["endpoint_witnesses"]["lower"]["111"], n)

    def test_cli_rejects_ambiguous_duplicate_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "counts.json")
            path.write_text(json.dumps(payload())[:-1] + ', "enrolled": 5}', encoding="utf-8")
            result = subprocess.run([sys.executable, support.__file__, str(path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("duplicate JSON field: enrolled", result.stderr)

    def test_cli_rejects_missing_cohort_declaration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "counts.json")
            command = [sys.executable, support.__file__, str(path)]
            data = payload()
            path.write_text(json.dumps(data), encoding="utf-8")
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout), support.audit(data))
            del data["same_complete_cohort"]
            path.write_text(json.dumps(data), encoding="utf-8")
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
            self.assertIn("same_complete_cohort", result.stderr)


if __name__ == "__main__":
    unittest.main()
