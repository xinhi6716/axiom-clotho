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


def bounded_payload(n, marginals, adjacent, bounds):
    data = payload(n, marginals)
    del data["pair_success_01_02_12"]
    data["pair_success_01_12"] = list(adjacent)
    data["pair_success_02_interval"] = {
        "cohort_id": data["cohort_id"],
        "visits": [data["visits"][0], data["visits"][2]],
        "same_complete_cohort": True,
        "lower_inclusive": bounds[0],
        "upper_inclusive": bounds[1],
    }
    return data


PAIR_BOUNDS_KEY = "pair_success_01_02_12_intervals"


def all_bounded_payload(n, marginals, bounds):
    data = payload(n, marginals)
    del data["pair_success_01_02_12"]
    data[PAIR_BOUNDS_KEY] = [
        {"cohort_id": data["cohort_id"], "same_complete_cohort": True,
         "visits": [data["visits"][i], data["visits"][j]],
         "lower_inclusive": limit[0], "upper_inclusive": limit[1]}
        for (i, j), limit in zip(PAIRS, bounds)
    ]
    return data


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

    def test_bounded_ac_oracle_and_singleton_legacy_parity(self):
        checked = 0
        for n in range(1, 6):
            groups = {}
            for roster in combinations_with_replacement(PATTERNS, n):
                margins, (ab, ac, bc) = observations(roster)
                groups.setdefault((margins, ab, bc), set()).add((ac, roster.count((1, 1, 1))))
            for (margins, ab, bc), ac_t_pairs in groups.items():
                for p, q in combinations_with_replacement(range(n + 1), 2):
                    checked += 1
                    expected = {t for ac, t in ac_t_pairs if p <= ac <= q}
                    data = bounded_payload(n, margins, (ab, bc), (p, q))
                    if not expected:
                        with self.assertRaisesRegex(ValueError, "counts conflict"):
                            support.audit(data)
                        continue
                    result = support.audit(data)
                    lower, upper = min(expected), max(expected)
                    self.assertEqual(result["triple_success_count"],
                                     {"lower_inclusive": lower, "upper_inclusive": upper})
                    self.assertEqual(set(range(lower, upper + 1)), expected)
                    for side, t in (("lower", lower), ("upper", upper)):
                        witness = result["endpoint_witnesses"][side]
                        self.assertTrue(all(count >= 0 for count in witness.values()))
                        rows = [tuple(map(int, code)) for code, count in witness.items()
                                for _ in range(count)]
                        self.assertEqual(len(rows), n)
                        em, (eab, eac, ebc) = observations(rows)
                        self.assertEqual((em, eab, ebc, witness["111"]), (margins, ab, bc, t))
                        self.assertLessEqual(p, eac)
                        self.assertLessEqual(eac, q)
                    self.assertEqual(result.pop("pair_success_02_interval"),
                                     data["pair_success_02_interval"])
                    if p == q:
                        self.assertEqual(result, support.audit(payload(n, margins, (ab, p, bc))))
        self.assertEqual(checked, 16913)

    def test_ac_bounds_can_identify_interior_or_retain_both_parity_endpoints(self):
        ambiguous = bounded_payload(4, (3, 2, 3), (1, 1), (2, 3))
        self.assertEqual(support.audit(ambiguous)["triple_success_count"],
                         {"lower_inclusive": 0, "upper_inclusive": 1})
        clipped = bounded_payload(4, (3, 2, 3), (1, 1), (3, 4))
        self.assertEqual(support.audit(clipped)["triple_success_count"],
                         {"lower_inclusive": 1, "upper_inclusive": 1})
        interior = bounded_payload(3, (2, 1, 2), (1, 1), (0, 3))
        self.assertEqual(support.audit(interior)["triple_success_count"],
                         {"lower_inclusive": 1, "upper_inclusive": 1})

    def test_bounded_ac_rejects_wrong_scope_and_adjacent_counts(self):
        def make():
            return bounded_payload(4, (3, 2, 3), (1, 1), (2, 3))
        data = make()
        del data["pair_success_01_12"]
        with self.assertRaisesRegex(ValueError, "choose either"):
            support.audit(data)
        data = make()
        data["pair_success_01_02_12"] = [1, 2, 1]
        with self.assertRaisesRegex(ValueError, "choose either"):
            support.audit(data)
        for wrong in ({"cohort_id": "other"}, {"visits": ["late", "initial"]},
                      {"same_complete_cohort": 1}, {"upper_inclusive": True},
                      {"upper_inclusive": 1}, {"upper_inclusive": 5}):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "AC interval"):
                data = make()
                data["pair_success_02_interval"].update(wrong)
                support.audit(data)
        for adjacent in ((0, 1), (1, 0), (3, 1)):
            with self.assertRaisesRegex(ValueError, "incompatible adjacent"):
                support.audit(bounded_payload(4, (3, 2, 3), adjacent, (0, 4)))

    def test_all_bounded_pairs_match_exhaustive_atomic_roster_oracle(self):
        checked = 0
        for n in range(1, 4):
            groups = {}
            for roster in combinations_with_replacement(PATTERNS, n):
                margins, overlaps = observations(roster)
                groups.setdefault(margins, set()).add((overlaps, roster.count((1, 1, 1))))
            ranges = tuple(combinations_with_replacement(range(n + 1), 2))
            for margins in product(range(n + 1), repeat=3):
                options = groups.get(margins, ())
                for limits in product(ranges, repeat=3):
                    checked += 1
                    expected = {t for pair, t in options
                                if all(l <= c <= u for c, (l, u) in zip(pair, limits))}
                    data = all_bounded_payload(n, margins, limits)
                    if not expected:
                        with self.assertRaisesRegex(ValueError, "counts conflict"):
                            support.audit(data)
                        continue
                    report = support.audit(data)
                    lo = report["triple_success_count"]["lower_inclusive"]
                    hi = report["triple_success_count"]["upper_inclusive"]
                    self.assertEqual(set(range(lo, hi + 1)), expected)
                    self.assertEqual(report.pop(PAIR_BOUNDS_KEY), data[PAIR_BOUNDS_KEY])
                    for side, t in (("lower", lo), ("upper", hi)):
                        w = report["endpoint_witnesses"][side]
                        self.assertEqual(w["111"], t)
                        self.assertTrue(all(c >= 0 for c in w.values()))
                        roster = [tuple(map(int, code)) for code, count in w.items()
                                  for _ in range(count)]
                        self.assertEqual(len(roster), n)
                        rm, overlaps = observations(roster)
                        self.assertEqual(rm, margins)
                        self.assertTrue(all(l <= c <= u for c, (l, u) in zip(overlaps, limits)))
                    if all(l == u for l, u in limits):
                        self.assertEqual(report, support.audit(
                            payload(n, margins, tuple(l for l, _ in limits))))
        self.assertEqual(checked, 70048)

    def test_joint_intervals_tighten_even_for_arbitrarily_large_cohort(self):
        for k in (1, 2**100 + 1):
            n, margins = 5*k, (3*k,)*3
            pair = (2*k, 3*k)
            result = support.audit(all_bounded_payload(n, margins, (pair,)*3))
            self.assertEqual(result["triple_success_count"],
                             {"lower_inclusive": k, "upper_inclusive": 3*k})
            for i in range(3):
                limits = [(0, n)]*3
                limits[i] = pair
                single = support.audit(all_bounded_payload(n, margins, limits))
                self.assertEqual(single["triple_success_count"]["lower_inclusive"], 0)
        with self.assertRaisesRegex(ValueError, "counts conflict"):
            support.audit(all_bounded_payload(2, (1, 1, 1), ((0, 0),)*3))

    def test_all_pair_bounds_bind_each_label_scope_and_exclude_other_modes(self):
        def make():
            return all_bounded_payload(5, (3, 3, 3), ((2, 3),)*3)
        for wrong in ({"visits": ["late", "initial"]}, {"cohort_id": "elsewhere"},
                      {"same_complete_cohort": False}, {"lower_inclusive": True},
                      {"upper_inclusive": 1}, {"upper_inclusive": 6}):
            for i in range(3):
                data = make()
                data[PAIR_BOUNDS_KEY][i].update(wrong)
                with self.subTest(pair=i, wrong=wrong), self.assertRaisesRegex(ValueError, "pair"):
                    support.audit(data)
        for field, value in (("pair_success_01_02_12", [2, 2, 2]), ("pair_success_01_12", [2, 2])):
            with self.assertRaisesRegex(ValueError, "choose one"):
                support.audit(dict(make(), **{field: value}))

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
