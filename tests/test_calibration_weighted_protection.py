"""Exact separately enumerated outage/protection checks."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from random import Random
import unittest

from tools.audit_calibration_weighted_protection import audit


def score(rows, probes, radius, protection, failure):
    a = ("critical_offset,priority_weight\n" + "".join(f"{x},{w}\n" for x, w in rows)).encode()
    b = ("probe_offset,source_id\n" + "".join(f"{x},{s}\n" for x, s in probes)).encode()
    return audit(a, sha256(a).hexdigest(), b, sha256(b).hexdigest(), str(radius),
                 protection, failure)


class WeightedProtectionTest(unittest.TestCase):
    def test_priorities_break_count_tie(self):
        r = score([(0, 1), (1, 10), (8, 100)], [(0, "A"), (1, "Z")], 0, 1, 1)
        self.assertEqual(r["nominal_gap_weight"], 100)
        self.assertEqual(r["nominal_covered_weight"], 11)
        self.assertEqual(r["protected_sources_witness"], ["Z"])
        self.assertEqual(r["worst_case_lost_sources_witness"], ["A"])
        self.assertEqual(r["optimal_worst_case_retained_weight"], 10)
        self.assertEqual(r["guaranteed_weight_gain_over_no_protection"], 9)
        self.assertEqual(r["worst_case_newly_lost_offsets"],
                         [{"offset_exact": "0", "priority_weight": 1}])

    def test_zero_budgets_and_closed_boundary(self):
        r = score([(0, 5), (1, 20)], [(0, "S")], 1, 2, 0)
        self.assertEqual(r["nominal_gap_weight"], 0)
        self.assertEqual(r["optimal_worst_case_retained_weight"], 25)
        self.assertEqual(r["protected_sources_witness"], [])
        self.assertEqual(r["worst_case_lost_sources_witness"], [])

    def test_strict_pins_and_weight_schema(self):
        a = b"critical_offset,priority_weight\n0,3\n"
        b = b"probe_offset,source_id\n0,a\n"
        ah, bh = sha256(a).hexdigest(), sha256(b).hexdigest()
        for wrong in (b"critical_offset,priority_weight\n0,9\n", b"bad"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit(wrong, ah, b, bh, "0", 1, 1)
        for value in ("0", "-1", "1.0", "1e2", "1000000000"):
            with self.assertRaisesRegex(ValueError, "priority"):
                score([(0, value)], [(0, "A")], 0, 1, 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            score([(0, 1), ("0.0", 3)], [(0, "A")], 0, 1, 1)

    def test_independent_small_rosters(self):
        rng = Random(2026120321)
        for _ in range(850):
            n = rng.randint(1, 6)
            sources = tuple("ABCDEF"[:n])
            probes = [(t, s) for s in sources
                      for t in rng.sample(range(-4, 5), rng.randint(1, 3))]
            rows = [(t, rng.randint(1, 20)) for t in rng.sample(range(-6, 7), rng.randint(1, 8))]
            radius, B, K = rng.randint(0, 2), rng.randrange(n + 1), rng.randrange(n + 1)
            opts = []
            for i in range(B + 1):
                for immune in combinations(sources, i):
                    remaining = [s for s in sources if s not in immune]
                    worlds = []
                    for j in range(min(K, len(remaining)) + 1):
                        for out in combinations(remaining, j):
                            retained = sum(w for t, w in rows if any(
                                abs(t - p) <= radius and s not in out for p, s in probes))
                            worlds.append((retained, j, out))
                    value, _, witness = min(worlds)
                    opts.append((-value, i, immune, witness))
            value, _, immune, witness = min(opts)
            r = score(rows, probes, radius, B, K)
            self.assertEqual(r["optimal_worst_case_retained_weight"], -value)
            self.assertEqual(tuple(r["protected_sources_witness"]), immune)
            self.assertEqual(tuple(r["worst_case_lost_sources_witness"]), witness)
            self.assertEqual(r["unprotected_worst_case_retained_weight"], -opts[0][0])
            gap = sum(w for t, w in rows if not any(abs(t-p) <= radius for p, _ in probes))
            self.assertEqual(r["nominal_gap_weight"], gap)
            self.assertEqual(r["worst_case_newly_lost_offsets"], [
                {"offset_exact": str(Fraction(t)), "priority_weight": w}
                for t, w in sorted(rows)
                if any(abs(t-p) <= radius for p, _ in probes)
                and not any(abs(t-p) <= radius and s not in witness for p, s in probes)
            ])
