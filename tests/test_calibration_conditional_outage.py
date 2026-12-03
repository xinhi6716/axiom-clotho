import itertools
import random
import unittest
from hashlib import sha256

from tools.audit_calibration_conditional_outage import audit


def fixture(points, probe_rows):
    critical = ("critical_offset\n" + "".join(f"{x}\n" for x in points)).encode()
    probes = ("probe_offset,source_id\n" +
              "".join(f"{x},{s}\n" for x, s in probe_rows)).encode()
    return critical, sha256(critical).hexdigest(), probes, sha256(probes).hexdigest()


class ConditionalOutageTest(unittest.TestCase):
    def test_distinguishes_already_lost_tied_residual_and_known_retained(self):
        data = fixture(range(6), [(0, "A"), (1, "A"), (1, "B"), (2, "C"), (3, "D"),
                                   (4, "B"), (4, "C")])
        result = audit(*data, "0", 1, ["A"], ["D"])
        self.assertEqual(result["nominal_gap_offsets_exact"], ["5"])
        self.assertEqual(result["already_lost_offsets_exact"], ["0"])
        self.assertEqual(result["known_retained_offsets_exact"], ["3"])
        self.assertEqual(result["admissible_additional_outage_count"], 3)
        self.assertEqual(result["maximum_additional_lost_count"], 1)
        self.assertEqual(result["worst_outage_count"], 2)
        self.assertEqual(result["worst_additional_failed_sources_witness"], ("B",))
        self.assertEqual(result["worst_additional_lost_offsets_witness_exact"], ["1"])
        self.assertEqual(result["residual_offset_worst_outage_incidence"], [
            {"offset_exact": str(x), "worst_outages_losing_offset": n}
            for x, n in [(1, 1), (2, 1), (4, 0)]
        ])

    def test_up_to_budget_counts_smaller_ties(self):
        result = audit(*fixture([0], [(1, "B"), (2, "A")]), "0", 12)
        self.assertEqual(result["worst_outage_count"], 4)
        self.assertEqual(result["worst_additional_failed_sources_witness"], ())
        self.assertEqual(result["nominal_gap_offsets_exact"], ["0"])

    def test_exact_boundary_and_numeric_duplicate(self):
        result = audit(*fixture([".3"], [(".1", "A")]), ".2", 0)
        self.assertEqual(result["nominal_gap_offsets_exact"], [])
        with self.assertRaisesRegex(ValueError, "duplicate numeric critical"):
            audit(*fixture([".1", "0.10"], [(0, "A")]), "0", 0)

    def test_pins_and_invalid_statuses(self):
        raw, pin, probes, probe_pin = fixture([0], [(0, "A")])
        with self.assertRaisesRegex(ValueError, "pinned"):
            audit(raw + b"\n", pin, probes, probe_pin, "0", 0)
        for failed, retained in [(["Z"], []), (["A", "A"], []), (["A"], ["A"]), ("A", [])]:
            with self.assertRaises(ValueError):
                audit(raw, pin, probes, probe_pin, "0", 0, failed, retained)
        for invalid in [-1, 13, True, 1.0]:
            with self.assertRaises(ValueError):
                audit(raw, pin, probes, probe_pin, "0", invalid)

    def test_seeded_set_enumeration_oracle(self):
        rng = random.Random(22971)
        pts = list(range(7))
        for _ in range(850):
            all_sources = list("ABCDEF")[:rng.randint(1, 6)]
            probes = set((rng.randrange(8), s) for s in all_sources)
            probes |= {(rng.randrange(8), rng.choice(all_sources)) for _ in range(20)}
            radius, budget = rng.randrange(3), rng.randrange(8)
            fixed = {s: rng.randrange(3) for s in all_sources}
            failed = {s for s, v in fixed.items() if v == 1}
            retained = {s for s, v in fixed.items() if v == 2}
            avail = sorted(set(all_sources) - failed - retained)
            cover = {p: {s for x, s in probes if abs(x - p) <= radius} for p in pts}
            residual = {p: ss for p, ss in cover.items() if ss - failed and not ss & retained}
            outcomes = []
            for k in range(min(budget, len(avail)) + 1):
                for additional in itertools.combinations(avail, k):
                    outcomes.append((additional, {p for p, ss in residual.items() if
                                                  ss <= failed.union(additional)}))
            optimum = max(len(loss) for _, loss in outcomes)
            worst = [(a, loss) for a, loss in outcomes if len(loss) == optimum]
            report = audit(*fixture(pts, sorted(probes)), str(radius), budget,
                           sorted(failed), sorted(retained))
            self.assertEqual(report["admissible_additional_outage_count"], len(outcomes))
            self.assertEqual(report["maximum_additional_lost_count"], optimum)
            self.assertEqual(report["worst_outage_count"], len(worst))
            self.assertEqual(report["worst_additional_failed_sources_witness"], worst[0][0])
            self.assertEqual(report["worst_additional_lost_offsets_witness_exact"],
                             [str(p) for p in sorted(worst[0][1])])
            self.assertEqual(report["residual_offset_worst_outage_incidence"], [
                {"offset_exact": str(p),
                 "worst_outages_losing_offset": sum(p in loss for _, loss in worst)}
                for p in residual
            ])


if __name__ == "__main__":
    unittest.main()
