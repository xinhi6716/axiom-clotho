from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from unittest import TestCase

from tools.audit_calibration_reference_support import audit, minimum_named_probe_source_restoration


class NamedProbeRestorationTests(TestCase):
    def test_exact_subset_against_independent_interval_samples(self):
        sites = tuple(map(F, [-2, -1, 0, 1, 2]))
        supports = [[(F(-2), F(2))], [(F(-2), F(-2)), (F(1), F(2))],
                    [(F(0), F(1, 3))]]
        for assignment, target, radius, failed in product(
                product("AB", repeat=len(sites)), supports, [F(0), F(2, 3), F(1)],
                (set(), {"A"}, {"B"}, {"A", "B"})):
            groups = dict(zip(sites, assignment))
            weights = {g: {"A": F(1, 3), "B": F(2, 3)}[g] for g in assignment}
            failed = failed & weights.keys()
            events = sorted({x for piece in target for x in piece}
                            | {x+d for x in sites for d in (-radius, radius)})
            samples = [x for x in events + [(a+b)/2 for a,b in zip(events,events[1:])]
                       if any(a <= x <= b for a,b in target)]
            feasible = []
            for n in range(len(failed)+1):
                for selected in combinations(sorted(failed), n):
                    if all(any(abs(x-p) <= radius for p,g in groups.items()
                               if g not in failed or g in selected) for x in samples):
                        feasible.append((sum(weights[g] for g in selected), selected))
            result = minimum_named_probe_source_restoration(target, groups, radius, failed, weights)
            if feasible:
                self.assertEqual(result, (*min(feasible), None))
            else:
                self.assertIsNone(result[0])
                self.assertTrue(any(a <= result[2] <= b for a,b in target))
                self.assertTrue(all(abs(result[2]-x) > radius for x in sites))

    def test_pin_and_cost_not_count(self):
        refs = b"reference,offset_lower,offset_upper\nR,0,2\n"
        grid = b"offset,reservation\n0,mandatory\n1,mandatory\n2,mandatory\n"
        groups = b"source_id,offset\nA,1\nB,0\nC,2\n"
        outage = b"source_id\nA\nB\nC\n"
        prices = b"source_id,restore_cost\nA,4\nB,1\nC,1\n"
        pin = lambda b: sha256(b).hexdigest()

        def run(costs=prices, digest=None, distance="1", lost=outage):
            return audit(refs, pin(refs), "0", "2", 0,
                         probe_grid_raw=grid, probe_grid_sha256=pin(grid),
                         probe_grid_max_distance=distance,
                         probe_source_groups_raw=groups, probe_source_groups_sha256=pin(groups),
                         probe_source_outage_raw=lost, probe_source_outage_sha256=pin(lost),
                         probe_source_restoration_costs_raw=costs,
                         probe_source_restoration_costs_sha256=digest or pin(costs)
                         )["probe_grid_plan"]["reserved_outage_restoration"]

        result = run()
        self.assertEqual(result["restored_source_ids"], ["B", "C"])
        self.assertEqual(result["minimum_restore_cost_exact"], "2")
        self.assertEqual(result["restoration_costs_sha256"], pin(prices))
        self.assertEqual(run(prices.replace(b"A,4", b"A,2"))["restored_source_ids"], ["A"])
        self.assertEqual(run(lost=b"source_id\n")["minimum_restore_cost_exact"], "0")
        imposs = run(distance="0.25")
        self.assertEqual(imposs["status"], "IMPOSSIBLE_NOMINAL_GAP")
        self.assertEqual(imposs["uncovered_even_with_all_sources_witness_exact"], "1/2")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            run(digest="0"*64)
        with self.assertRaisesRegex(ValueError, "restore_cost"):
            run(prices.replace(b"restore_cost", b"loss_cost"))
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            run(prices.replace(b"B,1", b"B,0"))
        with self.assertRaisesRegex(ValueError, "every mandatory source"):
            run(prices.replace(b"B,1\n", b""))

    def test_exact_search_is_bounded(self):
        roster = {F(i): str(i) for i in range(13)}
        with self.assertRaisesRegex(ValueError, "12 failed"):
            minimum_named_probe_source_restoration(
                [(F(0), F(12))], roster, F(1), set(roster.values()),
                {g:F(1) for g in roster.values()})
