from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from unittest import TestCase

from tools.audit_calibration_reference_support import (
    audit,
    minimum_probe_source_failure_cost,
)


class SourceCostTests(TestCase):
    def test_independent_enumeration_of_losses(self):
        sites = [F(-2), F(-1), F(0), F(2)]
        targets = [[(F(-2), F(2))], [(F(-2), F(-1)), (F(1, 3), F(2))],
                   [(F(-2), F(-2)), (F(1), F(1))]]
        tested = 0
        for assignment, support, radius in product(product("ABC", repeat=4), targets, [F(0), F(1), F(3, 2)]):
            group_at = dict(zip(sites, assignment))
            groups = sorted(set(assignment))
            costs = {g: c for g, c in zip("ABC", [F(1, 2), F(4), F(7, 2)]) if g in groups}
            events = sorted({p for piece in support for p in piece} |
                            {p + d for p in sites for d in [-radius, radius]})
            points = [p for p in events + [(a+b)/2 for a, b in zip(events, events[1:])]
                      if any(a <= p <= b for a, b in support)]
            breaks = []
            for n in range(len(groups)+1):
                for removed in combinations(groups, n):
                    kept = [p for p, g in group_at.items() if g not in removed]
                    if any(all(abs(p-x) > radius for p in kept) for x in points):
                        breaks.append(sum(costs[g] for g in removed))
            actual, witness, lost = minimum_probe_source_failure_cost(support, group_at, radius, costs)
            self.assertEqual(actual, min(breaks))
            self.assertIn(witness, points)
            self.assertEqual(actual, sum(costs[g] for g in lost))
            self.assertTrue(all(abs(p-witness) > radius for p, g in group_at.items() if g not in lost))
            tested += 1
        self.assertEqual(tested, 729)

    def test_audit_pinned_cost_model_and_input_errors(self):
        ref = b"reference,offset_lower,offset_upper\nR,-1,1\n"
        grid = b"offset,reservation\n-1,mandatory\n0,mandatory\n1,mandatory\n"
        groups = b"source_id,offset\nA,-1\nA,0\nB,1\n"
        costs = b"source_id,loss_cost\nA,0.5\nB,7\n"
        def analyze(data, digest=None):
            return audit(ref, sha256(ref).hexdigest(), "-1", "1", 0,
                         probe_grid_raw=grid, probe_grid_sha256=sha256(grid).hexdigest(),
                         probe_grid_max_distance="0.5", probe_source_groups_raw=groups,
                         probe_source_groups_sha256=sha256(groups).hexdigest(),
                         probe_source_costs_raw=data,
                         probe_source_costs_sha256=digest or sha256(data).hexdigest())
        out = analyze(costs)["probe_grid_plan"]["reserved_source_loss_cost_threshold"]
        self.assertEqual(out["minimum_breaking_loss_cost_exact"], "1/2")
        self.assertEqual(out["lost_source_witness_ids"], ["A"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            analyze(costs, "0" * 64)
        for entries in [b"A,1\n", b"A,0\nB,2\n", b"A,1\nB,2\nB,2\n", b"A,1\nB,2\nC,2\n"]:
            with self.assertRaises(ValueError):
                analyze(b"source_id,loss_cost\n" + entries)
