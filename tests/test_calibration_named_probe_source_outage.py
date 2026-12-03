from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from unittest import TestCase

from tools.audit_calibration_reference_support import (
    audit,
    uncovered_after_named_probe_source_loss,
)


class NamedOutageTests(TestCase):
    def test_interval_output_against_independent_membership(self):
        sites = tuple(map(F, [-2, -1, 0, 1, 2]))
        patterns = [[(F(-2), F(2))], [(F(-3), F(-2)), (F(0), F(2))],
                    [(F(-1), F(-1)), (F(1, 3), F(1, 3))]]
        for assignment, target, radius, failed in product(
            product("AB", repeat=len(sites)), patterns, [F(0), F(2, 3), F(1)],
            (set(), {"A"}, {"B"}, {"A", "B"}),
        ):
            g = dict(zip(sites, assignment))
            gaps = uncovered_after_named_probe_source_loss(target, g, radius, failed)
            events = sorted({p for piece in target for p in piece}
                            | {p+d for p in sites for d in (-radius, radius)})
            for x in events + [(a+b)/2 for a,b in zip(events, events[1:])]:
                expected = (any(a <= x <= b for a,b in target)
                            and all(abs(p-x) > radius for p in sites if g[p] not in failed))
                actual = sum((a < x or (a == x and ac)) and (x < b or (x == b and bc))
                             for a,b,ac,bc in gaps)
                self.assertEqual(actual, int(expected), (x, target, g, radius, failed))

    def test_pinned_audit_reports_distinct_named_losses_and_boundaries(self):
        refs = b"reference,offset_lower,offset_upper\nR,-2,2\n"
        grid = b"offset,reservation\n-1,mandatory\n0,mandatory\n1,mandatory\n"
        groups = b"source_id,offset\nA,-1\nA,0\nB,1\n"

        def run(outage, pin=None):
            return audit(refs, sha256(refs).hexdigest(), "-2", "2", 0,
                         probe_grid_raw=grid, probe_grid_sha256=sha256(grid).hexdigest(),
                         probe_grid_max_distance="1", probe_source_groups_raw=groups,
                         probe_source_groups_sha256=sha256(groups).hexdigest(),
                         probe_source_outage_raw=outage,
                         probe_source_outage_sha256=pin or sha256(outage).hexdigest()
                         )["probe_grid_plan"]["reserved_named_source_outage"]

        a = run(b"source_id\nA\n")
        self.assertEqual(a["failed_source_ids"], ["A"])
        self.assertEqual(a["surviving_probe_count"], 1)
        self.assertEqual(a["uncovered_target_intervals"], [{
            "lower_exact": "-2", "upper_exact": "0", "lower_closed": True, "upper_closed": False,
        }])
        self.assertEqual(a["first_uncovered_witness_exact"], "-2")
        b = run(b"source_id\nB\n")
        self.assertEqual(b["uncovered_target_intervals"], [{
            "lower_exact": "1", "upper_exact": "2", "lower_closed": False, "upper_closed": True,
        }])
        self.assertEqual(b["first_uncovered_witness_exact"], "3/2")
        self.assertEqual(run(b"source_id\n")["status"], "COVERED_UNDER_DECLARED_OUTAGE")
        self.assertEqual(run(b"source_id\nA\nB\n")["surviving_probe_count"], 0)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            run(b"source_id\nA\n", "0"*64)
        for bad in (b"A\n", b"source_id\nA\nA\n", b"source_id\nC\n"):
            with self.assertRaises(ValueError):
                run(bad)
