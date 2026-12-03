from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from unittest import TestCase

from tools.audit_calibration_reference_support import audit, source_loss_exposure_envelope


def contains(pieces, x):
    return any((a < x or a == x and ac) and (x < b or x == b and bc)
               for a, b, ac, bc in pieces)


class ExposureEnvelopeTests(TestCase):
    def test_endpoint_holes_and_zero_width_support(self):
        support = [(F(-2), F(2)), (F(3), F(3))]
        groups = {F(-1): "A", F(1): "B", F(3): "A"}
        self.assertEqual(source_loss_exposure_envelope(support, groups, F(1), 1), ([], [
            (F(-2), F(0), True, False), (F(0), F(2), False, False), (F(3), F(3), True, True)
        ]))
        self.assertEqual(source_loss_exposure_envelope(support, groups, F(1), 2), ([], [
            (F(-2), F(2), True, True), (F(3), F(3), True, True)
        ]))
        self.assertEqual(source_loss_exposure_envelope(support, groups, F(0), 1)[1], [
            (x, x, True, True) for x in groups
        ])

    def test_exact_against_enumerated_named_outages(self):
        sites = tuple(map(F, [-2, -1, 0, 1, 2]))
        supports = [[(F(-2), F(2))], [(F(-2), F(-1)), (F(0), F(0)), (F(1), F(3))],
                    [(F(1, 4), F(1, 4))], []]
        for ids, target, r, k in product(product("ABC", repeat=len(sites)), supports,
                                          (F(0), F(1, 3), F(1)), range(4)):
            group_at = dict(zip(sites, ids))
            events = sorted({p for ab in target for p in ab} |
                            {x+d for x in sites for d in (-r, r)})
            samples = events + [(a+b)/2 for a,b in zip(events, events[1:])]
            scenarios = [set(lost) for n in range(k+1) for lost in combinations(set(ids), n)]
            nominal, new = source_loss_exposure_envelope(target, group_at, r, k)
            for point in samples:
                inside = any(a <= point <= b for a,b in target)
                covering = {g for x,g in group_at.items() if abs(x-point) <= r}
                absent_under_any = any(not (covering - lost) for lost in scenarios)
                self.assertEqual(contains(nominal, point), inside and not covering)
                self.assertEqual(contains(new, point), inside and bool(covering) and absent_under_any)
            for pieces in (nominal, new):
                self.assertTrue(all(b < c or (b == c and not bc and not cc)
                                    for (_, b, _, bc), (c, _, cc, _) in zip(pieces, pieces[1:])))

    def test_both_reports_continue_to_match_baseline_and_sha_is_required(self):
        refs = b"reference,offset_lower,offset_upper\nR,-2,2\n"
        grid = b"offset,reservation\n-1,mandatory\n1,mandatory\n"
        groups = b"source_id,offset\nA,-1\nB,1\n"
        args = (refs, sha256(refs).hexdigest(), "-2", "2", 0)
        inputs = dict(probe_grid_raw=grid, probe_grid_sha256=sha256(grid).hexdigest(),
                      probe_grid_max_distance="1", probe_source_groups_raw=groups,
                      probe_source_groups_sha256=sha256(groups).hexdigest(),
                      audit_single_source_exposure=True, audit_probe_source_loss_budget=True)
        with self.assertRaisesRegex(ValueError, "pinned source groups"):
            audit(*args, probe_source_exposure_losses=1)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            audit(*args, probe_source_exposure_losses=1,
                  **{**inputs, "probe_source_groups_sha256": "a"*64})
        baseline = audit(*args, **inputs)
        got = audit(*args, probe_source_exposure_losses=1, **inputs)
        report = got["probe_grid_plan"].pop("reserved_source_loss_exposure_envelope")
        self.assertEqual(got, baseline)
        self.assertEqual(report["nominal_gaps"], {"offset_width_exact": "0", "intervals": []})
        self.assertEqual(report["newly_vulnerable"]["offset_width_exact"], "4")
        self.assertEqual([p["upper_closed"] for p in report["newly_vulnerable"]["intervals"]],
                         [False, True])
