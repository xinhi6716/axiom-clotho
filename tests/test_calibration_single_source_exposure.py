from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from unittest import TestCase

from tools.audit_calibration_reference_support import audit, single_source_exposure_ledger


class SourceExposureTests(TestCase):
    def test_exact_sweep_against_direct_point_membership(self):
        sites = tuple(map(F, [-2, -1, 0, 1, 2]))
        targets = [[(F(-2), F(2))], [(F(-2), F(-1)), (F(0), F(0)), (F(1), F(3))],
                   [(F(-1), F(-1)), (F(1, 4), F(1, 4))], []]
        for groups, target, radius in product(product("ABC", repeat=len(sites)), targets,
                                               (F(0), F(1, 3), F(1))):
            group_at = dict(zip(sites, groups))
            total, nominal, exposed = single_source_exposure_ledger(target, group_at, radius)
            self.assertEqual(total, sum(hi-lo for lo,hi in target))
            events = sorted({p for pair in target for p in pair}
                            | {p+d for p in sites for d in (-radius, radius)})

            def membership(point, source):
                owners = {group for p,group in group_at.items() if abs(p-point) <= radius}
                return (owners == ({source} if source else set()) and
                        any(lo <= point <= hi for lo,hi in target))

            midpoints = [(a+b)/2 for a,b in zip(events,events[1:])]
            for source, (width, n_points, witness) in [(None, nominal), *exposed.items()]:
                active = [membership(mid, source) for mid in midpoints]
                point_active = [membership(p, source) for p in events]
                self.assertEqual(width, sum((b-a) for a,b,yes in
                                            zip(events,events[1:],active) if yes))
                self.assertEqual(n_points, sum(yes and not left and not right
                    for yes,left,right in zip(point_active,[False]+active,active+[False])))
                if any(active) or any(point_active):
                    self.assertTrue(membership(witness, source))
                else:
                    self.assertIsNone(witness)

    def test_pinned_report_separates_existing_and_new_width(self):
        refs = b"reference,offset_lower,offset_upper\nR,-3,3\n"
        grid = b"offset,reservation\n-2,mandatory\n0,mandatory\n1,mandatory\n"
        groups = b"source_id,offset\nA,-2\nA,0\nB,1\n"
        with self.assertRaisesRegex(ValueError, "pinned probe source groups"):
            audit(refs, sha256(refs).hexdigest(), "-3", "3", 0,
                  audit_single_source_exposure=True)
        kwargs = dict(probe_grid_raw=grid, probe_grid_sha256=sha256(grid).hexdigest(),
                      probe_grid_max_distance="1", probe_source_groups_raw=groups,
                      probe_source_groups_sha256=sha256(groups).hexdigest())
        baseline = audit(refs, sha256(refs).hexdigest(), "-3", "3", 0, **kwargs)
        report = audit(refs, sha256(refs).hexdigest(), "-3", "3", 0,
                       audit_single_source_exposure=True, **kwargs)
        d = report["probe_grid_plan"].pop("reserved_single_source_exposure")
        self.assertEqual(report, baseline)
        self.assertEqual(d["target_offset_width_exact"], "6")
        self.assertEqual(d["nominal_gap"]["offset_width_exact"], "1")
        self.assertEqual([q["offset_width_exact"] for q in d["newly_uncovered_by_source"]],
                         ["3", "1"])
        self.assertEqual([q["lost_source_id"] for q in d["newly_uncovered_by_source"]], ["A", "B"])
