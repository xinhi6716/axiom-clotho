from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from unittest import TestCase

from tools.audit_calibration_reference_support import audit, worst_coherent_loss_width


class CoherentWorstWidthTests(TestCase):
    def test_independent_pointwise_outage_can_overstate_one_realized_outage(self):
        target = [(F(0), F(4)), (F(5), F(6)), (F(7), F(7))]
        probes = {F(1): "A", F(3): "B", F(7): "A"}
        self.assertEqual(worst_coherent_loss_width(target, probes, F(1), 0), (1, 0, ()))
        self.assertEqual(worst_coherent_loss_width(target, probes, F(1), 1), (1, 2, ("A",)))
        self.assertEqual(worst_coherent_loss_width(target, probes, F(1), 3), (1, 4, ("A", "B")))
        self.assertEqual(worst_coherent_loss_width(target, probes, F(0), 3), (5, 0, ()))

    def test_matches_explicit_outage_masks_and_midpoint_widths(self):
        sites = tuple(map(F, range(-2, 3)))
        for ids, support, radius, k in product(product("ABC", repeat=5),
            [[(F(-2), F(2))], [(F(-2), F(-1)), (F(0), F(0)), (F(1), F(3))],
             [(F(1, 4), F(1, 4))], []], (F(0), F(1, 3), F(1)), range(4)):
            groups = dict(zip(sites, ids))
            events = sorted({v for ab in support for v in ab} |
                            {x+d for x in sites for d in (-radius, radius)})
            atoms = []
            for a, b in zip(events, events[1:]):
                x = (a+b)/2
                if any(i < x < j for i, j in support):
                    atoms.append((b-a, {g for p, g in groups.items() if abs(p-x) <= radius}))
            nominal = sum(w for w, covering in atoms if not covering)
            choices = [(-sum(w for w, covering in atoms if covering and covering <= set(lost)),
                        n, lost) for n in range(k+1) for lost in combinations(sorted(set(ids)), n)]
            neg_new, _, lost = min(choices)
            self.assertEqual(worst_coherent_loss_width(support, groups, radius, k),
                             (nominal, -neg_new, lost))

    def test_report_opt_in_and_inherits_input_hash_and_gate(self):
        refs = b"reference,offset_lower,offset_upper\nR,0,4\n"
        grid = b"offset,reservation\n1,mandatory\n3,mandatory\n"
        raw = b"source_id,offset\nB,3\nA,1\n"
        args = refs, sha256(refs).hexdigest(), "0", "4", 0
        inputs = dict(probe_grid_raw=grid, probe_grid_sha256=sha256(grid).hexdigest(),
                      probe_grid_max_distance="1", probe_source_groups_raw=raw,
                      probe_source_groups_sha256=sha256(raw).hexdigest(),
                      probe_source_exposure_losses=1)
        baseline = audit(*args, **inputs)
        got = audit(*args, probe_source_worst_width_losses=1, **inputs)
        report = got["probe_grid_plan"].pop("reserved_source_worst_loss_width")
        self.assertEqual(baseline, got)
        self.assertEqual(report["maximum_newly_uncovered_width_exact"], "2")
        self.assertEqual(report["lost_source_ids"], ("A",))
        self.assertFalse(report["isolated_offsets_counted_in_width"])
        with self.assertRaisesRegex(ValueError, "pinned source groups"):
            audit(*args, probe_source_worst_width_losses=1)
        with self.assertRaisesRegex(ValueError, "mismatched"):
            audit(*args, probe_source_worst_width_losses=1,
                  **{**inputs, "probe_source_groups_sha256": "0"*64})

    def test_exponential_search_is_explicitly_bounded(self):
        groups = {F(i): str(i) for i in range(13)}
        with self.assertRaisesRegex(ValueError, "at most 12"):
            worst_coherent_loss_width([(F(0), F(12))], groups, F(1), 2)
        with self.assertRaisesRegex(ValueError, "integer"):
            worst_coherent_loss_width([], {}, F(1), True)
