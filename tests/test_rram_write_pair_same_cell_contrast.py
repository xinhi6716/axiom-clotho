from collections import Counter
import csv
import json
from pathlib import Path
import random
import tempfile
import unittest

from test_rram_write_pair_audit import ACTION_HEADER, planned
from test_rram_write_pair_cell_depth import MODULE, rows, WritePairCellDepth as _ExistingCli


REPORT = "frozen_same_cell_action_contrast"
FLAG = "--require-same-cell-action-contrast"
FLOOR = "--minimum-paired-cells-per-chip"
ACTION_A = ("example", "0.20", "-1.2", "2e-7")
ACTION_B = ("example", "2e-1", "-1.2", "3e-7")


class WritePairSameCellContrast(unittest.TestCase):
    run_rows = _ExistingCli.run_rows

    def evaluate(self, captured, *, plan=None, contrast=(ACTION_A, ACTION_B), extra=()):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "contrast.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                csv.writer(output).writerows([ACTION_HEADER[4:], *contrast])
            return self.run_rows(captured, actions=plan, extra=(FLAG, str(path), *extra))

    def test_action_depth_can_pass_entirely_disjoint_cell_populations(self):
        for disjoint in (True, False):
            groups = [rows(chip, f"privateCell{cell + (2 if disjoint and a else 0)}",
                           f"episode{a}", width=width)
                      for chip in ("privateChipA", "privateChipB") for cell in (0, 1)
                      for a, width in enumerate(("2e-7", "0.000000300"))]
            captured = sum(groups, [])
            plan = [planned(group) for group in groups]
            marginal = ("--require-action-cells-per-chip", "2")
            legacy = self.run_rows(captured, actions=plan, extra=marginal)
            self.assertEqual(legacy.returncode, 0)
            self.assertNotIn(REPORT, json.loads(legacy.stdout))
            result = self.evaluate(captured, plan=plan, extra=(*marginal, FLOOR, "2"))
            self.assertEqual(result.returncode, int(disjoint), result.stderr)
            self.assertNotIn("private", result.stdout)
            depth = 0 if disjoint else 2
            self.assertEqual(json.loads(result.stdout)[REPORT], {
                layer: {"declared_chip_denominator": 2, "minimum_paired_cells_per_chip": 2,
                        "chips_by_paired_cell_count": {str(depth): 2},
                        "minimum_observed_paired_cells_across_chips": depth,
                        "every_chip_meets_minimum": not disjoint}
                for layer in ("planned", "eligible_and_plan_matched")
            })

    def test_frozen_denominator_and_plan_match_keep_missing_or_wrong_chip_at_zero(self):
        groups = [rows(chip, "sameTextNotSameChip", f"episode{a}", width=width)
                  for chip in ("A", "B") for a, width in enumerate(("2e-7", "3e-7"))]
        plan = [planned(group) for group in groups]
        for final in ([], groups[-1][:2], rows("B", "sameTextNotSameChip", "episode1",
                                               width="3.0000000000000000001e-7")):
            result = self.evaluate(sum(groups[:-1], []) + final, plan=plan)
            self.assertEqual(result.returncode, 1, result.stderr)
            got = json.loads(result.stdout)[REPORT]
            self.assertEqual(got["planned"]["chips_by_paired_cell_count"], {"1": 2})
            self.assertEqual(got["eligible_and_plan_matched"]["chips_by_paired_cell_count"],
                             {"0": 1, "1": 1})
        result = self.evaluate(sum(groups[:2], []), plan=plan)
        got = json.loads(result.stdout)[REPORT]["eligible_and_plan_matched"]
        self.assertEqual(got["declared_chip_denominator"], 2)
        self.assertEqual(got["chips_by_paired_cell_count"], {"0": 1, "1": 1})

    def test_duplicate_episodes_do_not_raise_floor_and_valid_unplanned_cell_cannot_rescue(self):
        groups = [rows("A", "cell", f"episode{k}", width=width)
                  for k, width in enumerate(("2e-7", "3e-7") * 3)]
        extra = [rows("A", "unscheduled", f"episode{k}", width=width)
                 for k, width in enumerate(("2e-7", "3e-7"))]
        result = self.evaluate(sum(groups + extra, []), plan=[planned(g) for g in groups],
                               extra=(FLOOR, "2"))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout)[REPORT]["eligible_and_plan_matched"]
                         ["chips_by_paired_cell_count"], {"1": 1})

    def test_invalid_contrast_metadata_and_orphaned_flags_return_2(self):
        group = rows("A", "X", "one")
        plan = [planned(group)]
        for bad in ((ACTION_A,), (ACTION_A, ACTION_B, ACTION_A),
                    (ACTION_A, ("example", "2e-1", "-1.2", "0.0000002")),
                    (ACTION_A, ("example", "0.3", "-1.2", "3e-7")),
                    (ACTION_A, ("private", "0.2", "-1.2", "3e-7")),
                    (ACTION_A, ("example", "0.2", "-1.2", "0"))):
            result = self.evaluate(group, plan=plan, contrast=bad)
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertNotIn("private", result.stderr)
        for result in (self.evaluate(group), self.run_rows(group, extra=(FLOOR, "1")),
                       self.evaluate(group, plan=plan, extra=(FLOOR, "100001"))):
            self.assertEqual((result.returncode, result.stdout), (2, ""))

    def test_sparse_intersection_matches_dense_oracle(self):
        rng = random.Random(634398)
        for _ in range(1800):
            chips = set(range(rng.randint(1, 8)))
            entries = [(rng.randrange(3), (rng.choice(sorted(chips)), rng.randrange(8)))
                       for _ in range(rng.randrange(180))]
            floor = rng.randint(1, 8)
            per_chip = []
            for chip in sorted(chips):
                per_chip.append(sum(
                    all((a, (chip, c)) in entries for a in (0, 1))
                    for c in range(8)
                ))
            got = MODULE.same_cell_contrast_depth(entries, chips, (0, 1), floor)
            self.assertEqual(got["minimum_observed_paired_cells_across_chips"], min(per_chip))
            self.assertEqual(got["chips_by_paired_cell_count"],
                             {str(k): v for k, v in Counter(per_chip).items()})
            self.assertEqual(got["every_chip_meets_minimum"], all(n >= floor for n in per_chip))


del _ExistingCli
