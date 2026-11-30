import importlib.util
import json
from pathlib import Path
import random
import unittest

from test_rram_write_pair_audit import WritePairAudit as _ExistingCli, planned, triplet

TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_write_pairs.py"
SPEC = importlib.util.spec_from_file_location("write_pair_cell_depth", TOOL)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
DEPTH = "declared_exact_action_cell_depth"
BY_DEPTH = "exact_action_strata_by_minimum_distinct_cell_count"
MATCHES = "exact_action_strata_meeting_depth_on_every_declared_chip"
FLAG = "--require-action-cells-per-chip"
JOINT = "--diagnose-joint-chip-support"


def rows(chip, cell, episode, *, width="2e-7"):
    events = triplet(chip)
    for event in events:
        event[1:3] = (cell, episode)
    events[1][7] = width
    return events


class WritePairCellDepth(unittest.TestCase):
    run_rows = _ExistingCli.run_rows

    def test_equal_chip_overlap_and_repeat_count_can_hide_no_cell_replication(self):
        captures = [
            rows(chip, "privateCell", "episodeA") + rows(chip, second, "episodeB", width="0.000000200")
            for second in ("privateCell", "otherCell")
            for chip in ("privateA", "privateB")
        ]
        old = [self.run_rows(a+b, extra=(JOINT,)) for a, b in zip(captures[::2], captures[1::2])]
        new = [self.run_rows(a+b, extra=(JOINT, FLAG, "2"))
               for a, b in zip(captures[::2], captures[1::2])]
        reports = [json.loads(result.stdout) for result in old+new]
        self.assertEqual([r.returncode for r in old+new], [0, 0, 1, 0])
        self.assertEqual(reports[0]["declared_exact_action_joint_chip_support"],
                         reports[1]["declared_exact_action_joint_chip_support"])
        for report in reports:
            self.assertEqual(report["eligible_transitions"], 4)
        self.assertNotIn(DEPTH, reports[0])
        for report, depth in zip(reports[2:], (1, 2)):
            self.assertEqual(report[DEPTH]["all_captured_chips"], {
                "declared_chip_denominator": 2, "minimum_distinct_cells_per_chip": 2,
                BY_DEPTH: {str(depth): 1}, MATCHES: int(depth == 2),
            })
        for result in new:
            self.assertNotIn("private", result.stdout)
            self.assertNotIn("otherCell", result.stdout)

    def test_bottleneck_requires_same_exact_action_and_counts_omitted_plans_zero(self):
        families = [rows(chip, cell, "E", width=w) for chip, cell, w in
                    (("A", "X", "2e-7"), ("A", "Y", "2e-7"), ("B", "X", "2e-7"),
                     ("B", "Y", "4e-7"), ("A", "X", "4e-7"))]
        families[-1] = rows("A", "X", "F", width="4e-7")
        captured = sum(families, [])
        result = self.run_rows(captured, extra=(FLAG, "2"))
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)[DEPTH]["all_captured_chips"][BY_DEPTH], {"1": 2})

        absent = rows("C", "X", "Z", width="8e-7")
        result = self.run_rows(captured, actions=[planned(x) for x in families+[absent]], extra=(FLAG, "2"))
        report = json.loads(result.stdout)[DEPTH]
        self.assertEqual(report["expected_roster_chips"][BY_DEPTH], {"0": 2})
        self.assertEqual(report["matching_action_roster_chips"][BY_DEPTH], {"0": 3})
        self.assertEqual(report["matching_action_roster_chips"]["declared_chip_denominator"], 3)
        self.assertEqual(result.returncode, 1)

    def test_ineligible_and_mismatched_cells_do_not_raise_planned_depth(self):
        a, b, c, d = (rows(chip, cell, "E") for chip in ("A", "B") for cell in ("X", "Y"))
        plan = [planned(g) for g in (a, b, c, d)]
        self.assertEqual(self.run_rows(a+b+c+d, actions=plan, extra=(FLAG, "2")).returncode, 0)
        d[1][7] = "3e-7"
        mismatch = self.run_rows(a+b+c+d, actions=plan, extra=(FLAG, "2"))
        self.assertEqual(mismatch.returncode, 1)
        report = json.loads(mismatch.stdout)[DEPTH]
        self.assertEqual(report["matching_action_roster_chips"][BY_DEPTH], {"1": 1})
        self.assertEqual(report["expected_roster_chips"][BY_DEPTH], {"0": 1, "1": 1})
        rejected = self.run_rows(a+b+c+d[:2], roster=[x[:4] for x in plan], extra=(FLAG, "2"))
        self.assertEqual(rejected.returncode, 1)
        self.assertEqual(json.loads(rejected.stdout)[DEPTH]["expected_roster_chips"][BY_DEPTH], {"1": 1})

    def test_bounded_integer_threshold_and_existing_shared_gate(self):
        a = rows("A", "X", "E")
        self.assertEqual(self.run_rows(a, extra=(FLAG, "1")).returncode, 0)
        self.assertEqual(self.run_rows(a, extra=(FLAG, "1", "--require-shared-action")).returncode, 1)
        for bad in ("0", "-1", "+2", "100001", "1.0", "2" * 200):
            answer = self.run_rows(a, extra=(FLAG, bad))
            self.assertEqual((answer.returncode, answer.stdout), (2, ""))
            self.assertIn("integer from 1 to", answer.stderr)

    def test_seeded_sparse_support_matches_dense_cartesian_oracle(self):
        from collections import Counter
        rng = random.Random(3018)
        for _ in range(1200):
            chips = set(range(rng.randint(1, 7)))
            actions = list(range(rng.randint(1, 9)))
            roster = actions[::2] if rng.randrange(2) else []
            entries = [(rng.choice(actions), (rng.randrange(len(chips)), rng.randrange(8)))
                       for _ in range(rng.randrange(60))]
            gate = rng.randint(1, 8)
            actual = MODULE.exact_action_cell_depth(entries, chips, gate, planned_actions=roster)
            oracle = Counter(min(len({cell for action, (k, cell) in entries if k == chip and action == item})
                                 for chip in chips)
                             for item in (set(roster) | {a for a, _ in entries}))
            self.assertEqual(actual[BY_DEPTH], {str(k): n for k, n in oracle.items()})
            self.assertEqual(actual[MATCHES], sum(n for k, n in oracle.items() if k >= gate))


del _ExistingCli
