import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

from test_rram_write_pair_audit import ACTION_HEADER, WritePairAudit as _Cli, planned, triplet
from test_rram_write_pair_cell_depth import MODULE


def pair(chip, cell, episode, direction):
    groups = []
    for i, kind in enumerate(direction):
        events = triplet(chip, f"t{i}", 3 * i)
        for e in events:
            e[1:3] = (cell, episode)
        events[1][7] = {"A": "2e-7", "B": "3e-7"}[kind]
        groups.append(events)
    return groups


class WritePairOrderBalance(unittest.TestCase):
    run_rows = _Cli.run_rows

    def evaluate(self, groups, floor=None):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contrast.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                csv.writer(output).writerows([ACTION_HEADER[4:],
                    ("example", "0.20", "-1.2", "2e-7"),
                    ("example", "0.20", "-1.2", "3e-7")])
            extra = ["--require-same-cell-action-contrast", str(path)]
            if floor:
                extra.extend(("--minimum-each-order-per-chip", str(floor)))
            return self.run_rows(sum(groups, []), actions=[planned(g) for g in groups], extra=extra)

    def test_one_way_has_complete_pairs_but_fails_new_gate(self):
        groups = [e for chip in ("privateA", "privateB") for cell in ("x", "y")
                  for e in pair(chip, cell, "ep", "AB")]
        legacy = self.evaluate(groups)
        got = self.evaluate(groups, 1)
        self.assertEqual((legacy.returncode, got.returncode), (0, 1), got.stderr)
        self.assertNotIn("private", got.stdout)
        result = json.loads(got.stdout)
        order = result.pop("frozen_same_cell_order_balance")
        self.assertEqual(result, json.loads(legacy.stdout))
        self.assertEqual(order["minimum_exclusive_cells_across_chips_by_order"],
                         {"a_before_b": 2, "b_before_a": 0})

    def test_mixed_and_repeated_cells_do_not_inflate_order_floors(self):
        groups = [e for cell, ep, order in (
            ("x", "ep", "AB"), ("y", "ep", "BA"),
            ("mixed", "ep1", "AB"), ("mixed", "ep2", "BA"),
            ("unresolved", "ep1", "AB"), ("unresolved", "ep2", "AAB"),
            ("split", "ep1", "A"), ("split", "ep2", "B"),
        ) for e in pair("chip", cell, ep, order)]
        got = self.evaluate(groups, 1)
        self.assertEqual(got.returncode, 0, got.stderr)
        balance = json.loads(got.stdout)["frozen_same_cell_order_balance"]
        self.assertEqual(balance["planned_contrast_cells_by_status"],
                         {"a_before_b": 1, "b_before_a": 1, "mixed_order": 1, "unresolved": 2})
        self.assertEqual(balance["planned_contrast_episodes_by_status"],
                         {"a_before_b": 3, "b_before_a": 2,
                          "repeated_planned_action": 1, "missing_paired_action_in_episode_plan": 2})
        self.assertEqual(self.evaluate(groups, 2).returncode, 1)
        self.assertEqual(self.run_rows(sum(groups, []),
            extra=("--minimum-each-order-per-chip", "1")).returncode, 2)

    def test_order_floor_against_explicit_partition_oracle(self):
        # Two cells per chip, two episodes per cell; include the third chip
        # with only off-contrast planned actions in a separate run.
        options = ("AB", "BA", "A", "AAB", "AX")
        for a, b, c, d in product(options, repeat=4):
            cells = ((a, b), (c, d))
            plan, indexes = {}, {}
            for cell, episodes in enumerate(cells):
                for ep, seq in enumerate(episodes):
                    for j, action in enumerate(seq):
                        key = (0, cell, ep, j)
                        plan[key] = "B" if action == "X" else action
                        if action != "X":
                            indexes[key] = j
            expected = {order: sum(episodes == (order, order) for episodes in cells)
                        for order in ("AB", "BA")}
            for extra_chip in (False, True):
                if extra_chip:
                    plan[(1, 0, 0, 0)] = "unrelated"
                report = MODULE.same_cell_order_balance(plan, indexes, ("A", "B"), 1)
                self.assertEqual(report["minimum_exclusive_cells_across_chips_by_order"],
                    {"a_before_b": expected["AB"] if not extra_chip else 0,
                     "b_before_a": expected["BA"] if not extra_chip else 0})
                self.assertEqual(report["every_chip_meets_both_order_minima"],
                                 not extra_chip and all(expected.values()))


del _Cli
