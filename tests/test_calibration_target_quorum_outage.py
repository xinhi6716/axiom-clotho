from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_target_quorum_outage import audit


def arguments(points, probes, costs, groups):
    rows = [
        ("critical_offset", ((p,) for p in points)),
        ("probe_offset,source_id", probes),
        ("source_id,loss_cost", costs.items()),
        ("group_id,critical_offset,min_newly_lost",
         ((g, p, q) for g, (ps, q) in groups.items() for p in ps)),
    ]
    out = []
    for header, data in rows:
        raw = (header + "\n" + "".join(",".join(map(str, row)) + "\n" for row in data)).encode()
        out.extend((raw, sha256(raw).hexdigest()))
    return out


class TargetQuorumOutageTest(unittest.TestCase):
    def test_pooled_quota_and_individual_minima_miss_shared_optimum(self):
        # Group minima cost two each (A and B), but the globally cheapest
        # common outage is C alone. An anonymous quota of two costs only two,
        # as failure of A loses points 0 and 1, both from the first group.
        args = arguments(range(4), [(0, "A"), (1, "A"), (2, "B"), (3, "C")],
                         {"A": 2, "B": 2, "C": 3}, {"low": ([0, 1, 3], 1), "high": ([2, 3], 1)})
        got = audit(*args, "0")
        self.assertTrue(got["joint_target_reachable"])
        self.assertEqual(got["minimum_additional_loss_cost"], 3)
        self.assertEqual(got["additional_failed_sources_witness"], ["C"])
        self.assertEqual([r["witness_newly_lost_offsets_exact"] for r in got["groups"]],
                         [["3"], ["3"]])

    def test_known_status_nominal_and_previous_loss_do_not_fill_quota(self):
        args = arguments(range(5), [(0, "A"), (1, "A"), (1, "B"), (2, "C"), (3, "D")],
                         {"A": 90, "B": 3, "C": 2, "D": 1},
                         {"g": ([0, 1, 2, 3, 4], 2)})
        got = audit(*args, "0", known_failed=["A"], known_retained=["C"])
        self.assertEqual(got["minimum_additional_loss_cost"], 4)
        self.assertEqual(got["additional_failed_sources_witness"], ["B", "D"])
        r = got["groups"][0]
        self.assertEqual([r["nominal_gap_count"], r["already_lost_count"],
                          r["protected_by_known_retained_count"], r["max_possible_newly_lost"]],
                         [1, 1, 1, 2])
        hold = audit(*args, "0", known_failed=["A"], known_retained=["C", "B"])
        self.assertFalse(hold["joint_target_reachable"])
        self.assertEqual(hold["minimum_cost_scenario_count"], 0)
        self.assertIsNone(hold["groups"][0]["witness_newly_lost_offsets_exact"])

    def test_ties_include_different_sized_sets(self):
        args = arguments(range(3), [(0, "A"), (1, "B"), (2, "C")],
                         {"A": 1, "B": 1, "C": 2}, {"a": ([0, 2], 1), "b": ([1, 2], 1)})
        got = audit(*args, "0")
        self.assertEqual(got["minimum_cost_scenario_count"], 2)
        self.assertEqual(got["additional_failed_sources_witness"], ["C"])

    def test_seeded_independent_complete_outages(self):
        rng = random.Random(271839)
        for _ in range(650):
            points = list(range(6))
            sources = "ABCD"[:rng.randrange(1, 5)]
            probes = [(p, s) for s in sources for p in rng.sample(points, rng.randrange(1, 5))]
            costs = {s: rng.randrange(1, 7) for s in sources}
            groups = {}
            for group in "xyz"[:rng.randrange(1, 4)]:
                members = rng.sample(points, rng.randrange(1, 5))
                groups[group] = (members, rng.randrange(1, len(members) + 1))
            failed = [s for s in sources if rng.randrange(5) == 0]
            retained = [s for s in sources if s not in failed and rng.randrange(5) == 0]
            optional = sorted(set(sources) - set(failed) - set(retained))
            radius = rng.choice(("0", "0.5", "1", "2"))
            supports = {p: {s for x, s in probes if abs(p - x) <= Fraction(radius)} for p in points}
            hits = []
            for n in range(len(optional) + 1):
                for names in combinations(optional, n):
                    before = set(failed)
                    after = before | set(names)
                    lost = {p for p in points if supports[p] and
                            not supports[p] <= before and supports[p] <= after}
                    if all(len(set(members) & lost) >= q for members, q in groups.values()):
                        hits.append((sum(costs[s] for s in names), len(names), names, lost))
            got = audit(*arguments(points, probes, costs, groups), radius,
                        known_failed=failed, known_retained=retained)
            self.assertEqual(got["joint_target_reachable"], bool(hits))
            if hits:
                c, _, names, lost = min(hits)
                self.assertEqual(got["minimum_additional_loss_cost"], c)
                self.assertEqual(got["minimum_cost_scenario_count"], sum(h[0] == c for h in hits))
                self.assertEqual(got["additional_failed_sources_witness"], list(names))
                for row in got["groups"]:
                    self.assertEqual(row["witness_newly_lost_offsets_exact"],
                                     list(map(str, sorted(lost & set(groups[row["group_id"]][0])))))
            else:
                self.assertIsNone(got["minimum_additional_loss_cost"])
                self.assertIsNone(got["additional_failed_sources_witness"])

    def test_inconsistent_rosters_and_cli_byte_pins(self):
        args = arguments([0], [(0, "A")], {"A": 1}, {"x": ([0], 1)})
        with self.assertRaises(ValueError):
            audit(*args, "0", known_failed=["A"], known_retained=["A"])
        with self.assertRaises(ValueError):
            audit(*args, "0", known_retained=["absent"])
        with self.assertRaises(ValueError):
            audit(*arguments([0], [(0, "A")], {"A": 1}, {"x": ([0, "0.0"], 1)}), "0")
        with self.assertRaises(ValueError):
            audit(*arguments([0], [(0, "A")], {"A": 1}, {"x": ([1], 1)}), "0")
        with self.assertRaises(ValueError):
            audit(*arguments([0], [(0, "A")], {"A": 1}, {"x": ([0], 2)}), "0")
        tool = Path(__file__).resolve().parents[1] / "tools/audit_calibration_target_quorum_outage.py"
        with tempfile.TemporaryDirectory() as directory:
            cmd = [sys.executable, str(tool), "--radius", "0"]
            for role, raw, pin in zip(("critical-offsets", "probes", "source-costs", "groups"),
                                      args[::2], args[1::2]):
                path = Path(directory) / role
                path.write_bytes(raw)
                cmd.extend([f"--{role}", str(path), f"--{role}-sha256", pin])
            ok = subprocess.run(cmd, capture_output=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["minimum_additional_loss_cost"], 1)
            (Path(directory) / "groups").write_bytes(args[-2] + b"\n")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
