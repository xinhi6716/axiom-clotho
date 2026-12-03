import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools import audit_calibration_weighted_outage as module


def pinned(head, rows):
    raw = (head + "\n" + "".join(",".join(map(str, row)) + "\n" for row in rows)).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def inputs(points, probes, costs):
    return (*pinned("critical_offset", [(x,) for x in points]),
            *pinned("probe_offset,source_id", probes),
            *pinned("source_id,loss_cost", costs))


class WeightedOutageTests(unittest.TestCase):
    def test_minimum_cost_can_require_more_sources_and_excludes_nominal_gap(self):
        args = inputs([0, 1, 2, 3, 9], [(0, "A"), (1, "A"), (2, "B"), (3, "C")],
                      [("A", 7), ("B", 2), ("C", 2)])
        report = module.audit(*args, "0", 2)
        self.assertEqual(report["minimum_total_loss_cost"], 4)
        self.assertEqual(report["witness_lost_sources"], ["B", "C"])
        self.assertEqual(report["witness_newly_lost_offsets_exact"], ["2", "3"])
        self.assertEqual(report["nominal_gap_offsets_exact"], ["9"])
        report = module.audit(*args, "0", 5)
        self.assertFalse(report["target_reachable"])
        self.assertEqual(report["maximum_possible_newly_lost_count"], 4)
        self.assertIsNone(report["minimum_total_loss_cost"])
        self.assertIsNone(report["witness_newly_lost_offsets_exact"])

    def test_cost_ties_use_cardinality_then_lexical_not_lost_count(self):
        probes = [(0, "Z"), (1, "Z"), (2, "A"), (3, "B"), (4, "Y"), (5, "Y")]
        args = inputs(range(6), probes, [("Z", 2), ("A", 1), ("B", 1), ("Y", 2)])
        self.assertEqual(module.audit(*args, "0", 2)["witness_lost_sources"], ["Y"])
        args = inputs([0, 1, 2], [(0, "A"), (1, "B"), (2, "B")], [("A", 2), ("B", 2)])
        self.assertEqual(module.audit(*args, "0", 1)["witness_lost_sources"], ["A"])

    def test_rejects_pins_ids_costs_duplicate_probes_and_invalid_target(self):
        probes = [(0, "A"), (0, "B")]
        args = inputs([0], probes, [("A", 2), ("B", 1)])
        for i in (0, 2, 4):
            invalid = list(args)
            invalid[i] += b"\n"
            with self.assertRaisesRegex(ValueError, "pinned"):
                module.audit(*invalid, "0", 1)
        for roster in ([("A", 1)], [("A", 1), ("B", 1), ("C", 1)], [("A", 1), ("A", 2)],
                       [("A", 1), ("B", 0)], [("A", 1), ("B", "+1")],
                       [("A", 1), ("B", "1e2")], [("A", 1), ("B", "1000000000")]):
            with self.assertRaises(ValueError):
                module.audit(*inputs([0], probes, roster), "0", 1)
        with self.assertRaises(ValueError):
            module.audit(*inputs([0], probes + [("0.0", "A")], [("A", 2), ("B", 1)]),
                         "0", 1)
        with self.assertRaises(ValueError):
            module.audit(*args, "0", True)
        with self.assertRaises(ValueError):
            module.audit(*args, "-.1", 1)

    def test_independent_subset_oracle(self):
        rng = random.Random(0x1CA17)
        for _ in range(2000):
            points = sorted(rng.sample(range(-9, 10), rng.randint(1, 10)))
            probes = sorted({(rng.randint(-9, 9), rng.choice("ABCDE"))
                             for _ in range(rng.randint(1, 12))})
            costs = {s: rng.randint(1, 7) for s in sorted({s for _, s in probes})}
            radius, target = rng.randint(0, 4), rng.randint(1, len(points) + 1)

            def supported(excluded):
                return {x for x in points
                        if any(abs(y - x) <= radius and s not in excluded for y, s in probes)}

            nominal = supported(())
            feasible = []
            for size in range(1, len(costs) + 1):
                for subset in combinations(costs, size):
                    gone = sorted(nominal - supported(subset))
                    if len(gone) >= target:
                        feasible.append((sum(costs[s] for s in subset), size, subset, gone))
            report = module.audit(*inputs(points, probes, costs.items()), str(radius), target)
            self.assertEqual(report["maximum_possible_newly_lost_count"], len(nominal))
            self.assertEqual(report["nominal_gap_offsets_exact"],
                             list(map(str, sorted(set(points) - nominal))))
            self.assertEqual(report["target_reachable"], bool(feasible))
            if feasible:
                cost, _, subset, gone = min(feasible)
                self.assertEqual(report["minimum_total_loss_cost"], cost)
                self.assertEqual(report["witness_lost_sources"], list(subset))
                self.assertEqual(report["witness_newly_lost_offsets_exact"], list(map(str, gone)))
            else:
                self.assertIsNone(report["witness_lost_sources"])

    def test_cli_direct_execution_and_independent_cost_pin(self):
        args = inputs([".2", ".9"], [(".1", "A")], [("A", 13)])
        script = Path(module.__file__).resolve()
        with TemporaryDirectory() as directory:
            call = [sys.executable, str(script)]
            for i, role in enumerate(("critical-offsets", "probes", "loss-costs")):
                path = Path(directory, role + ".csv")
                path.write_bytes(args[i * 2])
                call.extend([f"--{role}", str(path), f"--{role}-sha256", args[i * 2 + 1]])
            call.extend(["--radius", ".1", "--target-newly-lost", "1"])
            result = subprocess.run(call, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["minimum_total_loss_cost"], 13)
            path.write_bytes(args[-2].replace(b"13", b"14"))
            result = subprocess.run(call, capture_output=True, check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"pinned", result.stderr)
