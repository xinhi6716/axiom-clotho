from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
import json
from fractions import Fraction
from itertools import combinations
import random
import unittest
from unittest.mock import patch

from tools import audit_calibration_critical_offsets as module


def decimal_tenths(n):
    return f"{'-' if n < 0 else ''}{abs(n)//10}.{abs(n)%10}"


def inputs(points, probes):
    critical = ("critical_offset\n" + "".join(f"{x}\n" for x in points)).encode()
    source = ("probe_offset,source_id\n" + "".join(f"{v},{s}\n" for v, s in probes)).encode()
    return critical, hashlib.sha256(critical).hexdigest(), source, hashlib.sha256(source).hexdigest()


class CriticalOffsetTests(unittest.TestCase):
    def test_zero_width_but_positive_critical_count(self):
        args = inputs([0, 1, 2, 3, 4, 9], [(1, "A"), (3, "B")])
        report = module.audit(*args, "1", 1)
        self.assertEqual(report["nominal_gap_offsets_exact"], ["9"])
        self.assertEqual(report["maximum_newly_lost_count"], 2)
        self.assertEqual(report["witness_lost_sources"], ["A"])
        self.assertEqual(report["witness_newly_lost_offsets_exact"], ["0", "1"])
        self.assertEqual(module.audit(*args, "1", 2)["maximum_newly_lost_count"], 5)
        report = module.audit(*args, "0", 1)
        self.assertEqual(report["maximum_newly_lost_count"], 1)
        self.assertEqual(report["witness_newly_lost_offsets_exact"], ["1"])
        self.assertEqual(module.audit(*args, "1", 0)["witness_lost_sources"], [])
        args = inputs(["-.01", ".01"], [(".01", "A"), (".01", "B")])
        self.assertEqual(module.audit(*args, "0", 1)["maximum_newly_lost_count"], 0)

    def test_rejects_mutation_duplicate_values_and_bad_inputs(self):
        correct = inputs([1, 2], [(1, "A")])
        raw, pin, probes, probe_pin = correct
        with self.assertRaisesRegex(ValueError, "pinned"):
            module.audit(raw + b"3\n", pin, probes, probe_pin, "1", 1)
        with self.assertRaisesRegex(ValueError, "pinned"):
            module.audit(raw, pin, probes + b"3,B\n", probe_pin, "1", 1)
        for points, sources, radius, losses in [
            (["1", "1.00"], [(1, "A")], "1", 1),
            ([1], [("1.00", "A"), (1, "A")], "1", 1),
            ([1], [(1, "A")], "-0.01", 1),
            ([1], [(1, "A")], "1", True),
            ([1], [(1, "A")], "1", -1),
            ([1], [(1, "A")], "1", 13),
            ([1], [(1, "A")], "1e0", 1),
            ([1], [(1, "bad source")], "1", 1),
            ([1], [(n, f"s{n}") for n in range(13)], "1", 1),
            ([], [(1, "A")], "1", 1),
        ]:
            with self.subTest(points=points, radius=radius, losses=losses):
                with self.assertRaises(ValueError):
                    module.audit(*inputs(points, sources), radius, losses)

    def test_exact_oracle(self):
        rng = random.Random(0xCA15)
        for _ in range(1800):
            declared = sorted(rng.sample(range(-12, 13), rng.randrange(1, 14)))
            sources = "ABCDE"[:rng.randrange(1, 6)]
            probes = sorted({(rng.randrange(-12, 13), rng.choice(sources))
                             for _ in range(rng.randrange(1, 11))})
            sources = sorted({s for _, s in probes})
            limit = rng.randrange(5)
            radius = rng.randrange(7)
            covered = {x for x in declared if any(abs(y - x) <= radius for y, _ in probes)}
            scenarios = []
            for size in range(min(limit, len(sources)) + 1):
                for failed in combinations(sources, size):
                    after = {x for x in declared if any(abs(y - x) <= radius and s not in failed
                                                        for y, s in probes)}
                    scenarios.append((covered - after, failed))
            lost, witness = min(scenarios, key=lambda pair: (-len(pair[0]), len(pair[1]), pair[1]))
            report = module.audit(*inputs(
                [decimal_tenths(x) for x in declared],
                [(decimal_tenths(y), s) for y, s in probes]),
                decimal_tenths(radius), limit)
            self.assertEqual(report["maximum_newly_lost_count"], len(lost))
            self.assertEqual(report["witness_lost_sources"], list(witness))
            self.assertEqual(report["nominal_gap_count"], len(declared) - len(covered))
            self.assertEqual([Fraction(x) for x in report["witness_newly_lost_offsets_exact"]],
                             [Fraction(x, 10) for x in sorted(lost)])

    def test_minimum_threshold_tie_nominal_gaps_and_unreachable(self):
        args = inputs([0, 1, 2, 3, 4, 9], [(1, "A"), (3, "B")])
        report = module.audit(*args, "1", target_newly_lost=2)
        self.assertEqual(report["minimum_lost_source_count"], 1)
        self.assertEqual(report["witness_lost_sources"], ["A"])
        self.assertEqual(report["witness_newly_lost_offsets_exact"], ["0", "1"])
        report = module.audit(*args, "1", target_newly_lost=3)
        self.assertEqual(report["minimum_lost_source_count"], 2)
        self.assertEqual(report["witness_newly_lost_count"], 5)
        report = module.audit(*args, "1", target_newly_lost=6)
        self.assertFalse(report["target_reachable"])
        self.assertIsNone(report["minimum_lost_source_count"])
        self.assertIsNone(report["witness_lost_sources"])
        self.assertIsNone(report["witness_newly_lost_offsets_exact"])
        self.assertEqual(report["maximum_possible_newly_lost_count"], 5)
        self.assertEqual(report["nominal_gap_offsets_exact"], ["9"])
        for target in (True, 0, -1, 5000):
            with self.assertRaises(ValueError):
                module.audit(*args, "1", target_newly_lost=target)
        with self.assertRaises(ValueError):
            module.audit(*args, "1", 1, target_newly_lost=1)
        # The threshold mode chooses lexical A, not B's larger overshoot.
        args = inputs([0, 2, 3], [(0, "A"), (2, "B"), (3, "B")])
        self.assertEqual(module.audit(*args, "0", target_newly_lost=1)
                         ["witness_lost_sources"], ["A"])

    def test_minimum_threshold_exhaustive_random_oracle(self):
        rng = random.Random(0xCA16)
        for _ in range(1200):
            points = sorted(rng.sample(range(-7, 8), rng.randrange(1, 10)))
            probes = sorted({(rng.randrange(-7, 8), rng.choice("ABCDE"))
                             for _ in range(rng.randrange(1, 12))})
            sources = sorted({s for _, s in probes})
            radius, target = rng.randrange(5), rng.randrange(1, len(points) + 2)
            nominal = {x for x in points if any(abs(y - x) <= radius for y, _ in probes)}
            expected = next(((list(lost), sorted(newly))
                             for k in range(len(sources) + 1)
                             for lost in combinations(sources, k)
                             if len(newly := nominal - {x for x in points
                                    if any(abs(y - x) <= radius and s not in lost
                                           for y, s in probes)}) >= target), None)
            report = module.audit(*inputs(points, probes), str(radius), target_newly_lost=target)
            self.assertEqual(report["target_reachable"], expected is not None)
            self.assertEqual(report["maximum_possible_newly_lost_count"], len(nominal))
            if expected:
                lost, newly = expected
                self.assertEqual(report["minimum_lost_source_count"], len(lost))
                self.assertEqual(report["witness_lost_sources"], lost)
                self.assertEqual(report["witness_newly_lost_offsets_exact"], list(map(str, newly)))
            else:
                self.assertIsNone(report["witness_newly_lost_count"])

    def test_cli_uses_both_external_hashes(self):
        raw, pin, probes, probe_pin = inputs([1, 2], [(1, "A")])
        call = ["--critical-offsets", "critical.csv", "--critical-sha256", pin,
                "--probes", "probes.csv", "--probe-sha256", probe_pin,
                "--radius", "0", "--losses", "1"]
        with patch.object(module, "read_capped", side_effect=[raw, probes]), \
                redirect_stdout(io.StringIO()) as out:
            self.assertEqual(module.main(call), 0)
        self.assertEqual(json.loads(out.getvalue())["maximum_newly_lost_count"], 1)
        with patch.object(module, "read_capped", side_effect=[raw, probes]), \
                redirect_stdout(io.StringIO()) as threshold_out:
            self.assertEqual(module.main(call[:-2] + ["--target-newly-lost", "1"]), 0)
        self.assertEqual(json.loads(threshold_out.getvalue())["minimum_lost_source_count"], 1)
        with patch.object(module, "read_capped", side_effect=[raw, probes + b"\n"]), \
                redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            module.main(call)
        self.assertEqual(error.exception.code, 2)
