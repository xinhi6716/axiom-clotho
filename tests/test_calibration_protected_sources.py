from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_protected_sources import audit


def receipt(points, probes):
    a = ("critical_offset\n" + "".join(f"{x}\n" for x in points)).encode()
    b = ("probe_offset,source_id\n" + "".join(f"{x},{s}\n" for x, s in probes)).encode()
    return a, sha256(a).hexdigest(), b, sha256(b).hexdigest()


def subsets(items, cap):
    for n in range(cap + 1):
        yield from combinations(items, n)


class ProtectionTests(unittest.TestCase):
    def test_nominal_gap_and_already_robust_are_not_conflated(self):
        probes = [(0, "a"), (0, "z"), (1, "a")]
        self.assertEqual(audit(*receipt([0], probes), "0", 1)["protected_source_witness"], [])
        r = audit(*receipt([0, 2], probes), "0", 1)
        self.assertFalse(r["protection_possible"])
        self.assertEqual(r["nominal_gap_offsets_exact"], ["2"])
        self.assertIsNone(r["minimum_protected_source_count"])
        self.assertIsNone(r["protected_source_witness"])

    def test_coherent_multisource_cover_and_stable_tie(self):
        probes = [(0, "alpha"), (0, "z"), (1, "beta"), (1, "z"), (2, "omega")]
        r = audit(*receipt([2, 1, 0], probes), "0", 2)
        self.assertEqual(r["protected_source_witness"], ["omega", "z"])
        self.assertEqual(r["initially_vulnerable_offsets_exact"], ["0", "1", "2"])
        self.assertEqual(r, {**audit(*receipt([0, 1, 2], probes[::-1]), "0", 2),
                            "probe_sources_sha256": r["probe_sources_sha256"],
                            "critical_offsets_sha256": r["critical_offsets_sha256"]})
        self.assertEqual(audit(*receipt([0], probes), "0", 2)["protected_source_witness"], ["alpha"])

    def test_against_simulated_outages(self):
        rng = random.Random(191944)
        for _ in range(1500):
            points = sorted(rng.sample(range(-3, 5), rng.randrange(1, 6)))
            candidates = [(x, s) for x in range(-3, 5) for s in "ABCDEF"]
            probes = rng.sample(candidates, rng.randrange(1, 13))
            all_sources = sorted({s for _, s in probes})
            radius = rng.choice(("0", "0.5", "1", "2"))
            k = rng.randrange(7)

            def survivors_cover(removed):
                return all(any(abs(p - x) <= Fraction(radius) and s not in removed
                               for x, s in probes) for p in points)

            choice = next((list(protected) for protected in subsets(all_sources, len(all_sources))
                           if all(survivors_cover(gone) for gone in subsets(
                               [s for s in all_sources if s not in protected], k))), None)
            got = audit(*receipt(points, probes), radius, k)
            self.assertEqual(got["protected_source_witness"], choice)
            self.assertEqual(got["protection_possible"], choice is not None)
            self.assertEqual(got["minimum_protected_source_count"],
                             None if choice is None else len(choice))

    def test_schema_pin_and_cli(self):
        a, ap, b, bp = receipt([0], [(1, "a"), (0, "b")])
        for args in ((a, "0"*64, b, bp, "1", 1), (a, ap, b, "0"*64, "1", 1),
                     (a, ap, b, bp, "-1", 1), (a, ap, b, bp, "1", True),
                     (a, ap, b, bp, "1", 13)):
            with self.assertRaises(ValueError):
                audit(*args)
        for points, probes in ((["0.0", "0"], [(0, "a")]),
                               ([0], [(0, "a"), ("0.0", "a")]),
                               ([0], [(0, "bad source")]),
                               ([0], [(0, str(i)) for i in range(13)])):
            with self.assertRaises(ValueError):
                audit(*receipt(points, probes), "1", 1)
        with tempfile.TemporaryDirectory() as td:
            pa, pb = Path(td) / "a.csv", Path(td) / "b.csv"
            pa.write_bytes(a)
            pb.write_bytes(b)
            tool = Path(__file__).resolve().parents[1] / "tools/audit_calibration_protected_sources.py"
            proc = subprocess.run([sys.executable, str(tool), "--critical-offsets", str(pa),
                                   "--critical-sha256", ap, "--probes", str(pb),
                                   "--probe-sha256", bp, "--radius", "1", "--losses", "2"],
                                  capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout)["protected_source_witness"], ["a"])
