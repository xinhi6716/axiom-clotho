from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import reference_support

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class CalibrationReferenceSupportTests(unittest.TestCase):
    def test_real_cli_preserves_disconnected_support_and_empty_conflict(self):
        header = b"reference,offset_lower,offset_upper\r\n"
        raw = header + b"left,-2,-1\r\nwide,-2,2\r\nright,1,2\r\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refs.csv"
            path.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(path),
                   "--offset-low", "-2", "--offset-high", "2", "--max-invalid"]
            def run(k, digest):
                return subprocess.run([*cmd, str(k), "--references-sha256", digest],
                                      capture_output=True, check=False, timeout=10)
            digest = sha256(raw).hexdigest()
            ok = run(1, digest)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            report = json.loads(ok.stdout)
            self.assertEqual(report["offset_support_exact"], [["-2", "-1"], ["1", "2"]])
            self.assertEqual(report["reference_count"], 3)
            conflict = json.loads(run(0, digest).stdout)
            self.assertEqual(conflict["status"], "EMPTY_REFERENCE_SUPPORT")
            self.assertEqual(conflict["offset_support_exact"], [])
            self.assertEqual(json.loads(run(3, digest).stdout)["offset_support_exact"], [["-2", "2"]])
            for invalid in (4, -1):
                result = run(invalid, digest)
                self.assertEqual((result.returncode, result.stdout), (2, b""))
            path.write_bytes(raw + b"left,0,1\r\n")
            for expected, error in ((digest, b"references SHA-256 mismatch"),
                                    (sha256(path.read_bytes()).hexdigest(), b"duplicate reference ID")):
                result = run(1, expected)
                self.assertEqual((result.returncode, result.stdout), (2, b""))
                self.assertIn(error, result.stderr)

    def test_singletons_clipping_and_impossible_outside_references(self):
        refs = [(Q(0), Q(1)), (Q(1), Q(2)), (Q(3), Q(4))]
        self.assertEqual(reference_support((Q(0), Q(4)), refs, 1), ((Q(1), Q(1)),))
        self.assertEqual(reference_support((Q(1), Q(1)), refs, 1), ((Q(1), Q(1)),))
        self.assertEqual(reference_support((Q(5), Q(6)), refs, 2), ())

    def test_exact_rational_against_subset_enumeration(self):
        rng = random.Random(2026120206)
        def pair():
            return tuple(sorted(Q(rng.randint(-10, 10), rng.randint(1, 4)) for _ in range(2)))
        for i in range(600):
            domain = pair()
            refs = [pair() for _ in range(rng.randint(1, 8))]
            k = rng.randrange(len(refs) + 1)
            candidate = reference_support(domain, refs, k)
            intersections = [(max(a for a, _ in group + (domain,)), min(b for _, b in group + (domain,)))
                             for group in combinations(refs, len(refs) - k)]
            bounds = sorted({*domain, *(t for r in refs for t in r if domain[0] <= t <= domain[1])})
            probes = set(bounds) | {(a+b)/2 for a,b in zip(bounds, bounds[1:])}
            self.assertTrue(all(hi < next_lo for (_,hi), (next_lo,_) in zip(candidate, candidate[1:])))
            for x in probes:
                self.assertEqual(any(lo <= x <= hi for lo,hi in candidate),
                                 any(lo <= x <= hi for lo,hi in intersections), (i, x))


if __name__ == "__main__":
    unittest.main()
