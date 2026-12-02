from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import minimum_probe_cover

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class ProbeGridTests(unittest.TestCase):
    def test_exhaustive_grid_optimality(self):
        domain = range(-3, 4)
        supports = [((a, b),) for a in domain for b in domain if a <= b]
        supports += [((a, b), (c, d)) for a, b, c, d in product(domain, repeat=4)
                     if a <= b < c <= d]
        for pieces, dist, mask in product(supports, (F(0), F(1, 2), F(1), F(3, 2)), range(128)):
            grid = [x for i, x in enumerate(domain) if mask >> i & 1]
            active, schedule, failure = minimum_probe_cover(pieces, grid, dist)
            self.assertEqual(active, [x for x in grid if any(a <= x <= b for a,b in pieces)])
            # Independent oracle: with half-integral endpoints, quarters sample
            # all grid-window transitions and each open cell's interior.
            points = [F(k,4) for a,b in pieces for k in range(4*a,4*b+1)]
            full = (1 << len(points)) - 1
            bitsets = [sum(1 << i for i,p in enumerate(points) if abs(p-x) <= dist) for x in active]
            if schedule is not None:
                self.assertTrue(all(any(abs(p-x) <= dist for x in schedule) for p in points))
                limit = len(schedule)
                self.assertIsNone(failure)
            else:
                limit = len(active)+1
                self.assertIsNotNone(failure)
            for n in range(limit):
                for subset in combinations(bitsets,n):
                    result = 0
                    for bits in subset:
                        result |= bits
                    self.assertNotEqual(result,full)

    def test_cli_disconnected_and_hash_frozen(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            refs = d / "refs.csv"
            refs.write_bytes(b"reference,offset_lower,offset_upper\nL,-4,-2\nR,2,4\nB,-4,4\n")
            # B participates in the frozen nominal budget; quarantine L and R
            # in separate alternatives, so no shared center with max-invalid=1.
            scenarios = d / "scenarios.csv"
            scenarios.write_bytes(b"scenario,failure_id\nLeft,L\nRight,R\n")
            grid = d / "grid.csv"
            def run(raw, radius="1", extra=(), digest=None):
                grid.write_bytes(raw)
                return subprocess.run([sys.executable, str(CLI), "--references", str(refs),
                    "--references-sha256", sha256(refs.read_bytes()).hexdigest(),
                    "--offset-low=-4", "--offset-high=4", "--max-invalid", "1",
                    "--probe-grid", str(grid), "--probe-grid-sha256", digest or sha256(raw).hexdigest(),
                    "--probe-grid-max-distance="+radius, "--require-admissible", *extra],
                    capture_output=True, timeout=10)
            def output(p):
                self.assertEqual(p.returncode, 0, p.stderr)
                return json.loads(p.stdout)["probe_grid_plan"]
            offsets = b"offset\n-3\n0\n3\n"
            result = output(run(offsets))
            self.assertEqual(result["target_support_exact"], [["-4","-2"],["2","4"]])
            self.assertEqual(result["selected_offsets_exact"], ["-3","3"])
            self.assertEqual(result["minimum_probe_count"], 2)
            self.assertEqual(result["admissible_candidate_count"], 2)
            failure = output(run(b"offset\n-3\n0\n"))
            self.assertEqual(failure["status"], "UNCOVERED_SUPPORT")
            self.assertEqual(failure["uncovered_frontier_exact"], "2")
            self.assertIsNone(failure["minimum_probe_count"])
            extra = ("--quarantine-scenarios", str(scenarios),
                     "--quarantine-scenarios-sha256", sha256(scenarios.read_bytes()).hexdigest())
            self.assertEqual(output(run(offsets, extra=extra))["status"], "EMPTY_TARGET_SUPPORT")
            self.assertEqual(run(offsets, digest="0"*64).returncode, 2)
            self.assertEqual(run(b"offset\n-3\n-3.00\n").returncode, 2)
            self.assertEqual(run(offsets, radius="-1").returncode, 2)
