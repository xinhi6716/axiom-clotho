from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import (
    minimum_probe_cover, minimum_probe_distance, residual_probe_support,
    worst_after_single_probe_loss,
)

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

    def test_exhaustive_reserved_grid_coverage(self):
        domain = range(-2, 3)
        supports = [((a, b),) for a in domain for b in domain if a <= b]
        supports += [((a, b), (c, d)) for a, b, c, d in product(domain, repeat=4)
                     if a <= b < c <= d]
        for pieces, dist in product(supports, (F(0), F(1, 2), F(1), F(3, 2))):
            grid = [x for x in domain if any(a <= x <= b for a,b in pieces)]
            points = [F(k,4) for a,b in pieces for k in range(4*a,4*b+1)]
            full = (1 << len(points)) - 1
            covers = {x: sum(1 << i for i,p in enumerate(points) if abs(p-x) <= dist)
                      for x in grid}
            for mask in product((0, 1, 2), repeat=len(grid)):
                must = [x for x, tag in zip(grid,mask) if tag == 1]
                opts = [x for x, tag in zip(grid,mask) if tag == 2]
                active, selected, witness = minimum_probe_cover(
                    residual_probe_support(pieces, must, dist), opts, dist,
                    admissible_support=pieces)
                self.assertEqual(active, opts)
                baseline = 0
                for x in must:
                    baseline |= covers[x]
                best = next((n for n in range(len(opts)+1)
                             if any(self.cover_bits(baseline, subset, covers) == full
                                    for subset in combinations(opts,n))), None)
                self.assertEqual(None if selected is None else len(selected), best)
                self.assertEqual(witness is None, best is not None)
                if selected is not None:
                    self.assertEqual(self.cover_bits(baseline, selected, covers), full)

    def test_probe_cap_against_subset_oracle(self):
        domain = [F(-2), F(-1, 2), F(0), F(1), F(5, 2)]
        supports = [((a, b),) for a in domain for b in domain if a <= b]
        supports += [((a, b), (c, d)) for a, b, c, d in product(domain, repeat=4)
                     if a <= b < c <= d]
        for pieces in supports:
            grid = [x for x in domain if any(a <= x <= b for a,b in pieces)]
            for mask in product((0, 1, 2), repeat=len(grid)):
                mandatory = [x for x, tag in zip(grid, mask) if tag == 1]
                optional = [x for x, tag in zip(grid, mask) if tag == 2]
                active = sorted(mandatory + optional)
                values_by_count = {}
                for k in range(len(optional)+1):
                    for added in combinations(optional, k):
                        chosen = mandatory + list(added)
                        if chosen:
                            # Use all pair intersections as candidate maxima;
                            # extra interior points cannot inflate the true max.
                            points = [x for ab in pieces for x in ab]
                            points += [(a+b)/2 for a,b in combinations(chosen, 2)
                                       if any(lo <= (a+b)/2 <= hi for lo,hi in pieces)]
                            worst = max(min(abs(p-x) for x in chosen) for p in points)
                            n = len(chosen)
                            values_by_count[n] = min(worst, values_by_count.get(n, worst))
                for cap in range(len(grid)+1):
                    expected = min((v for n,v in values_by_count.items() if n <= cap), default=None)
                    actual, schedule = minimum_probe_distance(pieces, active, mandatory, cap)
                    self.assertEqual(actual, expected, (pieces, mandatory, optional, cap))
                    if schedule is not None:
                        self.assertTrue(set(mandatory) <= set(schedule) <= set(active))
                        self.assertLessEqual(len(schedule), cap)
                        residual = residual_probe_support(pieces, schedule, actual)
                        self.assertFalse(residual)
                    else:
                        self.assertIsNone(expected)

    def test_fixed_reservation_loss_against_explicit_deletion(self):
        domain = [F(-2), F(-3, 5), F(0), F(1, 3), F(1), F(5, 2)]
        supports = [((a, b),) for a in domain for b in domain if a <= b]
        supports += [((a, b), (c, d)) for a, b, c, d in product(domain, repeat=4)
                     if a <= b < c <= d]
        for pieces in supports:
            grid = [p for p in domain if any(a <= p <= b for a, b in pieces)]
            for n in range(len(grid)+1):
                for fixed in combinations(grid, n):
                    values = []
                    for lost in fixed:
                        left = sorted(set(fixed) - {lost})
                        if not left:
                            continue
                        # Independent oracle enumerates every deletion and
                        # all pairwise equal-distance crossings of survivors.
                        points = [p for segment in pieces for p in segment]
                        points += [(a+b)/2 for a, b in combinations(left, 2)
                                   if any(lo <= (a+b)/2 <= hi for lo,hi in pieces)]
                        values.extend(min(abs(p-x) for x in left) for p in points)
                    actual = worst_after_single_probe_loss(pieces, list(reversed(fixed)))
                    self.assertEqual(None if actual is None else actual[0], max(values, default=None))
                    if actual is not None:
                        value, point, lost, survivor = actual
                        self.assertTrue(any(a <= point <= b for a,b in pieces))
                        self.assertIn(lost, fixed)
                        self.assertIn(survivor, fixed)
                        self.assertNotEqual(lost, survivor)
                        self.assertEqual(abs(point-survivor), value)
                        self.assertEqual(min(abs(point-x) for x in fixed if x != lost), value)

    def test_fractional_bisector_and_mandatory_upper_bound(self):
        self.assertEqual(minimum_probe_distance(((F(0), F(1, 10)),),
                                                 [F(0), F(1, 10)], [], 2),
                         (F(1, 20), [F(0), F(1, 10)]))
        self.assertEqual(minimum_probe_distance(((F(0), F(10)),),
                                                 [F(5), F(10)], [F(10)], 1),
                         (F(10), [F(10)]))

    @staticmethod
    def cover_bits(baseline, subset, covers):
        for x in subset:
            baseline |= covers[x]
        return baseline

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

            reserved = b"offset,reservation\n-4,mandatory\n-3,optional\n3,mandatory\n"
            result = output(run(reserved))
            self.assertEqual(result["mandatory_offsets_exact"], ["-4","3"])
            self.assertEqual(result["additional_offsets_exact"], ["-3"])
            self.assertEqual(result["minimum_probe_count"], 3)
            self.assertEqual(result["minimum_additional_probe_count"], 1)
            self.assertEqual(result["selected_offsets_exact"], ["-4","-3","3"])
            covered = output(run(b"offset,reservation\n-3,mandatory\n3,mandatory\n"))
            self.assertEqual(covered["minimum_additional_probe_count"], 0)
            invalid = output(run(b"offset,reservation\n-3,optional\n0,mandatory\n3,optional\n"))
            self.assertEqual(invalid["status"], "INADMISSIBLE_MANDATORY_PROBE")
            self.assertEqual(invalid["inadmissible_mandatory_offsets_exact"], ["0"])
            self.assertIsNone(invalid["selected_offsets_exact"])
            self.assertEqual(run(reserved.replace(b"mandatory",b"maybe")).returncode, 2)
            self.assertEqual(run(reserved+b"-4.0,optional\n").returncode, 2)

            cap1 = output(run(offsets, extra=("--probe-grid-max-total-probes", "1")))
            self.assertEqual(cap1["minimum_probe_count"], 2)
            self.assertEqual(cap1["minimax_under_probe_cap"], {
                "maximum_total_probe_count": 1, "status": "COVERED",
                "minimum_worst_distance_exact": "7", "selected_offsets_exact": ["3"],
                "selected_probe_count": 1, "meets_requested_maximum_distance": False,
            })
            cap2 = output(run(reserved, extra=("--probe-grid-max-total-probes", "2")))
            self.assertEqual(cap2["minimax_under_probe_cap"]["minimum_worst_distance_exact"], "2")
            self.assertEqual(cap2["minimax_under_probe_cap"]["selected_offsets_exact"], ["-4", "3"])
            cap0 = output(run(offsets, extra=("--probe-grid-max-total-probes", "0")))
            self.assertEqual(cap0["minimax_under_probe_cap"]["status"], "PROBE_CAP_TOO_SMALL")
            excluded = output(run(b"offset\n0\n", extra=("--probe-grid-max-total-probes", "2")))
            self.assertEqual(excluded["minimax_under_probe_cap"]["status"], "NO_ADMISSIBLE_PROBE")
            rejected = output(run(b"offset,reservation\n0,mandatory\n",
                                  extra=("--probe-grid-max-total-probes", "2")))
            self.assertEqual(rejected["minimax_under_probe_cap"]["status"],
                             "INADMISSIBLE_MANDATORY_PROBE")
            self.assertEqual(run(offsets, extra=("--probe-grid-max-total-probes", "-1")).returncode, 2)

            audit = ("--probe-grid-audit-reservations",)
            fixed = b"offset,reservation\n-3,mandatory\n3,mandatory\n-2,optional\n2,optional\n"
            loss = output(run(fixed, extra=audit))["single_loss_on_reserved_schedule"]
            self.assertEqual(loss, {
                "status": "UNCOVERED_AFTER_SINGLE_LOSS", "reserved_probe_count": 2,
                "worst_distance_exact": "7", "target_offset_witness_exact": "-4",
                "lost_probe_witness_exact": "-3", "nearest_surviving_probe_exact": "3",
            })
            self.assertEqual(output(run(fixed, radius="7", extra=audit))[
                "single_loss_on_reserved_schedule"]["status"], "COVERED_AFTER_ANY_SINGLE_LOSS")
            for raw, status in [
                (offsets, "NO_RESERVED_PROBES"),
                (b"offset,reservation\n-3,mandatory\n3,optional\n", "NO_SURVIVING_PROBE"),
                (b"offset,reservation\n0,mandatory\n3,mandatory\n", "INADMISSIBLE_MANDATORY_PROBE"),
            ]:
                loss = output(run(raw, extra=audit))["single_loss_on_reserved_schedule"]
                self.assertEqual(loss["status"], status)
                self.assertIsNone(loss["worst_distance_exact"])
