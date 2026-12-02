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

from tools.audit_calibration_reference_support import (
    fixed_cohort_centers, minimum_fixed_cohort_budget, minimum_pointwise_budget,
    reference_support, robust_quarantine_centers, widest_fixed_cohort_window, worst_point_witness,
)

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class CalibrationReferenceSupportTests(unittest.TestCase):
    def test_quarantine_preserves_budget_denominator_and_actual_gate(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"a1,A,-2,2\na2,A,-1,2\nb,B,-2,0\nc,C,0,2\n")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "refs.csv"
            p.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(p), "--references-sha256",
                   sha256(raw).hexdigest(), "--offset-low=-2", "--offset-high=2",
                   "--grouped-fault-units", "--max-invalid", "1", "--require-admissible",
                   "--probe-offset", "1", "--perturbation-radius", "0.5", "--fixed-perturbation-cohort"]
            def call(*args):
                return subprocess.run([*cmd, *args], capture_output=True, timeout=10)
            baseline = call()
            mutated = call("--quarantine-id", "A")
            self.assertEqual((baseline.returncode, mutated.returncode), (0, 0))
            report = json.loads(mutated.stdout)
            q = report.pop("quarantine_counterfactual")
            self.assertEqual(report, json.loads(baseline.stdout))
            # Removing A from both numerator and denominator would pass at 1.
            self.assertEqual(q["offset_support_exact"], [["0", "0"]])
            self.assertFalse(q["probe_admissible"])
            self.assertFalse(q["probe_fixed_cohort_admissible"])
            self.assertEqual(q["pointwise_center_support_exact"], [])
            self.assertEqual(q["fixed_cohort_center_support_exact"], [])
            self.assertEqual(call("--quarantine-id", "a1").returncode, 2)
            required = call("--quarantine-id", "A", "--require-valid", "A")
            self.assertEqual(required.returncode, 0)
            q = json.loads(required.stdout)["quarantine_counterfactual"]
            self.assertTrue(q["mandatory_anchor_quarantined"])
            self.assertEqual(q["offset_support_exact"], [])

    def test_robust_quarantine_cli_retains_original_gate_and_denominator(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"a1,A,-2,2\na2,A,-2,2\nb,B,-2,0\nc,C,0,2\n")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "refs.csv"
            p.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(p), "--references-sha256",
                   sha256(raw).hexdigest(), "--offset-low=-2", "--offset-high=2",
                   "--grouped-fault-units", "--max-invalid", "1", "--require-admissible",
                   "--probe-offset", "1", "--perturbation-radius", "0.5", "--fixed-perturbation-cohort"]

            def run(*args):
                return subprocess.run([*cmd, *args], capture_output=True, timeout=10)

            candidates = ("--quarantine-set-id", "B", "--quarantine-set-id", "C")
            original = run()
            both = run(*candidates, "--quarantine-set-count", "1")
            self.assertEqual((original.returncode, both.returncode), (0, 0))
            report = json.loads(both.stdout)
            alt = report.pop("robust_quarantine_counterfactual")
            self.assertEqual(report, json.loads(original.stdout))
            self.assertEqual(alt["candidate_ids"], ["B", "C"])
            self.assertEqual(alt["offset_support_exact"], [["0", "0"]])
            self.assertEqual(alt["fixed_cohort_center_support_exact"], [])
            self.assertFalse(alt["probe_admissible"])
            zero = run(*candidates, "--quarantine-set-count", "0")
            self.assertEqual(json.loads(zero.stdout)["robust_quarantine_counterfactual"]["offset_support_exact"],
                             report["offset_support_exact"])
            anchors = run("--quarantine-set-id", "A", "--quarantine-set-count", "1", "--require-valid", "A")
            self.assertEqual(json.loads(anchors.stdout)["robust_quarantine_counterfactual"]["offset_support_exact"], [])
            for bad in [candidates, ("--quarantine-set-count", "1"),
                        (*candidates, "--quarantine-set-count", "3"),
                        (*candidates, "--quarantine-set-id", "C", "--quarantine-set-count", "1"),
                        ("--quarantine-set-id", "a1", "--quarantine-set-count", "1")]:
                self.assertEqual(run(*bad).returncode, 2)

    def test_robust_quarantine_against_exhaustive_drop_sets(self):
        rng = random.Random(4321)
        grid = [Q(i, 2) for i in range(-4, 5)]
        for _ in range(200):
            units = {str(i): tuple(rng.choices(grid, k=2)) for i in range(rng.randrange(1, 7))}
            keys = list(units)
            candidates = set(rng.sample(keys, rng.randrange(len(keys)+1)))
            anchors = set(rng.sample(keys, rng.randrange(3))) if len(keys) >= 2 else set()
            k = rng.randrange(len(candidates)+1)
            budget = rng.randrange(len(keys)+1)
            domain = min(grid), max(grid)
            radius = rng.choice([Q(0), Q(1,2), Q(1)])
            actual = robust_quarantine_centers(domain, units, budget, anchors, candidates, k, radius)
            scenarios = [set(g) for j in range(k+1) for g in combinations(candidates, j)]
            for x in [Q(i,4) for i in range(-8,9)]:
                lo, hi = x-radius, x+radius
                agrees = {key for key, (a,b) in units.items() if a <= lo <= hi <= b}
                expected = domain[0] <= lo <= hi <= domain[1] and all(
                    anchors <= agrees-gone and len(keys)-len(agrees-gone) <= budget for gone in scenarios)
                self.assertEqual(any(a <= x <= b for a,b in actual), expected)

    def test_neighborhood_witness_reports_open_gap_and_permanent_group_failure(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"l,L,-2,-1\nr,R,1,2\nw,W,-2,2\n"
               b"q1,Q,-2,-1\nq2,Q,1,2\n")
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "refs.csv"
            p.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(p), "--references-sha256",
                   sha256(raw).hexdigest(), "--offset-low", "-2", "--offset-high", "2",
                   "--grouped-fault-units", "--max-invalid", "2", "--require-admissible"]
            def run(*args):
                return subprocess.run([*cmd, *args], capture_output=True, timeout=10)
            args = ["--probe-offset", "0", "--perturbation-radius", "2"]
            absent = run(*args)
            with_witness = run(*args, "--explain-probe-neighborhood")
            self.assertEqual((absent.returncode, with_witness.returncode), (1, 1))
            value = json.loads(with_witness.stdout)
            self.assertEqual(value["perturbation_neighborhood"].pop("probe_pointwise_witness"), {
                "in_hard_domain": True, "failed_required_ids": [], "worst_point": {
                    "offset_exact": "0", "failed_ids": ["L", "Q", "R"],
                    "failure_count": 3, "exceeds_budget": True}})
            self.assertEqual(value, json.loads(absent.stdout))
            outside = run("--probe-offset", "1", "--perturbation-radius", "2",
                          "--explain-probe-neighborhood", "--require-valid", "L")
            self.assertEqual(outside.returncode, 1)
            self.assertEqual(json.loads(outside.stdout)["perturbation_neighborhood"]["probe_pointwise_witness"],
                             {"in_hard_domain": False, "failed_required_ids": ["L"], "worst_point": None})
            self.assertEqual(run("--explain-probe-neighborhood").returncode, 2)

    def test_worst_witness_against_independent_rational_partition(self):
        r = random.Random(721)
        grid = [Q(i, 3) for i in range(-8, 9)]
        for _ in range(300):
            lo, hi = sorted(r.choices(grid, k=2))
            units = {str(i): tuple(r.choices(grid, k=2)) for i in range(r.randrange(1, 18))}
            offsets = sorted({lo, hi, *(x for pair in units.values() for x in pair if lo <= x <= hi)})
            points = sorted([*offsets, *((a+b)/2 for a, b in zip(offsets, offsets[1:]))])
            probes = [(x, sorted(k for k, (a,b) in units.items() if x < a or x > b)) for x in points]
            witness, failed = worst_point_witness((lo, hi), units)
            self.assertTrue(lo <= witness <= hi)
            self.assertEqual(failed, sorted(k for k, (a, b) in units.items() if not a <= witness <= b))
            self.assertEqual(len(failed), max(len(ids) for _, ids in probes))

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

    def test_fixed_cohort_cli_rejects_pointwise_stitching(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"l1,L,-2,0\nl2,L,-1,0\nr1,R,0,1\nw1,W,-1,1\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refs.csv"
            path.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(path),
                   "--references-sha256", sha256(raw).hexdigest(),
                   "--grouped-fault-units", "--offset-low", "-1", "--offset-high", "1",
                   "--max-invalid", "1", "--probe-offset", "0",
                   "--fixed-perturbation-cohort"]
            no_radius = subprocess.run(cmd, capture_output=True, check=False, timeout=10)
            self.assertEqual((no_radius.returncode, no_radius.stdout), (2, b""))
            self.assertIn(b"requires a perturbation radius", no_radius.stderr)
            out = subprocess.check_output([*cmd, "--perturbation-radius", "1",
                                           "--require-valid", "W"], timeout=10)
            neighborhood = json.loads(out)["perturbation_neighborhood"]
            self.assertEqual(neighborhood["center_support_exact"], [["0", "0"]])
            self.assertTrue(neighborhood["probe_neighborhood_admissible"])
            self.assertEqual(neighborhood["fixed_cohort_center_support_exact"], [])
            self.assertFalse(neighborhood["probe_fixed_cohort_admissible"])
            self.assertEqual(neighborhood["probe_fixed_cohort_failed_ids"], ["L", "R"])
            zero = json.loads(subprocess.check_output([*cmd, "--perturbation-radius", "0",
                                                       "--require-valid", "L"], timeout=10))
            self.assertEqual(zero["perturbation_neighborhood"]["fixed_cohort_center_support_exact"],
                             [["-1", "0"]])

    def test_fixed_cohort_exact_against_brute_subsets(self):
        rng = random.Random(2026120215)
        checks = 0
        for _ in range(500):
            domain = tuple(sorted(Q(rng.randint(-8, 8), 2) for _ in range(2)))
            units = {str(i): tuple(Q(rng.randint(-8, 8), 2) for _ in range(2))
                     for i in range(rng.randint(1, 6))}
            radius = Q(rng.randrange(5), 4)
            budget = rng.randrange(len(units) + 1)
            anchors = tuple(u for u in units if rng.randrange(4) == 0)
            support = fixed_cohort_centers(domain, units, budget, radius, anchors)
            self.assertTrue(all(b < c for (_, b), (c, _) in zip(support, support[1:])))
            choices = list(combinations(units, len(units) - budget))
            for x in (Q(t, 8) for t in range(-36, 37)):
                a, b = x - radius, x + radius
                expected = (domain[0] <= a <= b <= domain[1] and
                            any(all(units[u][0] <= a <= b <= units[u][1]
                                    for u in set(cohort) | set(anchors)) for cohort in choices))
                self.assertEqual(any(lo <= x <= hi for lo, hi in support), expected)
                checks += 1
        self.assertEqual(checks, 36500)

    def test_minimum_budget_cli_preserves_gate_and_anchors(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"l,L,-1,0\nr,R,0,1\nw,W,-1,1\nx,X,-1,-1\ny,X,1,1\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refs.csv"
            path.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(path),
                   "--references-sha256", sha256(raw).hexdigest(),
                   "--offset-low", "-1", "--offset-high", "1", "--max-invalid", "2",
                   "--grouped-fault-units", "--minimum-fixed-cohort-fault-budget"]
            def run(*args):
                return subprocess.run([*cmd, *args], capture_output=True, timeout=10)
            bad = run()
            self.assertEqual((bad.returncode, bad.stdout), (2, b""))
            rejected = run("--perturbation-radius", "1", "--probe-offset", "0",
                           "--fixed-perturbation-cohort", "--require-admissible")
            self.assertEqual(rejected.returncode, 1, rejected.stderr)
            diag = json.loads(rejected.stdout)["perturbation_neighborhood"]["minimum_fixed_cohort_fault_budget"]
            self.assertEqual(diag, {"minimum_invalid": 3, "additional_invalid_needed": 1,
                                    "center_support_exact": [["0", "0"]], "probe_minimum_invalid": 3,
                                    "probe_additional_invalid_needed": 1})
            anchored = run("--perturbation-radius", "1", "--probe-offset", "0", "--require-valid", "L")
            a = json.loads(anchored.stdout)["perturbation_neighborhood"]["minimum_fixed_cohort_fault_budget"]
            self.assertIsNone(a["minimum_invalid"])
            self.assertIsNone(a["probe_minimum_invalid"])
            self.assertEqual(a["center_support_exact"], [])
            local = run("--perturbation-radius", "0.5", "--probe-offset", "0")
            b = json.loads(local.stdout)["perturbation_neighborhood"]["minimum_fixed_cohort_fault_budget"]
            self.assertEqual(b["minimum_invalid"], 2)
            self.assertEqual(b["probe_minimum_invalid"], 3)
            self.assertEqual(b["center_support_exact"], [["-1/2", "-1/2"], ["1/2", "1/2"]])

    def test_minimum_budget_against_exact_partition(self):
        rng = random.Random(2026120217)
        for _ in range(300):
            domain = (-Q(2), Q(2))
            units = {str(i): (Q(rng.randint(-4, 4), 2), Q(rng.randint(-4, 4), 2))
                     for i in range(rng.randint(1, 7))}
            anchors = tuple(k for k in units if rng.randrange(5) == 0)
            radius = Q(rng.randrange(11), 4)
            def faults(x):
                if not domain[0] <= x - radius <= x + radius <= domain[1]:
                    return None
                failed = {k for k, (a, b) in units.items() if not a <= x - radius <= x + radius <= b}
                return None if failed.intersection(anchors) else len(failed)
            # All breakpoints are quarter-grid; include all and the midpoint of every cell.
            points = [(Q(i, 8), faults(Q(i, 8))) for i in range(-16, 17)]
            expected = min((f for _, f in points if f is not None), default=None)
            minimum, support = minimum_fixed_cohort_budget(domain, units, radius, anchors)
            self.assertEqual(minimum, expected)
            for x, failed in points:
                self.assertEqual(any(a <= x <= b for a, b in support),
                                 failed is not None and failed == expected)

    def test_minimum_pointwise_budget_reports_rotation_without_waiving_gate(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"l,L,-1,0\nr,R,0,1\nx,X,-1,-1\ny,X,1,1\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refs.csv"
            path.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(path),
                   "--references-sha256", sha256(raw).hexdigest(),
                   "--offset-low", "-1", "--offset-high", "1", "--max-invalid", "2",
                   "--grouped-fault-units", "--minimum-pointwise-fault-budget",
                   "--minimum-fixed-cohort-fault-budget"]

            def run(*args):
                return subprocess.run([*cmd, *args], capture_output=True, timeout=10)

            incomplete = run()
            self.assertEqual((incomplete.returncode, incomplete.stdout), (2, b""))
            common = ("--perturbation-radius", "1", "--probe-offset", "0", "--require-admissible")
            passed = run(*common)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            n = json.loads(passed.stdout)["perturbation_neighborhood"]
            self.assertEqual(n["minimum_pointwise_fault_budget"], {
                "minimum_invalid": 2, "additional_invalid_needed": 0,
                "center_support_exact": [["0", "0"]], "probe_minimum_invalid": 2,
                "probe_additional_invalid_needed": 0,
            })
            self.assertEqual(n["minimum_fixed_cohort_fault_budget"]["minimum_invalid"], 3)
            rejected = run(*common, "--fixed-perturbation-cohort")
            self.assertEqual(rejected.returncode, 1, rejected.stderr)
            anchored = run(*common, "--require-valid", "L")
            self.assertEqual(anchored.returncode, 1, anchored.stderr)
            b = json.loads(anchored.stdout)["perturbation_neighborhood"]["minimum_pointwise_fault_budget"]
            self.assertIsNone(b["minimum_invalid"])
            self.assertIsNone(b["probe_minimum_invalid"])
            outside = run("--perturbation-radius", "1", "--probe-offset", "1")
            o = json.loads(outside.stdout)["perturbation_neighborhood"]["minimum_pointwise_fault_budget"]
            self.assertEqual(o["minimum_invalid"], 2)
            self.assertIsNone(o["probe_minimum_invalid"])

    def test_minimum_pointwise_budget_against_exact_partition(self):
        rng = random.Random(2026120218)
        for _ in range(250):
            domain = (-Q(2), Q(2))
            units = {str(i): (Q(rng.randint(-4, 4), 2), Q(rng.randint(-4, 4), 2))
                     for i in range(rng.randint(1, 7))}
            anchors = tuple(k for k in units if rng.randrange(5) == 0)
            radius = Q(rng.randrange(11), 4)

            def faults(center):
                a, b = center - radius, center + radius
                if not domain[0] <= a <= b <= domain[1]:
                    return None
                if any(not units[k][0] <= a <= b <= units[k][1] for k in anchors):
                    return None
                knots = sorted({a, b} | {p for pair in units.values() for p in pair if a <= p <= b})
                points = knots + [(x + y) / 2 for x, y in zip(knots, knots[1:])]
                return max(sum(not x <= t <= y for x, y in units.values()) for t in points)

            centers = [Q(i, 8) for i in range(-16, 17)]
            evaluated = [(c, faults(c)) for c in centers]
            expected = min((f for _, f in evaluated if f is not None), default=None)
            minimum, support = minimum_pointwise_budget(domain, units, radius, anchors)
            self.assertEqual(minimum, expected)
            for c, failed in evaluated:
                self.assertEqual(any(a <= c <= b for a, b in support),
                                 failed is not None and failed == expected)

    def test_require_admissible_exit_codes_keep_exact_report(self):
        raw = b"reference,offset_lower,offset_upper\nL,-1,0\nR,0,1\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refs.csv"
            path.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(path),
                   "--references-sha256", sha256(raw).hexdigest(),
                   "--offset-low", "-2", "--offset-high", "2"]
            cases = [
                (("--max-invalid", "0"), 0),
                (("--max-invalid", "0", "--require-valid", "L", "--probe-offset", "1"), 1),
                (("--max-invalid", "0", "--perturbation-radius", "0.1"), 1),
                (("--max-invalid", "1", "--perturbation-radius", "1", "--probe-offset", "0"), 0),
                (("--max-invalid", "1", "--perturbation-radius", "0.1", "--probe-offset", "1"), 1),
                (("--max-invalid", "1", "--perturbation-radius", "1",
                  "--fixed-perturbation-cohort"), 1),
                (("--max-invalid", "2", "--perturbation-radius", "1",
                  "--fixed-perturbation-cohort", "--probe-offset", "0"), 0),
                (("--max-invalid", "2", "--require-valid", "unknown"), 2),
            ]
            for args, expected in cases:
                with self.subTest(args=args):
                    standard = subprocess.run([*cmd, *args], capture_output=True, timeout=10)
                    gated = subprocess.run([*cmd, *args, "--require-admissible"],
                                           capture_output=True, timeout=10)
                    self.assertEqual(gated.returncode, expected, gated.stderr)
                    self.assertEqual(gated.stdout, standard.stdout)
                    self.assertEqual(standard.returncode, 2 if expected == 2 else 0)
                    if expected != 2:
                        self.assertIn("offset_support_exact", json.loads(gated.stdout))

    def test_maximum_perturbation_radius_real_cli(self):
        raw = (b"reference,failure_unit,offset_lower,offset_upper\n"
               b"l1,L,-2,0\nl2,L,-1,0\nr,R,0,1\nw,W,-1,1\nc1,C,-3,-2\nc2,C,2,3\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "refs.csv"
            path.write_bytes(raw)
            cmd = [sys.executable, str(CLI), "--references", str(path),
                   "--references-sha256", sha256(raw).hexdigest(),
                   "--grouped-fault-units", "--offset-low", "-1", "--offset-high", "1"]
            def run(budget, *options):
                return json.loads(subprocess.check_output(
                    [*cmd, "--max-invalid", str(budget), *options], timeout=10))
            standard = run(2)
            report = run(2, "--maximum-perturbation-radius")
            result = report.pop("maximum_perturbation_radius")
            self.assertEqual(report, standard)
            self.assertEqual(result["pointwise"], dict(window_exact=["-1", "1"],
                                                       center_exact="0", radius_exact="1"))
            self.assertEqual(result["fixed_cohort"], dict(window_exact=["-1", "0"],
                center_exact="-1/2", radius_exact="1/2", covering_ids=["L", "W"]))
            impossible = run(2, "--maximum-perturbation-radius", "--require-valid", "C")
            self.assertEqual(impossible["maximum_perturbation_radius"],
                             dict(pointwise=None, fixed_cohort=None))
            singleton = run(1, "--maximum-perturbation-radius")
            self.assertEqual(singleton["maximum_perturbation_radius"]["fixed_cohort"],
                             dict(window_exact=["0", "0"], center_exact="0", radius_exact="0",
                                  covering_ids=["L", "R", "W"]))

    def test_widest_fixed_window_against_brute_exact_cohorts(self):
        rng = random.Random(2026120216)
        for _ in range(1800):
            def point():
                return Q(rng.randint(-10, 10), rng.randint(1, 7))
            domain = tuple(sorted((point(), point())))
            units = {str(i): (point(), point()) for i in range(rng.randrange(1, 10))}
            budget = rng.randrange(len(units) + 1)
            anchors = tuple(u for u in units if rng.randrange(4) == 0)
            possible = set()
            for cohort in combinations(units, len(units) - budget):
                intervals = (domain,) + tuple(units[u] for u in set(cohort) | set(anchors))
                lo, hi = max(a for a, _ in intervals), min(b for _, b in intervals)
                if lo <= hi:
                    possible.add((lo, hi))
            expected = min(possible, key=lambda w: (w[0] - w[1], w[0]), default=None)
            self.assertEqual(widest_fixed_cohort_window(domain, units, budget, anchors), expected)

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
