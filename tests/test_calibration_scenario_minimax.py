from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import minimum_scenario_fault_budget

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class ScenarioMinimaxTests(unittest.TestCase):
    def test_cli_separates_post_scenario_recentering_from_advance_commitment(self):
        with tempfile.TemporaryDirectory() as work:
            ref = Path(work, "ref.csv")
            ref.write_bytes(b"reference,offset_lower,offset_upper\nL,-2,-1\nR,1,2\n")
            scenario = Path(work, "scenarios.csv")

            def run(blocks, *args):
                scenario.write_bytes(blocks)
                return subprocess.run([sys.executable, str(CLI), "--references", str(ref),
                    "--references-sha256", sha256(ref.read_bytes()).hexdigest(), "--offset-low=-2",
                    "--offset-high=2", "--max-invalid", "1", "--require-admissible",
                    "--quarantine-scenarios", str(scenario), "--quarantine-scenarios-sha256",
                    sha256(blocks).hexdigest(), "--minimum-scenario-quarantine-fault-budget", *args],
                    capture_output=True, timeout=10)

            def extract(out):
                self.assertEqual(out.returncode, 0, out.stderr)
                alternative = json.loads(out.stdout)["scenario_quarantine_counterfactual"]
                return alternative["minimum_shared_center_fault_budget"]

            left = b"scenario,failure_id\nleft,L\n"
            right = b"right,R\n"
            for blocks, expected in [(left, [["5/4", "7/4"]]),
                                     (b"scenario,failure_id\n" + right, [["-7/4", "-5/4"]])]:
                report = extract(run(blocks, "--perturbation-radius", "0.25"))
                for mode in report.values():
                    self.assertEqual(mode, {"minimum_invalid": 1, "additional_invalid_needed": 0,
                                            "center_support_exact": expected})
            report = extract(run(left + right, "--perturbation-radius", "0.25"))
            for mode in report.values():
                self.assertEqual(mode, {"minimum_invalid": 2, "additional_invalid_needed": 1,
                                         "center_support_exact": [["-7/4", "7/4"]]})
            hard = extract(run(left + right, "--perturbation-radius", "0.25", "--require-valid", "R"))
            self.assertTrue(all(mode["minimum_invalid"] is None for mode in hard.values()))
            self.assertEqual(run(left + right).returncode, 2)

    def test_exact_cell_oracle_including_hard_anchors_and_empty_units(self):
        rng = random.Random(54761)
        grid = [Q(i, 2) for i in range(-4, 5)]
        domain = (Q(-2), Q(2))
        for _ in range(100):
            units = {str(i): tuple(rng.choices(grid, k=2)) for i in range(rng.randrange(1, 7))}
            scenarios = {k: set(rng.sample(list(units), rng.randint(1, len(units)))) for k in ("a", "b")}
            required = tuple(rng.sample(list(units), rng.randrange(2)))
            radius = rng.choice(grid[4:])
            actual = minimum_scenario_fault_budget(domain, units, required, scenarios, radius, 1)
            endpoints = {x for pair in units.values() for x in pair}
            center_edges = sorted(x for x in {domain[0] + radius, domain[1] - radius,
                *(y + sign * radius for y in endpoints for sign in (-1, 1))}
                if domain[0] + radius <= x <= domain[1] - radius)
            self.assertTrue(center_edges)

            def reps(edges):
                return sorted({*edges, *((a + b) / 2 for a, b in zip(edges, edges[1:]))})

            expected = {"pointwise": {}, "fixed_cohort": {}}
            for x in reps(center_edges):
                lo, hi = x - radius, x + radius
                window_edges = sorted({lo, hi, *(p for p in endpoints if lo <= p <= hi)})
                worst = {k: [] for k in expected}
                for members in scenarios.values():
                    def failures(p):
                        return {key for key, (a, b) in units.items() if key in members or not a <= p <= b}
                    per_point = [failures(p) for p in reps(window_edges)]
                    fixed = set().union(*per_point)
                    worst["fixed_cohort"].append(len(fixed) if not fixed.intersection(required) else None)
                    worst["pointwise"].append(max(map(len, per_point))
                        if not fixed.intersection(required) else None)
                for mode, rows in worst.items():
                    expected[mode][x] = None if None in rows else max(rows)
            for mode, centers in expected.items():
                minimum = min((cost for cost in centers.values() if cost is not None), default=None)
                self.assertEqual(actual[mode]["minimum_invalid"], minimum)
                bounds = [(Q(a), Q(b)) for a, b in actual[mode]["center_support_exact"]]
                for x, cost in centers.items():
                    self.assertEqual(any(a <= x <= b for a, b in bounds), cost is not None and cost == minimum)


if __name__ == "__main__":
    unittest.main()
