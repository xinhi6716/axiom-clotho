from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_calibration_reference_support import scenario_quarantine_counterfactual

CLI = Path(__file__).resolve().parents[1] / "tools/audit_calibration_reference_support.py"


class CorrelatedQuarantineTests(unittest.TestCase):
    def test_grouped_cli_keeps_original_report_and_does_not_invent_cross_block_failures(self):
        refs = (b"reference,failure_unit,offset_lower,offset_upper\n"
                b"a1,A,-2,2\na2,A,-2,2\nb,B,0,0\nc,C,-2,2\nd,D,0,0\n")
        scenarios = b"scenario,failure_id\nleft,A\nleft,B\nright,C\nright,D\n"
        with tempfile.TemporaryDirectory() as temp:
            ref, blocks = Path(temp, "refs.csv"), Path(temp, "blocks.csv")
            ref.write_bytes(refs)

            def run(*args, scenario=None, bad_digest=False):
                cmd = [sys.executable, str(CLI), "--references", str(ref),
                       "--references-sha256", sha256(refs).hexdigest(),
                       "--offset-low=-2", "--offset-high=2", "--max-invalid", "3",
                       "--grouped-fault-units", "--probe-offset", "1", "--require-admissible",
                       "--perturbation-radius", "0.5", "--fixed-perturbation-cohort", *args]
                if scenario is not None:
                    blocks.write_bytes(scenario)
                    cmd += ["--quarantine-scenarios", str(blocks), "--quarantine-scenarios-sha256",
                            sha256(scenarios if bad_digest else scenario).hexdigest()]
                return subprocess.run(cmd, capture_output=True, timeout=10)

            original = run()
            perturbed = run(scenario=scenarios)
            self.assertEqual((original.returncode, perturbed.returncode), (0, 0), perturbed.stderr)
            outcome = json.loads(perturbed.stdout)
            alt = outcome.pop("scenario_quarantine_counterfactual")
            self.assertEqual(outcome, json.loads(original.stdout))
            self.assertEqual(alt["offset_support_exact"], [["-2", "2"]])
            self.assertEqual(alt["fixed_cohort_center_support_exact"], [["-3/2", "3/2"]])
            self.assertTrue(alt["probe_fixed_cohort_admissible"])
            self.assertEqual(alt["probe_rejected_scenarios"], [])
            self.assertEqual(alt["scenarios_sha256"], sha256(scenarios).hexdigest())

            combined = b"scenario,failure_id\nother,A\nother,C\n"
            outcome = run(scenario=combined)
            self.assertEqual(outcome.returncode, 0)
            alt = json.loads(outcome.stdout)["scenario_quarantine_counterfactual"]
            self.assertEqual(alt["offset_support_exact"], [["0", "0"]])
            self.assertEqual(alt["probe_rejected_scenarios"], ["other"])
            self.assertFalse(alt["probe_fixed_cohort_admissible"])

            anchored = run("--require-valid", "C", scenario=scenarios)
            self.assertEqual(anchored.returncode, 0)
            alt = json.loads(anchored.stdout)["scenario_quarantine_counterfactual"]
            self.assertEqual(alt["offset_support_exact"], [])
            self.assertEqual(alt["probe_rejected_scenarios"], ["right"])
            for bad in [scenarios + b"left,A\n", scenarios + b"left,a1\n", b"scenario,failure_id\n"]:
                self.assertEqual(run(scenario=bad).returncode, 2)
            self.assertEqual(run(scenario=combined, bad_digest=True).returncode, 2)
            self.assertEqual(run("--quarantine-scenarios", str(blocks)).returncode, 2)

    def test_cli_explains_rotating_cohort_and_hard_failures(self):
        refs = b"reference,offset_lower,offset_upper\nL,-1,0\nR,0,1\nQ,-1,1\n"
        scenarios = b"scenario,failure_id\nblock,Q\n"
        with tempfile.TemporaryDirectory() as temp:
            ref, blocks = Path(temp, "refs.csv"), Path(temp, "blocks.csv")
            ref.write_bytes(refs)
            blocks.write_bytes(scenarios)
            cmd = [sys.executable, str(CLI), "--references", str(ref),
                   "--references-sha256", sha256(refs).hexdigest(),
                   "--offset-low=-1", "--offset-high=1", "--max-invalid", "2",
                   "--probe-offset", "0", "--quarantine-scenarios", str(blocks),
                   "--quarantine-scenarios-sha256", sha256(scenarios).hexdigest()]

            def run(*args):
                out = subprocess.run([*cmd, *args], capture_output=True, timeout=10, check=True)
                witness = json.loads(out.stdout)["scenario_quarantine_counterfactual"]["probe_scenario_witness"]
                return witness["window_exact"], witness["by_scenario"]["block"]

            window, case = run("--perturbation-radius", "1")
            self.assertEqual(window, ["-1", "1"])
            self.assertEqual(case["pointwise_worst_point"], {
                "offset_exact": "-1", "failed_ids": ["Q", "R"], "failure_count": 2,
                "additional_invalid_needed": 0, "admissible": True})
            self.assertEqual(case["fixed_cohort"], {
                "failed_ids": ["L", "Q", "R"], "failure_count": 3,
                "additional_invalid_needed": 1, "admissible": False})
            self.assertEqual(run()[0], ["0", "0"])
            _, case = run("--require-valid", "Q")
            self.assertEqual(case["failed_required_ids_over_window"], ["Q"])
            self.assertIsNone(case["pointwise_worst_point"]["additional_invalid_needed"])
            self.assertFalse(case["pointwise_worst_point"]["admissible"])
            _, case = run("--perturbation-radius", "2")
            self.assertFalse(case["in_hard_domain"])
            self.assertIsNone(case["fixed_cohort"]["additional_invalid_needed"])

    def test_reference_support_against_independent_point_and_open_cell_oracle(self):
        rng = random.Random(2757)
        grid = [Q(i, 2) for i in range(-4, 5)]
        domain = -Q(2), Q(2)
        for _ in range(120):
            units = {str(i): tuple(rng.choices(grid, k=2)) for i in range(rng.randrange(1, 7))}
            keys = list(units)
            anchors = set(rng.sample(keys, rng.randrange(min(len(keys), 2) + 1)))
            budget = rng.randrange(len(keys) + 1)
            scenarios = {str(i): set(rng.sample(keys, rng.randrange(1, len(keys) + 1)))
                         for i in range(rng.randrange(1, 5))}
            radius = rng.choice([Q(0), Q(1, 2), Q(1)])
            report = scenario_quarantine_counterfactual(
                domain, units, budget, anchors, scenarios, "unused", radius=radius)

            def in_support(field, x):
                return any(Q(a) <= x <= Q(b) for a, b in report[field])

            def all_blocks(lo, hi):
                if not domain[0] <= lo <= hi <= domain[1]:
                    return False
                agrees = {k for k, (a, b) in units.items() if a <= lo <= hi <= b}
                return all(anchors <= agrees - gone and len(units) - len(agrees - gone) <= budget
                           for gone in scenarios.values())

            for x in [Q(i, 4) for i in range(-8, 9)]:
                lo, hi = x - radius, x + radius
                marks = sorted({lo, hi, *(t for t in grid if lo < t < hi)})
                points = marks + [(a + b) / 2 for a, b in zip(marks, marks[1:])]
                self.assertEqual(in_support("offset_support_exact", x), all_blocks(x, x))
                self.assertEqual(in_support("pointwise_center_support_exact", x),
                                 all(all_blocks(t, t) for t in points))
                self.assertEqual(in_support("fixed_cohort_center_support_exact", x),
                                 all_blocks(lo, hi))
