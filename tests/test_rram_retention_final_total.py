import importlib.util
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_rram_retention_stage_bounds.py"
spec = importlib.util.spec_from_file_location("audit_final_total", TOOL)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class FinalTotalTests(unittest.TestCase):
    def test_cli_sharp_and_joint_contradiction(self):
        cmd = [sys.executable, str(TOOL), "--attempted", "10", "--ramp-failures", "2",
               "--ramp-unknown", "4", "--later-failures", "1", "--later-unknown", "1",
               "--later-failures-with-unknown-ramp", "1", "--later-clear-with-unknown-ramp", "2",
               "--verified-final-failures", "7"]
        p = subprocess.run(cmd, check=True, text=True, capture_output=True)
        report = json.loads(p.stdout)
        self.assertEqual(report["compatible_ramp_survivors"], {"minimum": 4, "maximum": 7})
        b = report["conditional_on_actual_ramp_survival_bounds"]
        self.assertEqual((Fraction(b["lower_numerator"], b["denominator"]),
                          Fraction(b["upper_numerator"], b["denominator"])),
                         (Fraction(1, 4), Fraction(4, 7)))
        p = subprocess.run(cmd + ["--verified-ramp-survivors", "8"],
                           text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(p.stdout, "")

    def test_independent_finite_completions(self):
        # Three latent states: ramp failure, late failure, or no failure.
        rules = ((0,), (1,), (1, 2), (2,), (0, 1), (0, 2), (0, 1, 2))
        for n in range(1, 6):
            for obs in combinations_with_replacement(range(len(rules)), n):
                completions = tuple(product(*(rules[i] for i in obs)))
                args = (n, obs.count(0), sum(obs.count(i) for i in (4, 5, 6)),
                        obs.count(1), obs.count(2), obs.count(4), obs.count(5))
                for f in range(n + 1):
                    for fixed_s in (None, *range(n + 1)):
                        candidates = [(n - z.count(0), z.count(1)) for z in completions
                                      if z.count(2) == n - f and
                                      (fixed_s is None or n-z.count(0) == fixed_s)]
                        kw = dict(verified_final_failures=f, verified_ramp_survivors=fixed_s)
                        if not candidates:
                            with self.assertRaises(ValueError):
                                audit.identified_bounds(*args, **kw)
                            continue
                        got = audit.identified_bounds(*args, **kw)
                        self.assertEqual(got["attempted_cohort_bounds"],
                                         dict(lower_numerator=f, upper_numerator=f, denominator=n))
                        s = [a for a, _ in candidates]
                        self.assertEqual(got["compatible_ramp_survivors"],
                                         dict(minimum=min(s), maximum=max(s)))
                        probabilities = [Fraction(b, a) for a, b in candidates if a]
                        b = got["conditional_on_actual_ramp_survival_bounds"]
                        if not probabilities:
                            self.assertIsNone(b)
                        else:
                            self.assertEqual((Fraction(b["lower_numerator"], b["denominator"]),
                                              Fraction(b["upper_numerator"], b["denominator"])),
                                             (min(probabilities), max(probabilities)))
                            if not min(s):
                                self.assertEqual(got["conditional_status"],
                                                 "defined_only_in_nonempty_survivor_completions")
