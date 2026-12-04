from fractions import Fraction
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.plan_zero_error_detector_validation import evaluate, threshold


def cell(**changes):
    return dict(dict(delta="1/80", target_upper="1/50", planned_n=217,
                     qualified_n=217, errors=0, independent=True), **changes)


def plan(*cells, delta="1/20"):
    return dict(family_delta=delta, cells={f"c{i}": v for i, v in enumerate(cells)})


class ZeroErrorValidation(unittest.TestCase):
    def test_four_cell_bonferroni_and_minimality(self):
        r = evaluate(plan(cell(), cell(), cell(), cell()))
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(r["allocated_delta"], "1/20")
        self.assertTrue(all(x["minimum_n"] == 217 for x in r["cells"].values()))
        self.assertGreater(Fraction(49, 50)**216, Fraction(1, 80))
        self.assertLessEqual(Fraction(49, 50)**217, Fraction(1, 80))
        over = evaluate(plan(cell(), cell(), cell(), cell(delta="1/79")))
        self.assertFalse(over["allocation_ok"])
        self.assertEqual(over["status"], "HOLD")

    def test_exact_equality_and_many_small_grids(self):
        self.assertEqual(threshold(Fraction(1, 8), Fraction(1, 2)), 3)
        for i, j in itertools.product(range(1, 10), repeat=2):
            d, u = Fraction(i, 10), Fraction(j, 10)
            exact = next(n for n in range(1, 100) if (1-u)**n <= d)
            self.assertEqual(threshold(d, u), exact)

    def test_sparse_nonzero_unknown_or_incomplete_holds(self):
        short = cell(planned_n=216, qualified_n=216)
        for c, why in [(short, "PLAN_BELOW_MINIMUM"),
                       (cell(errors=1), "NONZERO_ERRORS"),
                       (cell(independent=False), "INDEPENDENCE_NOT_DECLARED"),
                       (cell(independent=None), "INDEPENDENCE_NOT_DECLARED"),
                       (cell(qualified_n=None, errors=None), "ROSTER_INCOMPLETE"),
                       (cell(planned_n=218), "ROSTER_INCOMPLETE"),
                       (cell(target_upper="1/100000000"), "MINIMUM_EXCEEDS_SUPPORTED_ROSTER")]:
            with self.subTest(why=why):
                r = evaluate(plan(c))
                self.assertEqual(r["status"], "HOLD")
                self.assertEqual(r["cells"]["c0"]["reason"], why)

    def test_invalid_roster_or_probability_fails_closed(self):
        for c in [cell(planned_n=False), cell(independent=1), cell(errors=218),
                  cell(qualified_n=218), cell(delta="0"), cell(target_upper=0.02),
                  cell(qualified_n=None, errors=0)]:
            with self.subTest(c=c), self.assertRaises(ValueError):
                evaluate(plan(c))

    def test_cli_sha_and_status(self):
        tool = Path(__file__).resolve().parents[1] / "tools/plan_zero_error_detector_validation.py"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "receipt.json"
            for c, expected in [(cell(), 0), (cell(errors=2), 2)]:
                raw = json.dumps(plan(c)).encode()
                path.write_bytes(raw)
                cmd = [sys.executable, str(tool), str(path), "--expected-plan-sha256"]
                r = subprocess.run(cmd + [sha256(raw).hexdigest()], capture_output=True, text=True)
                self.assertEqual(r.returncode, expected, r.stderr)
                self.assertEqual(json.loads(r.stdout)["plan_sha256"], sha256(raw).hexdigest())
                self.assertEqual(subprocess.run(cmd + ["0"*64], capture_output=True).returncode, 2)
