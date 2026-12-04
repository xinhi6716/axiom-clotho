from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_random_row_group_exposure import evaluate


class SplitExposure(unittest.TestCase):
    def test_independent_enumeration(self):
        for sizes in product(range(1, 4), repeat=3):
            groups = dict(zip("abc", sizes, strict=True))
            rows = [g for g, m in groups.items() for _ in range(m)]
            n = len(rows)
            for k in range(1, n):
                count, any_exposed, total = 0, 0, 0
                for test in combinations(range(n), k):
                    other = {rows[i] for i in set(range(n)) - set(test)}
                    overlap = sum(rows[i] in other for i in test)
                    count += overlap
                    any_exposed += bool(overlap)
                    total += 1
                out = evaluate({"groups": groups, "test_rows": k})
                self.assertEqual(F(out["expected_exposed_test_rows"]), F(count, total))
                self.assertEqual(F(out["expected_exposed_test_fraction"]), F(count, total * k))
                self.assertEqual(F(out["probability_any_exposed_test_row"]), F(any_exposed, total))

    def test_two_whole_groups_are_just_two_subsets(self):
        out = evaluate({"groups": {"A": 2, "B": 2}, "test_rows": 2})
        self.assertEqual(out["no_exposure_test_subsets"], "2")
        self.assertEqual(out["probability_any_exposed_test_row"], "2/3")
        self.assertEqual(out["groups"]["A"]["conditional_exposure_given_test"], "2/3")
        self.assertEqual(out["groups"]["A"]["expected_exposed_test_rows"], "2/3")

    def test_nominal_30_times_5_example(self):
        out = evaluate({"groups": {f"d{i}": 5 for i in range(30)}, "test_rows": 30})
        self.assertEqual(F(out["expected_exposed_test_fraction"]),
                         1 - F(math.comb(29, 4), math.comb(149, 4)))
        self.assertEqual(int(out["no_exposure_test_subsets"]), math.comb(30, 6))

    def test_bounds_and_bad_types(self):
        for groups, k in [({}, 1), ({"x": True}, 1), ({"x": "3"}, 1),
                          ({"unresolved": 2}, 1), ({"x": 4097}, 1),
                          ({"x": 3000, "y": 2000}, 1), ({"x": 2}, 2), ({"x": 2}, False)]:
            with self.subTest(groups=groups, k=k), self.assertRaises(ValueError):
                evaluate({"groups": groups, "test_rows": k})

    def test_cli_pin(self):
        tool = Path(__file__).resolve().parents[1] / "tools/audit_random_row_group_exposure.py"
        raw = b'{"groups":{"d1":2,"d2":1},"test_rows":1}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_bytes(raw)
            cmd = [sys.executable, str(tool), str(path), "--expected-plan-sha256"]
            result = subprocess.run(cmd + [sha256(raw).hexdigest()], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["probability_any_exposed_test_row"], "2/3")
            self.assertNotEqual(subprocess.run(cmd + ["0" * 64], capture_output=True).returncode, 0)
