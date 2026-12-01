from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
ORIGINAL_SYS_PATH = sys.path[:]
try:
    sys.path.insert(0, str(TOOLS))
    from preflight_rram_recipe_support import summarize
finally:
    sys.path[:] = ORIGINAL_SYS_PATH


def cli(fit, evaluation, *options):
    with TemporaryDirectory() as root:
        a, b = (Path(root) / f"{name}.csv" for name in ("fit", "eval"))
        a.write_bytes(fit)
        b.write_bytes(evaluation)
        return subprocess.run(
            [sys.executable, str(TOOLS / "preflight_rram_recipe_support.py"),
             "--fit-roster", str(a), "--evaluation-roster", str(b),
             "--axes", "power", "anneal", *options],
            capture_output=True, text=True, check=False,
        )


class JointRecipeSupport(unittest.TestCase):
    def test_exact_tokens_and_complete_evaluation_denominators(self):
        fit = b"unit,power,anneal\na,40,100\nb,40,100\nc,60,200\nd,60,200\ne,60,100\n"
        eval_ = (b"unit,power,anneal\nX,40,200\nY,40,200\nZ,40,100\nW,40,300\n"
                 b"V,40,100.0\nM,60,100\n")
        check = cli(fit, eval_, "--minimum-fit-units", "2")
        self.assertEqual(check.returncode, 0, check.stderr)
        report = json.loads(check.stdout)
        self.assertEqual(report["attempted_evaluation_units"], 6)
        self.assertEqual(report["attempted_evaluation_distinct_recipes"], 5)
        self.assertEqual(report["evaluation_units_by_status"],
                         dict(joint_supported=1, marginal_only=3, marginal_unsupported=2))
        self.assertEqual(report["evaluation_distinct_recipes_by_status"],
                         dict(joint_supported=1, marginal_only=2, marginal_unsupported=2))
        self.assertEqual(report["evaluation_distinct_recipes_by_joint_fit_unit_count"],
                         {"0": 3, "1": 1, "2": 1})
        self.assertEqual(report["evaluation_units_below_marginal_minimum_by_axis"],
                         {"power": 0, "anneal": 2})
        self.assertFalse(report["physical_genealogy_verified"])
        self.assertNotIn("100.0", check.stdout)
        self.assertNotIn('"X"', check.stdout)
        self.assertEqual(report["roster_sha256"], dict(
            fit=sha256(fit).hexdigest(), evaluation=sha256(eval_).hexdigest()))
        strict = cli(fit, eval_, "--minimum-fit-units", "2", "--require-joint-support")
        self.assertEqual(strict.returncode, 1, strict.stderr)
        self.assertEqual(strict.stdout, check.stdout)
        pass_ = cli(fit, b"unit,power,anneal\nX,40,100\n",
                    "--minimum-fit-units", "2", "--require-joint-support")
        self.assertEqual(pass_.returncode, 0, pass_.stderr)
        self.assertTrue(json.loads(pass_.stdout)["all_attempted_evaluation_units_joint_supported"])

    def test_invalid_manifests_fail_without_receipt(self):
        head = b"unit,power,anneal\n"
        fit = head + b"a,40,100\n"
        wrong = [
            head, head + b"a,50,100\n", head + b"b,40,100\nb,40,100\n",
            head + b"b,unknown,100\n", head + b"b,40,\n", head + b"b,40,100,3\n",
            head + b'"b,40,100\n', head + b"b,\xff,100\n",
            b"unit,anneal,power\nb,100,40\n",
            b"unit,power,anneal,current\nb,40,100,2\n",
        ]
        for roster in wrong:
            with self.subTest(roster=roster):
                check = cli(fit, roster)
                self.assertEqual(check.returncode, 2, check.stderr)
                self.assertEqual(check.stdout, "")
        for options in [("--minimum-fit-units", "0"), ("--minimum-fit-units", "100001"),
                        ("--minimum-fit-units", "1.0")]:
            with self.subTest(options=options):
                check = cli(fit, head + b"b,40,100\n", *options)
                self.assertEqual(check.returncode, 2, check.stderr)
                self.assertEqual(check.stdout, "")

    def test_against_independent_roster_scan(self):
        rng = random.Random(78)
        for _ in range(1800):
            axes = tuple("abcd"[:rng.randint(2, 4)])
            def recipe():
                return tuple(rng.choice(("10", "20", "20.0", "30")) for _ in axes)
            fit = {f"fit-{i}": recipe() for i in range(rng.randint(1, 20))}
            evaluation = {f"eval-{i}": recipe() for i in range(rng.randint(1, 20))}
            minimum = rng.randint(1, 6)
            report = summarize(fit, evaluation, axes, minimum)
            expected = dict.fromkeys(("joint_supported", "marginal_only", "marginal_unsupported"), 0)
            distinct = expected.copy()
            axis_expected = dict.fromkeys(axes, 0)
            histogram = Counter()
            submitted = set()
            for q in evaluation.values():
                exact = sum(r == q for r in fit.values())
                per_axis = [sum(row[i] == v for row in fit.values()) for i, v in enumerate(q)]
                if exact >= minimum:
                    status = "joint_supported"
                elif min(per_axis) >= minimum:
                    status = "marginal_only"
                else:
                    status = "marginal_unsupported"
                expected[status] += 1
                for axis, count in zip(axes, per_axis):
                    axis_expected[axis] += count < minimum
                if q not in submitted:
                    distinct[status] += 1
                    histogram[exact] += 1
                    submitted.add(q)
            self.assertEqual(report["evaluation_units_by_status"], expected)
            self.assertEqual(report["evaluation_distinct_recipes_by_status"], distinct)
            self.assertEqual(report["evaluation_units_below_marginal_minimum_by_axis"], axis_expected)
            self.assertEqual(report["evaluation_distinct_recipes_by_joint_fit_unit_count"], histogram)


if __name__ == "__main__":
    unittest.main()
