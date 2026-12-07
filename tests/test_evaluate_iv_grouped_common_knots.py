import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.evaluate_iv_grouped_common_knots import evaluate


def obs(device, process, branch, voltage, current=0.0):
    return dict(device_id=device, process_id=process, branch_id=branch,
                voltage_v=voltage, current_a=current)


def pred(arm, knot, current):
    return dict(arm=arm, current_a=current, **{
        key: knot[key] for key in ("device_id", "branch_id", "voltage_v")
    })


class GroupedCommonKnotsTests(unittest.TestCase):
    def test_hierarchy_equal_process_device_branch_then_knot(self):
        # Per-knot designed absolute transform errors with uneven group sizes:
        # P1/D1: forward mean 3, reverse 1 => 2. D2: 6 => P1=4.
        # P2/D3: 8 => overall 6. The naive global knot mean is 4.8.
        truth = [
            obs("D1", "P1", "fwd", -1), obs("D1", "P1", "fwd", 1),
            obs("D1", "P1", "rev", 1), obs("D2", "P1", "fwd", 1),
            obs("D3", "P2", "fwd", 1),
        ]
        errors = [2, 4, 1, 6, 8]
        rows = [pred("b", row, -0.25*math.sinh(1)) for row in truth]
        rows += [pred("a", row, 0.25*math.sinh(e)) for row, e in zip(truth, errors)]
        r = evaluate(rows, truth, ["b", "a"], 0.25, True)
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(r["scope"], "FULL_ENROLLED_EXACT_KNOTS")
        self.assertAlmostEqual(r["macro_asinh_mae_by_arm"]["a"], 6)
        self.assertAlmostEqual(r["macro_asinh_mae_by_arm"]["b"], 1)
        self.assertAlmostEqual(r["devices"]["D1"]["mae_by_arm"]["a"], 2)
        self.assertAlmostEqual(r["processes"]["P1"]["mae_by_arm"]["a"], 4)
        self.assertEqual(r["coverage"]["enrolled"],
                         {"knots": 5, "branches": 4, "devices": 3, "processes": 2})
        self.assertEqual(r, evaluate(rows[::-1], truth[::-1], ["a", "b"], 0.25, True))

    def test_selective_omission_can_reverse_naive_statement(self):
        # 'selective' is best on the easy knot; unknown on the omitted one.
        # Filling its hard value legitimately reverses its apparent win.
        easy = obs("D1", "P1", "set", 1)
        hard = obs("D2", "P2", "reset", -1)
        complete = [pred("selective", easy, 0), pred("selective", hard, math.sinh(10)),
                    pred("complete", easy, math.sinh(1)), pred("complete", hard, 0)]
        arms = ["selective", "complete"]
        truth = [easy, hard]
        full = evaluate(complete, truth, arms, 1, True)
        self.assertGreater(full["macro_asinh_mae_by_arm"]["selective"],
                           full["macro_asinh_mae_by_arm"]["complete"])
        omitted = [complete[0], *complete[2:]]
        conditional = evaluate(omitted, truth, arms, 1)
        self.assertEqual(conditional["scope"], "COMMON_ONLY_EXACT_KNOTS")
        self.assertEqual(conditional["coverage"]["common"]["processes"], 1)
        self.assertEqual(conditional["coverage"]["enrolled"]["processes"], 2)
        self.assertIsNone(conditional["processes"]["P2"]["mae_by_arm"])
        self.assertIsNone(conditional["devices"]["D2"]["branches"]["reset"]["mae_by_arm"])
        self.assertLess(conditional["macro_asinh_mae_by_arm"]["selective"],
                        conditional["macro_asinh_mae_by_arm"]["complete"])
        strict = evaluate(omitted, truth, arms, 1, True)
        self.assertEqual(strict["status"], "HOLD")
        self.assertEqual(strict["reason"], "INCOMPLETE_ENROLLED_SUPPORT")
        self.assertEqual(strict["scope"], "NONE")
        self.assertIsNone(strict["macro_asinh_mae_by_arm"])
        self.assertIsNone(strict["devices"]["D1"]["branches"]["set"]["mae_by_arm"])
        self.assertEqual(strict["coverage"]["by_arm"]["selective"]["missing_rows"], 1)

    def test_partial_support_keeps_both_losses_on_same_common_knots(self):
        fwd1, fwd2, rev = [obs("A", "P", name, v) for name, v in
                           [("fwd", 0), ("fwd", 1), ("rev", 1)]]
        rows = [pred("a", fwd1, 0), pred("b", fwd1, math.sinh(2)),
                pred("a", fwd2, None), pred("b", fwd2, math.sinh(20)),
                pred("a", rev, math.sinh(4)), pred("b", rev, 0)]
        result = evaluate(rows, [fwd1, fwd2, rev], ["a", "b"], 1)
        self.assertEqual(result["coverage"]["common"]["knots"], 2)
        self.assertEqual(result["coverage"]["common"]["branches"], 2)
        self.assertEqual(result["coverage"]["by_arm"]["a"]["explicit_abstentions"], 1)
        self.assertEqual(result["coverage"]["by_arm"]["a"]["missing_rows"], 0)
        self.assertAlmostEqual(result["macro_asinh_mae_by_arm"]["a"], 2)
        self.assertAlmostEqual(result["macro_asinh_mae_by_arm"]["b"], 1)

    def test_three_arm_intersection_and_no_common(self):
        first, second = obs("A", "P", "set", 1), obs("A", "P", "set", 2)
        rows = [pred("a", first, 0), pred("b", first, 1), pred("c", second, 0)]
        result = evaluate(rows, [first, second], ["a", "b", "c"], 1)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["reason"], "NO_COMMON_KNOTS")
        self.assertEqual(result["coverage"]["common"]["knots"], 0)
        self.assertEqual(result["coverage"]["by_arm"]["c"]["knots"], 1)
        self.assertIsNone(result["macro_asinh_mae_by_arm"])

    def test_positive_negative_and_extreme_asinh(self):
        knot = obs("A", "P", "set", 1, -1e308)
        r = evaluate([pred("a", knot, 1e308), pred("b", knot, -1e308)],
                     [knot], ["a", "b"], 1e-308)
        expected = 2*(616*math.log(10) + math.log(2))
        self.assertAlmostEqual(r["macro_asinh_mae_by_arm"]["a"], expected, places=10)
        self.assertEqual(r["macro_asinh_mae_by_arm"]["b"], 0)

    def test_exact_raw_knot_requires_identical_voltage_and_branch(self):
        knot = obs("A", "P", "set", 1)
        for wrong in (dict(knot, voltage_v=math.nextafter(1., 2.)),
                      dict(knot, branch_id="reset"), dict(knot, device_id="B")):
            with self.subTest(wrong=wrong):
                with self.assertRaisesRegex(ValueError, "outside enrolled measured"):
                    evaluate([pred("a", wrong, 0)], [knot], ["a", "b"], 1)
        zero = obs("A", "P", "set", -0.)
        r = evaluate([pred(arm, dict(zero, voltage_v=0.), 0) for arm in ["a", "b"]],
                     [zero], ["a", "b"], 1, True)
        self.assertEqual(r["status"], "PASS")

    def test_invalid_schema_duplicate_knots_and_cross_process_device(self):
        knot = obs("A", "P", "set", -1)
        p = pred("a", knot, 0)
        samples = [
            ([p, p], [knot], ["a", "b"], 1, "duplicate prediction"),
            ([p], [knot, knot], ["a", "b"], 1, "duplicate measured"),
            ([p], [knot, dict(knot, process_id="Q", voltage_v=0)], ["a", "b"], 1, "multiple processes"),
            ([dict(p, arm="c")], [knot], ["a", "b"], 1, "undeclared arm"),
            ([dict(p, process_id="P")], [knot], ["a", "b"], 1, "expected fields"),
            ([dict(p, device_id=" A")], [knot], ["a", "b"], 1, "identifier"),
            ([p], [knot], ["a", "a"], 1, "duplicate arm"),
            ([p], [dict(knot, current_a=float("nan"))], ["a", "b"], 1, "finite"),
            ([dict(p, voltage_v=True)], [knot], ["a", "b"], 1, "finite"),
            ([dict(p, current_a=float("inf"))], [knot], ["a", "b"], 1, "finite"),
            ([p], [dict(knot, voltage_v=2**54 + 1)], ["a", "b"], 1, "binary64"),
            ([p], [knot], ["a", "b"], 0, "positive"),
        ]
        for rows, truth, arms, scale, message in samples:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    evaluate(rows, truth, arms, scale)
        with self.assertRaisesRegex(ValueError, "boolean"):
            evaluate([p], [knot], ["a", "b"], 1, "false")

    def test_cli_pass_and_hold_exit(self):
        knot = obs("A", "P", "set", -1)
        script = Path(__file__).resolve().parents[1] / "tools/evaluate_iv_grouped_common_knots.py"
        with tempfile.TemporaryDirectory() as tmp:
            document = Path(tmp) / "input.json"
            payload = dict(rows=[pred("a", knot, 0), pred("b", knot, 1)],
                           truth=[knot], arms=["a", "b"], current_scale_a=1,
                           exact_same_support=True)
            document.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run([sys.executable, str(script), str(document)],
                                    check=True, capture_output=True)
            self.assertEqual(json.loads(result.stdout)["status"], "PASS")
            payload["rows"].pop()
            document.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run([sys.executable, str(script), str(document)],
                                    capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)["reason"], "NO_COMMON_KNOTS")
            document.write_text('{"rows":[],"rows":[]}', encoding="utf-8")
            result = subprocess.run([sys.executable, str(script), str(document)],
                                    capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(json.loads(result.stdout)["reason"], "duplicate JSON field")


if __name__ == "__main__":
    unittest.main()
