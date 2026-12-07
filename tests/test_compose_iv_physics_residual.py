import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.compose_iv_physics_residual import apply, compose


PLAN = {"current_scale_a": 1e-6, "shrinkage": .5, "cap_asinh": .5}


def row(device, voltage, **fields):
    return {"device_id": device, "branch_id": "up", "voltage_v": voltage, **fields}


class ComposePhysicsResidual(unittest.TestCase):
    def test_clipped_signed_residual_and_scaled_bounds(self):
        for sign in (-1, 1):
            baseline = sign * 2e-6
            result = apply(baseline, sign * 20, True, **PLAN)
            expected = PLAN["current_scale_a"] * math.sinh(math.asinh(sign * 2) + sign * .25)
            self.assertEqual(result["state"], "APPLIED")
            self.assertAlmostEqual(result["current_a"] / expected, 1.0, places=14)
            self.assertEqual(result["correction_bound_asinh"], .25)
            self.assertLessEqual(abs(result["realized_correction_asinh"]), .25)

    def test_missing_and_rollbacks_preserve_original_baseline(self):
        for truth, residual, gate, weight, expected in [
            (None, 3, True, 1, "BASELINE_ABSENT"),
            (-0.0, 5, False, 1, "GATE_ROLLBACK"),
            (-0.0, 5, True, 0, "ZERO_SHRINKAGE"),
            (-0.0, None, True, 1, "RESIDUAL_ABSENT"),
            (-0.0, 0.0, True, 1, "ZERO_CORRECTION"),
            (2, 5, False, 1, "GATE_ROLLBACK"),
        ]:
            result = apply(truth, residual, gate, 1e-300, weight, .25)
            self.assertEqual(result["state"], expected)
            self.assertIs(result["current_a"], truth)
            self.assertEqual(result["realized_correction_asinh"], 0)
            self.assertEqual(result["correction_bound_asinh"], 0)
        self.assertEqual(math.copysign(1, apply(-0.0, 1, False, 1, 1, 1)["current_a"]), -1)

    def test_extreme_finite_transform_and_unrepresentable_candidate(self):
        huge = apply(1e308, -1, True, 1e-300, 1, 1)
        self.assertEqual(huge["state"], "APPLIED")
        self.assertAlmostEqual(huge["current_a"] / (1e308 / math.e), 1.0, places=11)
        signed = apply(-1e308, 1, True, 1e-300, 1, 1)
        self.assertEqual(signed["current_a"], -huge["current_a"])
        overflow = apply(1e308, 1, True, 1e-300, 1, 1)
        self.assertEqual(overflow["state"], "NUMERIC_ROLLBACK")
        self.assertEqual(overflow["current_a"], 1e308)
        rounded_away = apply(1e308, -1e-90, True, 1e-300, 1, 1)
        self.assertEqual(rounded_away["state"], "NUMERIC_ROLLBACK")
        extreme = apply(0, 800, True, 1e-300, 1, 800)
        self.assertEqual(extreme["state"], "APPLIED")
        self.assertAlmostEqual(extreme["current_a"] / math.exp(800 + math.log(5e-301)),
                               1.0, places=11)
        underflow = apply(-0.0, .01, True, 5e-324, 1, .01)
        self.assertEqual(underflow["state"], "NUMERIC_ROLLBACK")
        self.assertEqual(math.copysign(1, underflow["current_a"]), -1)

    def test_random_nominal_effect_is_bounded_on_same_score_coordinate(self):
        rng = random.Random(7081)
        count = 0
        for _ in range(2_000):
            scale = 10 ** rng.uniform(-200, 200)
            origin = rng.uniform(-30, 30)
            baseline = scale * math.sinh(origin)
            delta = rng.uniform(-5, 5)
            weight, cap = rng.random(), 2.0 * rng.random()
            result = apply(baseline, delta, True, scale, weight, cap)
            if result["state"] != "APPLIED":
                self.assertEqual(result["current_a"], baseline)
                continue
            count += 1
            target = math.asinh(result["current_a"] / scale)
            target_before = math.asinh(baseline / scale)
            self.assertLessEqual(abs(target - target_before), weight * cap)
            correction = weight * max(-cap, min(cap, delta))
            self.assertAlmostEqual(target - target_before, correction, places=12)
            observed = rng.uniform(-100, 100)
            self.assertLessEqual(abs(target - observed) - abs(target_before - observed),
                                 weight * cap + 2e-14)
        # Fail if rounding fallback becomes the common path on ordinary data.
        self.assertGreater(count, 1450)

    def test_exact_join_and_schema_reject_even_when_not_eligible(self):
        base = [row("A", -0.0, current_a=-0.0), row("A", 1, current_a=2e-6)]
        res = [row("A", 1.0, residual_asinh=1.0), row("A", 0, residual_asinh=1.0)]
        gates = [row("A", 1, eligible=True), row("A", -0.0, eligible=False)]
        result = compose(PLAN, base, res, gates)
        self.assertEqual(result[0]["state"], "GATE_ROLLBACK")
        self.assertEqual(result[1]["state"], "APPLIED")
        self.assertEqual([x["voltage_v"] for x in result], [-0.0, 1])
        self.assertEqual(math.copysign(1, result[0]["voltage_v"]), -1)
        for invalid in (res[:1], [res[1], res[1]], [res[0], {**res[1], "voltage_v": 2e-9}],
                        [res[0], {**res[1], "residual_asinh": math.nan}],
                        [res[0], {**res[1], "true_current_a": 0}]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compose(PLAN, base, invalid, gates)
        with self.assertRaisesRegex(ValueError, "boolean"):
            apply(0, None, 0, **PLAN)
        with self.assertRaises(ValueError):
            apply(None, 0, False, 1, True, 1)
        with self.assertRaises(ValueError):
            apply(2**54 + 1, 0, False, **PLAN)

    def test_cli_hashes_joined_inputs_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "-m", "tools.compose_iv_physics_residual"]
            expected = {}
            for name, obj in [
                ("plan", PLAN), ("baseline", [row("d", 1, current_a=-0.0)]),
                ("residuals", [row("d", 1, residual_asinh=5)]),
                ("gates", [row("d", 1, eligible=False)]),
            ]:
                path = Path(tmp) / name
                text = json.dumps(obj).encode()
                path.write_bytes(text)
                expected[name] = hashlib.sha256(text).hexdigest()
                cmd.extend(["--" + name, str(path), "--" + name + "-sha256", expected[name]])
            run = subprocess.run(cmd, capture_output=True, check=True, text=True)
            doc = json.loads(run.stdout)
            self.assertEqual(doc["input_sha256"], expected)
            self.assertEqual(math.copysign(1, doc["rows"][0]["current_a"]), -1)
            Path(tmp, "gates").write_text("[]")
            bad = subprocess.run(cmd, capture_output=True, check=False, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, "")


if __name__ == "__main__":
    unittest.main()
