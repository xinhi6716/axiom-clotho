"""Native CLI regression for finite, independently supplied current enclosures."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import test_iv_process_band_workflow as exact_fixture
from test_fit_iv_portable_hybrid import spec
from test_run_iv_nested_physics_residual import payload, training
from tools.fit_iv_portable_hybrid import fit_hybrid
from tools.iv_portable_hybrid_bundle import bundle_bytes
from tools.iv_process_band_workflow import calibrate as exact_calibrate
from tools.predict_iv_portable_hybrid import predict_hybrid


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "iv_process_enclosure_workflow.py"
KEY = ("device_id", "branch_id", "voltage_v")


def enclosure(row, lo, hi):
    return {**{k: row[k] for k in KEY}, "lower_a": lo, "upper_a": hi}


@unittest.skipUnless(os.getenv("CLOTHO_TEST_NATIVE"), "set native release binary")
class EnclosureWorkflowCLI(unittest.TestCase):
    fixture = exact_fixture.ProcessBandWorkflow.fixture

    @classmethod
    def setUpClass(cls):
        cls.native = Path(os.environ["CLOTHO_TEST_NATIVE"]).resolve(strict=True)
        plan, observations = spec([[[-1, -1]], [[0, 0]], [[1, 1]]])
        cls.model, _ = fit_hybrid(cls.native, payload(plan), payload(training(observations)))
        cls.blob = bundle_bytes(cls.model)

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        self.protocol = sha256(b"frozen synthetic enclosure protocol, revision 1").hexdigest()
        # Require the actual predict-only native interface even during calibration.
        self.predict_only = self.path / "predict-only"
        self.predict_only.write_text(
            '#!/bin/sh\n[ "$1" = predict ] && [ "$8" = --ridge-inference ] && '
            '[ "$9" = true ] || exit 88\n'
            f'exec {shlex.quote(str(self.native))} "$@"\n')
        self.predict_only.chmod(0o700)

    def input(self, name, value):
        f = self.path / name
        f.write_bytes(value)
        return f

    def invoke(self, mode, result, inputs, *, protocol=None, invalid_pin=None):
        cmd = [sys.executable, str(SCRIPT), mode, "--out", str(result)]
        if mode != "score":
            cmd += ["--binary", str(self.predict_only)]
        if protocol is not None:
            cmd += ["--protocol-sha256", protocol]
        for key, f in inputs.items():
            pin = sha256(f.read_bytes()).hexdigest() if key != invalid_pin else "0" * 64
            cmd += [f"--{key}", str(f), f"--{key}-sha256", pin]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=35)

    def setup_inputs(self):
        plan, cal, exact, query = self.fixture(9)
        observed = [enclosure(r, r["current_a"], r["current_a"]) for r in exact]
        design = self.input("design", payload(plan))
        bundle = self.input("bundle", self.blob)
        cq = self.input("calibration-query", payload(cal))
        tq = self.input("target-query", payload(query))
        return plan, cal, exact, observed, design, bundle, cq, tq

    def test_finite_recovery_and_frozen_target_contains_overlap_or_miss(self):
        plan, cal, exact, observed, design, bundle, cq, tq = self.setup_inputs()
        last = predict_hybrid(self.native, self.model, cal)["rows"][-1]
        self.assertEqual(tuple(last[k] for k in KEY), tuple(exact[-1][k] for k in KEY))
        w = next(x["modulation"] for x in plan["grid"]
                 if (x["branch_id"], x["voltage_v"]) == (last["branch_id"], last["voltage_v"]))
        scale = plan["current_scale_a"]
        p = math.asinh(last["current_a"] / scale)
        observed[-1] = enclosure(last, scale * math.sinh(p + .085 * w),
                                scale * math.sinh(p + .135 * w))
        exact[-1]["current_a"] = None
        old, _ = exact_calibrate(self.native, self.blob, design.read_bytes(), payload(cal), payload(exact))
        self.assertEqual(old["radius"]["status"], "HOLD_UNKNOWN_RANK")

        ct = self.input("calibration-truth", payload(observed))
        cap = self.path / "calibration"
        proc = self.invoke("calibrate", cap, dict(bundle=bundle, design=design, query=cq, truth=ct),
                           protocol=self.protocol)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        bracket = json.loads(cap.read_bytes())["radius_bracket"]
        self.assertEqual(bracket["upper_radius"]["rank"], 9)
        self.assertAlmostEqual(bracket["lower_radius"]["radius"], .09)
        self.assertAlmostEqual(bracket["upper_radius"]["radius"], .135)
        self.assertIn(self.protocol.encode(), cap.read_bytes())
        for private_content in (b'"cal08', b'"scores"', b'"lower_a"', b'"upper_a"'):
            self.assertNotIn(private_content, cap.read_bytes())
        cq.unlink()
        ct.unlink()

        forecast = self.path / "forecast"
        proc = self.invoke("predict", forecast, dict(bundle=bundle, design=design, query=tq, calibration=cap))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        frozen = forecast.read_bytes()
        rows = json.loads(frozen)["rows"]
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(r["state"] == "FINITE_GROUP_BAND" for r in rows))
        last = rows[-1]
        w = next(x["modulation"] for x in plan["grid"]
                 if (x["branch_id"], x["voltage_v"]) == (last["branch_id"], last["voltage_v"]))
        p = math.asinh(last["current_a"] / scale)
        # This witness exceeds both the lower and midpoint radii, but not the upper radius.
        witness = scale * math.sinh(p + .13 * w)
        self.assertLessEqual(witness, last["upper_a"])
        self.assertGreater(witness, scale * math.sinh(p + .1125 * w))

        for name, interval, counter, bounds in [
            ("contained", (witness, last["upper_a"]), "known_covered_groups", [1, 1]),
            ("touching", (last["upper_a"], last["upper_a"] + 1), "unknown_observation_groups", [0, 1]),
            ("disjoint", (last["upper_a"] + 1, last["upper_a"] + 2), "known_missed_groups", [0, 0]),
        ]:
            with self.subTest(name=name):
                held = [enclosure(r, r["current_a"], r["current_a"]) for r in rows]
                held[-1] = enclosure(last, *interval)
                if name == "disjoint":
                    held[0] = enclosure(rows[0], None, None)
                truth = self.input("truth-" + name, payload(held))
                out = self.path / ("score-" + name)
                proc = self.invoke("score", out, dict(design=design, forecast=forecast, truth=truth))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                metrics = json.loads(out.read_bytes())
                self.assertEqual(metrics[counter], 1)
                self.assertEqual(metrics["finite_coverage_bounds_all_enrolled"], bounds)
        self.assertEqual(forecast.read_bytes(), frozen)

    def test_unknown_and_unpinned_inputs_fail_closed(self):
        _, _, exact, observed, design, bundle, cq, tq = self.setup_inputs()
        observed[-1] = enclosure(exact[-1], None, None)
        ct = self.input("calibration-truth", payload(observed))
        cap = self.path / "calibration"
        inputs = dict(bundle=bundle, design=design, query=cq, truth=ct)
        for protocol, bad_pin in [(None, None), ("invalid", None), (self.protocol, "truth")]:
            proc = self.invoke("calibrate", cap, inputs, protocol=protocol, invalid_pin=bad_pin)
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertFalse(cap.exists())
        proc = self.invoke("calibrate", cap, inputs, protocol=self.protocol)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        bracket = json.loads(cap.read_bytes())["radius_bracket"]
        self.assertEqual(bracket["upper_radius"]["status"], "HOLD_UNKNOWN_RANK")
        forecast = self.path / "forecast"
        proc = self.invoke("predict", forecast, dict(bundle=bundle, design=design, query=tq, calibration=cap))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(forecast.read_bytes())["rows"]
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(r["lower_a"] is None and r["upper_a"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
