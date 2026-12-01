"""Real temporal writer compatibility and reconstruction checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from groupbench.group_time_evaluation import (
    _metrics, evaluate_group_forward_baselines, preview_group_forward_evaluation,
)
from groupbench.group_time_plan import GroupSpan, TimeWindow, plan_group_forward_windows
from groupbench.group_time_saved import (
    GroupForwardBundleError, validate_group_forward_evaluation_bundle,
    write_group_forward_evaluation_bundle,
)
from groupbench.verification import verify_bundle


def _actual_result(untested=False):
    groups = ["warmup", "early", "late"]
    spans = [GroupSpan("warmup", 0, 0, 0), GroupSpan("early", 10, 10, 10),
             GroupSpan("late", 20, 20, 20)]
    targets = [2.0, 10.0, 50.0]
    if untested:
        spans[1] = GroupSpan("early", 10, 10, 20)
        groups += ["outside"]
        spans += [GroupSpan("outside", 16, 16, 16)]
        targets += [54.0]
    plan = plan_group_forward_windows(
        groups, group_spans=spans, windows=[TimeWindow(10, 15), TimeWindow(20, 25)],
        time_unit="s", clock_id="synthetic")
    features = pd.DataFrame({"x": range(len(groups))})
    y = pd.Series(targets, name="outcome")
    common = {"row_groups": pd.Series(groups, name="group"), "plan": plan,
              "feature_allowlist": ("x",), "metadata_columns": ("group",)}
    preview = preview_group_forward_evaluation(features, y, **common)
    result = evaluate_group_forward_baselines(
        features, y, **common, expected_execution_sha256=preview.bindings["execution_sha256"])
    return plan, result


def _canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


class SavedTemporalDummyReplayTests(unittest.TestCase):
    def test_resealed_two_target_mean_is_rejected_at_the_public_entry_point(self):
        plan, result = _actual_result()
        self.assertEqual([fold.train.rows for fold in plan.folds], [(0,), (0, 1)])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            write_group_forward_evaluation_bundle(result, out)
            self.assertEqual(validate_group_forward_evaluation_bundle(out).n_tested_rows, 2)
            path = out / "temporal_result.json"
            envelope = json.loads(path.read_bytes())
            document = envelope["result"]
            rows = document["predictions"]
            self.assertEqual([row["prediction_dummy_mean"] for row in rows], [2.0, 6.0])
            rows[1]["prediction_dummy_mean"] = 7.0
            document["metrics"] = _metrics(rows, plan)
            raw = _canonical(envelope)
            path.write_bytes(raw)
            (out / "checksums.json").write_bytes(_canonical({
                "algorithm": "sha256", "files": {"temporal_result.json": hashlib.sha256(raw).hexdigest()}
            }))
            self.assertEqual(verify_bundle(out).bundle_type, "temporal_evaluation")
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            run = subprocess.run(
                [sys.executable, "-m", "groupbench", "validate-group-forward-bundle", str(out)],
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
                capture_output=True, text=True, timeout=45)
            self.assertEqual((run.returncode, run.stdout), (2, ""), run.stderr)
            self.assertIn("Saved temporal bundle is invalid", run.stderr)
            self.assertNotIn(str(out), run.stderr)
            with self.assertRaisesRegex(GroupForwardBundleError, "invalid, changed, or unsupported"):
                validate_group_forward_evaluation_bundle(out)
            self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)

    def test_resealed_one_training_row_ridge_is_rejected_at_public_entry_point(self):
        plan, result = _actual_result()
        self.assertEqual(plan.folds[0].train.rows, (0,))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            path = write_group_forward_evaluation_bundle(result, out)
            self.assertEqual(validate_group_forward_evaluation_bundle(out).n_tested_rows, 2)
            envelope = json.loads(path.read_bytes())
            document = envelope["result"]
            rows = document["predictions"]
            self.assertEqual(rows[0]["prediction_dummy_mean"], 2.0)
            self.assertEqual(rows[0]["prediction_ridge_alpha_1"], 2.0)
            rows[0]["prediction_ridge_alpha_1"] = 3.0
            document["metrics"] = _metrics(rows, plan)
            raw = _canonical(envelope)
            path.write_bytes(raw)
            (out / "checksums.json").write_bytes(_canonical({
                "algorithm": "sha256", "files": {"temporal_result.json": hashlib.sha256(raw).hexdigest()}
            }))
            self.assertEqual(verify_bundle(out).bundle_type, "temporal_evaluation")
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            run = subprocess.run(
                [sys.executable, "-m", "groupbench", "validate-group-forward-bundle", str(out)],
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
                capture_output=True, text=True, timeout=45)
            self.assertEqual((run.returncode, run.stdout), (2, ""), run.stderr)
            self.assertIn("Saved temporal bundle is invalid", run.stderr)
            self.assertNotIn(str(out), run.stderr)
            with self.assertRaisesRegex(GroupForwardBundleError, "invalid, changed, or unsupported"):
                validate_group_forward_evaluation_bundle(out)
            self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)

    def test_unretained_second_training_target_is_not_assumed_to_be_an_earlier_outcome(self):
        plan, result = _actual_result(untested=True)
        self.assertEqual([fold.train.rows for fold in plan.folds], [(0,), (0, 3)])
        self.assertEqual([r["prediction_dummy_mean"] for r in result.predictions], [2.0, 28.0])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "bundle"
            write_group_forward_evaluation_bundle(result, out)
            self.assertEqual(validate_group_forward_evaluation_bundle(out).n_tested_rows, 2)


def _three_target_bundle(temporary_directory, targets):
    groups = ["warmup", "early", "middle", "late"]
    ticks = [0, 10, 20, 30]
    plan = plan_group_forward_windows(
        groups, group_spans=[GroupSpan(group, tick, tick, tick)
                             for group, tick in zip(groups, ticks)],
        windows=[TimeWindow(tick, tick + 5) for tick in ticks[1:]],
        time_unit="s", clock_id="synthetic")
    X = pd.DataFrame({"x": range(len(groups))})
    y = pd.Series([*targets, 50.0], name="outcome")
    common = {"row_groups": pd.Series(groups, name="group"), "plan": plan,
              "feature_allowlist": ("x",), "metadata_columns": ("group",)}
    preview = preview_group_forward_evaluation(X, y, **common)
    result = evaluate_group_forward_baselines(
        X, y, **common, expected_execution_sha256=preview.bindings["execution_sha256"])
    out = Path(temporary_directory) / "bundle"
    write_group_forward_evaluation_bundle(result, out)
    return plan, out


def _reseal_last_dummy(plan, out, prediction):
    path = out / "temporal_result.json"
    envelope = json.loads(path.read_bytes())
    document = envelope["result"]
    rows = document["predictions"]
    rows[-1]["prediction_dummy_mean"] = prediction
    document["metrics"] = _metrics(rows, plan)
    raw = _canonical(envelope)
    path.write_bytes(raw)
    (out / "checksums.json").write_bytes(_canonical({
        "algorithm": "sha256", "files": {"temporal_result.json": hashlib.sha256(raw).hexdigest()}
    }))


class SavedTemporalExactIntegerReplayTests(unittest.TestCase):
    def test_resealed_three_target_integer_mean_rejected_by_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, out = _three_target_bundle(tmp, [2.0, -1.0, 0.0])
            self.assertEqual([fold.train.rows for fold in plan.folds], [(0,), (0, 1), (0, 1, 2)])
            self.assertEqual(validate_group_forward_evaluation_bundle(out).validation_fits_performed, 0)
            _reseal_last_dummy(plan, out, 0.3)
            self.assertEqual(verify_bundle(out).bundle_type, "temporal_evaluation")
            run = subprocess.run(
                [sys.executable, "-m", "groupbench", "validate-group-forward-bundle", str(out)],
                env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
                capture_output=True, text=True, timeout=45)
            self.assertEqual((run.returncode, run.stdout), (2, ""), run.stderr)
            self.assertIn("Saved temporal bundle is invalid", run.stderr)

    def test_larger_inexact_or_risky_reductions_are_not_replayed(self):
        # Neither a noninteger vector nor an integer vector requiring rounded
        # reductions is covered by the backend-independent theorem.
        for targets in ([2.0, 0.5, -1.0], [float(2**53), 1.0, -1.0]):
            with self.subTest(targets=targets), tempfile.TemporaryDirectory() as tmp:
                plan, out = _three_target_bundle(tmp, targets)
                self.assertEqual(validate_group_forward_evaluation_bundle(out).n_tested_rows, 3)
                _reseal_last_dummy(plan, out, 10.0)
                self.assertEqual(validate_group_forward_evaluation_bundle(out).n_tested_rows, 3)


class SavedTemporalConstantRidgeReplayTests(unittest.TestCase):
    def test_resealed_ridge_fails_for_a_reconstructible_constant_training_roster(self):
        for targets, expected in (([2.0, 2.0, 2.0], 2), ([-3.0, -3.0, -3.0], 2),
                                  ([2.0, 2.0, -1.0], 0)):
            with self.subTest(targets=targets), tempfile.TemporaryDirectory() as tmp:
                plan, out = _three_target_bundle(tmp, targets)
                self.assertEqual(plan.folds[-1].train.rows, (0, 1, 2))
                self.assertEqual(validate_group_forward_evaluation_bundle(out).n_tested_rows, 3)
                path = out / "temporal_result.json"
                envelope = json.loads(path.read_bytes())
                document = envelope["result"]
                rows = document["predictions"]
                self.assertEqual(rows[-1]["observed"], 50.0)
                if expected:
                    self.assertEqual(rows[-1]["prediction_ridge_alpha_1"], targets[0])
                rows[-1]["prediction_ridge_alpha_1"] += 1.0
                document["metrics"] = _metrics(rows, plan)
                raw = _canonical(envelope)
                path.write_bytes(raw)
                (out / "checksums.json").write_bytes(_canonical({
                    "algorithm": "sha256",
                    "files": {"temporal_result.json": hashlib.sha256(raw).hexdigest()}
                }))
                self.assertEqual(verify_bundle(out).bundle_type, "temporal_evaluation")
                before = {p.name: p.read_bytes() for p in out.iterdir()}
                run = subprocess.run(
                    [sys.executable, "-m", "groupbench", "validate-group-forward-bundle", str(out)],
                    env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src")),
                    capture_output=True, text=True, timeout=45)
                self.assertEqual(run.returncode, expected, run.stderr)
                if expected:
                    self.assertEqual(run.stdout, "")
                    self.assertIn("Saved temporal bundle is invalid", run.stderr)
                    self.assertNotIn(str(out), run.stderr)
                self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, before)
