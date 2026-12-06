from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import itertools
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import predict_curve_from_saved_ridge as saved
from tools.predict_curve_from_saved_ridge import export, predict_saved
from tools.verify_saved_ridge_shard_replay import verify
from tools.predict_curve_masked_ridge import predict

ROOT = Path(__file__).resolve().parents[1] / "tools"


def setup():
    plan = {"features": [{"name": "power", "scale": "2"}, {"name": "temp", "scale": "1/3"}],
            "grid": [{"branch": b, "voltage": v} for b, v in [("up", 0), ("down", 0), ("up", 1)]],
            "alpha": "2/3", "min_devices": 2}
    train = {"rows": [{"device_id": "secret-A", "x": [1, 3], "y": ["3/2", 4, 99]},
                      {"device_id": "secret-B", "x": [2, 2], "y": ["7/3", 8, None]},
                      {"device_id": "secret-C", "x": [4, -2], "y": [None, 1, None]}]}
    held = {"rows": [{"device_id": "old-query-A", "x": [4, "3/7"]},
                     {"device_id": "old-query-B", "x": [1, "-1/9"]}]}
    return plan, train, held


class PortableCurve(unittest.TestCase):
    def test_export_drop_previous_queries_and_training_receipts(self):
        report = predict(*setup())
        add = {"plan_sha256": "a" * 64, "train_sha256": "b" * 64, "queries_sha256": "c" * 64}
        art = export({**report, **add})
        raw = json.dumps(art)
        self.assertNotIn("old-query", raw)
        self.assertNotIn("secret-", raw)
        for key in (*add, "observed_devices", "curves"):
            self.assertNotIn(key, raw)
        self.assertEqual(set(art), {"format", "features", "grid", "weights"})
        self.assertIsNone(art["weights"][-1])
        self.assertEqual(art, export(predict(*setup())))
        report["features"][0]["scale"] = "3"
        self.assertEqual(art["features"][0]["scale"], "2")

    def test_exact_new_prediction_parity(self):
        p, t, q = setup()
        artifact = export(predict(p, t, q))
        for a, b in itertools.product(range(-5, 6), range(-2, 3)):
            query = {"rows": [{"device_id": "new", "x": [a, f"{b}/7"]}]}
            expected = predict(p, t, query)
            replay = predict_saved(artifact, {"features": ["power", "temp"], **query})
            self.assertEqual(replay["grid"], expected["grid"])
            self.assertEqual(replay["curves"], expected["curves"])
            self.assertEqual(replay["curves"][0]["curve"][-1], None)

    def test_strict_format_and_schema(self):
        artifact = export(predict(*setup()))
        queries = {"features": ["power", "temp"], "rows": [{"device_id": "Q", "x": [1, 2]}]}
        for bad in ({"train": []}, {"curves": []}, {"format": "other"}):
            with self.assertRaises(ValueError):
                predict_saved({**artifact, **bad}, queries)
        with self.assertRaisesRegex(ValueError, "feature order"):
            predict_saved(artifact, {**queries, "features": queries["features"][::-1]})
        with self.assertRaisesRegex(ValueError, "fields"):
            predict_saved(artifact, {**queries, "rows": [{**queries["rows"][0], "y": [0]}]})
        corrupted = deepcopy(artifact)
        corrupted["weights"][1]["coefficients"] = ["0"]
        with self.assertRaises(ValueError):
            predict_saved(corrupted, queries)
        corrupted = deepcopy(artifact)
        corrupted["grid"][1] = deepcopy(corrupted["grid"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            predict_saved(corrupted, queries)
        corrupted = deepcopy(artifact)
        corrupted["weights"][0]["intercept"] = "2/4"
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            predict_saved(corrupted, queries)

    def test_single_sparse_shard_can_produce_a_full_replayable_receipt(self):
        names = [f"f{i}" for i in range(12)]
        grid = [{"branch": "up", "voltage": str(i)} for i in range(300)]
        artifact = {
            "format": saved.FORMAT, "grid": grid,
            "features": [{"name": name, "scale": "2"} for name in names],
            "weights": [None] * 298 + [
                {"intercept": "3/7", "coefficients": ["0"] * 12},
                {"intercept": "1", "coefficients": ["0"] * 11 + ["2"]},
            ],
        }
        ids = [f"device-{i:03}" for i in range(400)]
        query = {"features": names, "rows": [
            {"device_id": k, "x": [0] * 11 + [i]} for i, k in enumerate(ids)
        ]}
        self.assertGreater(len(ids) * len(grid) * len(names), saved.MAX_PREDICTION_WORK)
        apin, qpin, rpin = (c * 64 for c in "abc")
        pins = {"artifact_sha256": apin, "queries_sha256": qpin}
        with patch.object(saved, "MAX_PREDICTION_WORK", 400):
            report = predict_saved(artifact, query, receipt_pins=pins)
        for i, row in enumerate(report["curves"]):
            self.assertEqual(row, {"device_id": ids[i], "curve": [None] * 298 + ["3/7", str(i + 1)]})
        plan = {"artifact_sha256": apin, "shards": [{"queries_sha256": qpin, "device_ids": ids}]}
        self.assertEqual(verify(plan, artifact, [(qpin, query, rpin, report)])["curves"],
                         [{**row, "status": "PREDICTED"} for row in report["curves"]])
        with patch.object(saved, "MAX_PREDICTION_WORK", 399):
            with self.assertRaisesRegex(ValueError, "work limit"):
                predict_saved(artifact, query)
        with patch.object(saved, "MAX_PREDICTION_CELLS", 119_999):
            with self.assertRaisesRegex(ValueError, "coordinate limit"):
                predict_saved({**artifact, "weights": [None] * 300}, query)

    def test_standalone_coordinate_cap_preserves_old_one_feature_support(self):
        width, rows = 251, 1000
        artifact = {
            "format": saved.FORMAT,
            "features": [{"name": "x", "scale": "1"}],
            "grid": [{"branch": "up", "voltage": str(i)} for i in range(width)],
            "weights": [None] * width,
        }
        query = {"features": ["x"], "rows": [
            {"device_id": f"row-{i}", "x": [0]} for i in range(rows)]}
        self.assertGreater(width * rows, 250_000)
        out = predict_saved(artifact, query)
        self.assertEqual(len(out["curves"]), rows)
        self.assertEqual(out["curves"][-1]["curve"], [None] * width)

    def test_sparse_does_not_skip_input_validity_or_intermediate_budget(self):
        artifact = {
            "format": saved.FORMAT,
            "features": [{"name": f"f{i}", "scale": "1"} for i in range(3)],
            "grid": [{"branch": "up", "voltage": "0"}],
            "weights": [{"intercept": "0", "coefficients": [str(2**2047), "0", str(-2**2047)]}],
        }
        query = {"features": ["f0", "f1", "f2"],
                 "rows": [{"device_id": "q", "x": [1, "not-a-number", 1]}]}
        with self.assertRaisesRegex(ValueError, "exact query number"):
            predict_saved(artifact, query)
        query["rows"][0]["x"] = [1, 0, 1]
        self.assertEqual(predict_saved(artifact, query)["curves"][0]["curve"], ["0"])
        query["rows"][0]["x"] = [2, 0, 2]
        with self.assertRaisesRegex(ValueError, "arithmetic budget"):
            predict_saved(artifact, query)

    def test_artifact_accepts_long_exact_coefficients(self):
        artifact = export(predict(*setup()))
        artifact["weights"][0] = {"intercept": "0", "coefficients": [f"1/{10**120+1}", "0"]}
        q = {"features": ["power", "temp"], "rows": [{"device_id": "Q", "x": [3, 2]}]}
        val = predict_saved(artifact, q)["curves"][0]["curve"][0]
        self.assertEqual(Fraction(val), Fraction(3, 2*(10**120+1)))

    def test_export_rejects_inconsistent_masks(self):
        report = predict(*setup())
        report["models"][-1]["intercept"] = "0"
        with self.assertRaisesRegex(ValueError, "unsupported"):
            export(report)
        report = predict(*setup())
        report["models"][0]["intercept"] = None
        with self.assertRaises(ValueError):
            export(report)

    def test_pinned_prediction_receipt_counts_pins_commas_and_newline(self):
        artifact = export(predict(*setup()))
        query = {"features": ["power", "temp"],
                 "rows": [{"device_id": k, "x": [-2, "1/9"]} for k in ["Z", "A"]]}
        pins = {"artifact_sha256": "a" * 64, "queries_sha256": "b" * 64}
        plain = predict_saved(artifact, query)
        receipt = predict_saved(artifact, query, receipt_pins=pins)
        self.assertEqual(receipt, {**plain, **pins})
        self.assertEqual([r["device_id"] for r in receipt["curves"]], ["A", "Z"])
        size = len(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()) + 1
        mod = "tools.predict_curve_from_saved_ridge.MAX_BYTES"
        with patch(mod, size):
            self.assertEqual(predict_saved(artifact, query, receipt_pins=pins), receipt)
        with patch(mod, size - 1):
            with self.assertRaisesRegex(ValueError, "downstream pinned byte limit"):
                predict_saved(artifact, query, receipt_pins=pins)

    def test_cli_reports_no_partial_json_when_prediction_exceeds_downstream_limit(self):
        artifact = {
            "format": "MASKED_RIDGE_BRANCH_WEIGHTS_V1",
            "features": [{"name": "power", "scale": "1"}],
            "grid": [{"branch": "up", "voltage": str(i)} for i in range(48)],
            "weights": [{"intercept": "0", "coefficients": [f"1/{10**590 + 1}"]}] * 48,
        }
        query = {"features": ["power"],
                 "rows": [{"device_id": f"owner-{i}", "x": [1]} for i in range(180)]}
        with TemporaryDirectory() as name:
            args = [sys.executable, str(ROOT / "predict_curve_from_saved_ridge.py"), "predict"]
            for noun, obj in (("artifact", artifact), ("queries", query)):
                raw = json.dumps(obj).encode()
                path = Path(name) / noun
                path.write_bytes(raw)
                args.append(str(path))
                args += [f"--expected-{noun}-sha256", sha256(raw).hexdigest()]
            result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("smaller query shards", result.stderr)

    def test_cli_runs_without_training_module_and_requires_both_pins(self):
        with TemporaryDirectory() as name:
            home = Path(name)
            for script in ("predict_curve_from_saved_ridge.py", "audit_trace_split_digests.py",
                           "audit_paired_current_dwell.py"):
                copyfile(ROOT / script, home / script)
            base = [sys.executable, "-I", "-c",
                    "import runpy,sys; sys.path.insert(0,'.'); "
                    "runpy.run_path('predict_curve_from_saved_ridge.py', run_name='__main__')"]
            p, t, q = setup()
            rep = predict(p, t, q)

            def run(*args):
                return subprocess.run([*base, *args], cwd=home, text=True, capture_output=True)

            def pinned(label, raw):
                (home / label).write_bytes(raw)
                return sha256(raw).hexdigest()

            rpin = pinned("report", json.dumps(rep).encode())
            ex = run("export", "report", "--expected-report-sha256", rpin)
            self.assertEqual(ex.returncode, 0, ex.stderr)
            apin = pinned("artifact", ex.stdout.encode())
            qpin = pinned("queries", json.dumps({**q, "features": ["power", "temp"]}).encode())
            args = ("predict", "artifact", "queries", "--expected-artifact-sha256", apin,
                    "--expected-queries-sha256", qpin)
            ok = run(*args)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["curves"], rep["curves"])
            for idx in (4, 6):
                bad = list(args)
                bad[idx] = "0" * 64
                r = run(*bad)
                self.assertEqual(r.returncode, 2)
                self.assertIn("SHA-256 mismatch", r.stderr)
