import csv
import json
from pathlib import Path
import unittest

from tools.benchmark_native_ridge_inference import QUERY_ROWS, SCHEMA, benchmark


class NativeFixtureDouble:
    def __init__(self, failure=None):
        self.calls = []
        self.paths = set()
        self.failure = failure

    def __call__(self, argv):
        cmd = argv[1]
        flags = dict(zip(argv[2::2], argv[3::2], strict=True))
        mode = "summary" if flags.get("--ridge-inference") == "true" else "legacy"
        self.calls.append((cmd, mode))
        output = Path(flags["--out"])
        self.paths.add(output.parent)
        if output.exists():
            raise AssertionError("attempted overwrite")
        if cmd == "fit":
            training = Path(flags["--csv"])
            with training.open(newline="") as f:
                reader = csv.reader(f)
                fields = next(reader)
                vals = [[float(cell) for cell in row] for row in reader]
            assert fields == ["process_x", "geometry_y", "constant_k", "target"]
            assert flags["--alpha"] == "0.5"
            if mode == "summary":
                artifact = {
                    "schema_version": SCHEMA, "model": "ridge", "features": fields[:-1],
                    "target": "target", "state": {"coefficients": [1.0, 2.0, 6.0]},
                }
                if self.failure == "forbidden":
                    artifact["state"]["training_rows"] = vals
                if self.failure == "raw_array":
                    artifact["state"]["nested"] = {"apparently_safe": [vals[0][:-1]]}
            else:
                artifact = {"training_x": [v[:-1] for v in vals], "training_y": [v[-1] for v in vals]}
            output.write_text(json.dumps(artifact), encoding="ascii")
            return
        assert cmd == "predict"
        query = Path(flags["--csv"])
        assert not (query.parent / "train.csv").exists()
        with query.open(newline="") as f:
            reader = csv.reader(f)
            assert next(reader) == ["process_x", "geometry_y", "constant_k"]
            assert len(list(reader)) == QUERY_ROWS
        with output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["row_index", "prediction"])
            for i in range(QUERY_ROWS):
                v = i + int(self.failure == "parity" and mode == "summary")
                if self.failure == "nonfinite":
                    v = "NaN"
                writer.writerow([i, v])


class NativeBenchmarkTests(unittest.TestCase):
    def test_strict_parity_deletion_cold_interleaving_and_cleanup(self):
        double = NativeFixtureDouble()
        now = iter(range(0, 1_000_000, 23))
        report = benchmark("unused", (8, 32), 3, double, lambda: next(now))
        expected = [
            ("fit", "legacy"), ("fit", "summary"),
            ("predict", "legacy"), ("predict", "summary"),
            ("predict", "summary"), ("predict", "legacy"),
            ("predict", "legacy"), ("predict", "summary"),
        ]
        self.assertEqual(double.calls, expected * 2)
        self.assertIn("no measured device", report["data"])
        self.assertIn("fresh subprocess", report["timer"])
        for count, case in zip((8, 32), report["cases"], strict=True):
            self.assertEqual(case["train_rows"], count)
            self.assertTrue(case["predictions_byte_equal"])
            self.assertTrue(case["training_csv_deleted_before_predict"])
            self.assertEqual(len(case["prediction_sha256"]), 64)
            for elapsed in case["prediction_process_wall_ns"].values():
                self.assertEqual(elapsed, {"median": 23, "samples": [23] * 3})
            self.assertGreater(case["artifact_bytes"]["legacy"], case["artifact_bytes"]["summary"])
        self.assertTrue(double.paths)
        self.assertFalse(any(p.exists() for p in double.paths))

    def test_invalid_summary_and_predictions_fail_closed(self):
        for failure, wanted in [
            ("forbidden", "training-array field"), ("raw_array", "raw training array"),
            ("parity", "not byte-equal"), ("nonfinite", "non-finite"),
        ]:
            with self.subTest(failure=failure), self.assertRaisesRegex(ValueError, wanted):
                benchmark("unused", (8,), 1, NativeFixtureDouble(failure))

    def test_explicit_runtime_caps(self):
        for counts, repeats in [((8, 8), 1), ((7,), 1), ((20_001,), 1), ((), 1), ((8,), 10)]:
            with self.subTest(counts=counts, repeats=repeats), self.assertRaises(ValueError):
                benchmark("unused", counts, repeats, NativeFixtureDouble())
