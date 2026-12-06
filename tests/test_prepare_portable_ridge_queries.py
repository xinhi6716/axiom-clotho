import codecs
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.prepare_portable_ridge_queries import compile_queries

ROOT = Path(__file__).resolve().parents[1]
COMPILER = ROOT / "tools" / "prepare_portable_ridge_queries.py"
PREDICTOR = ROOT / "tools" / "predict_curve_from_saved_ridge.py"
ARTIFACT = {
    "format": "MASKED_RIDGE_BRANCH_WEIGHTS_V1",
    "features": [{"name": "P", "scale": "2"}, {"name": "p", "scale": "1"}],
    "grid": [{"branch": "up", "voltage": "1"}, {"branch": "down", "voltage": "1"}],
    "weights": [{"intercept": "1/2", "coefficients": ["3", "-2"]}, None],
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class CompileQueriesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.artifact = root / "model.json"
        self.csv = root / "lab.csv"
        self.queries = root / "queries.json"
        self.model = json.dumps(ARTIFACT).encode()
        self.artifact.write_bytes(self.model)

    def compile(self, raw, *, csv_pin=None, model_pin=None, identity=None, output=None, bom=False, replayable=False):
        self.csv.write_bytes(raw)
        cmd = [sys.executable, str(COMPILER), str(self.artifact), str(self.csv),
               "--expected-artifact-sha256", model_pin or digest(self.model),
               "--expected-csv-sha256", csv_pin or digest(raw)]
        if identity is not None:
            cmd += ["--id-column", identity]
        if output is not None:
            cmd += ["--output", str(output)]
        if bom:
            cmd += ["--allow-utf8-bom"]
        if replayable:
            cmd += ["--require-replayable"]
        return subprocess.run(cmd, check=False, capture_output=True)

    def test_end_to_end_preserves_numeric_text_and_query_identity(self):
        data = b'p,chip_id,P\r\n"1/3","002",2.0e+1\r\n0,01,4\r\n'
        result = self.compile(data, identity="chip_id")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, self.compile(data, identity="chip_id").stdout)
        self.assertEqual(json.loads(result.stdout), {
            "features": ["P", "p"], "rows": [
                {"device_id": "002", "x": ["2.0e+1", "1/3"]},
                {"device_id": "01", "x": ["4", "0"]},
            ],
        })
        self.queries.write_bytes(result.stdout)
        prediction = subprocess.run([
            sys.executable, str(PREDICTOR), "predict", str(self.artifact), str(self.queries),
            "--expected-artifact-sha256", digest(self.model),
            "--expected-queries-sha256", digest(result.stdout),
        ], check=False, capture_output=True)
        self.assertEqual(prediction.returncode, 0, prediction.stderr)
        report = json.loads(prediction.stdout)
        self.assertEqual(report["curves"], [
            {"device_id": "002", "curve": ["179/6", None]},
            {"device_id": "01", "curve": ["13/2", None]},
        ])
        self.assertEqual(report["queries_sha256"], digest(result.stdout))

    def test_excel_style_utf8_signature_is_explicit_and_raw_pinned(self):
        raw = b'"chip_id",P,p\r\n"0002",2.0e+1,1/3\r\n'
        prefixed = codecs.BOM_UTF8 + raw
        expected = self.compile(raw, identity="chip_id")
        self.assertEqual(expected.returncode, 0, expected.stderr)
        self.assertEqual(self.compile(prefixed, identity="chip_id").returncode, 2)
        csv_result = self.compile(prefixed, identity="chip_id", bom=True)
        self.assertEqual((csv_result.returncode, csv_result.stdout), (0, expected.stdout))
        self.assertEqual(json.loads(csv_result.stdout)["rows"],
                         [{"device_id": "0002", "x": ["2.0e+1", "1/3"]}])
        bad_pin = self.compile(prefixed, identity="chip_id", bom=True, csv_pin=digest(raw))
        self.assertEqual((bad_pin.returncode, bad_pin.stdout), (2, b""))
        self.assertIn(b"SHA-256 mismatch", bad_pin.stderr)

    def test_opt_in_keeps_inner_signatures_and_other_encodings_invalid(self):
        header = b"device_id,P,p\n"
        row = b"00,2,3\n"
        for bad in (codecs.BOM_UTF8 * 2 + header + row,
                    header + codecs.BOM_UTF8 + row,
                    (header + row).decode().encode("utf-16"),
                    header + b"00,2," + codecs.BOM_UTF8 + b"3\n"):
            with self.subTest(raw=bad):
                result = self.compile(bad, bom=True, output=self.queries)
                self.assertEqual((result.returncode, result.stdout), (2, b""))
                self.assertFalse(self.queries.exists())

    def test_mismatches_never_emit_false_recipe(self):
        data = b"device_id,P,p\n0001,2,3\n"
        for kwargs in ({"csv_pin": digest(data + b"\n")}, {"model_pin": "0" * 64}):
            with self.subTest(kwargs=kwargs):
                result = self.compile(data, **kwargs)
                self.assertEqual((result.returncode, result.stdout), (2, b""))
                self.assertIn(b"SHA-256 mismatch", result.stderr)

    def test_atomic_output_publishes_same_query_bytes_without_stdout(self):
        original = b"device_id,P,p\n0001,2,3\n"
        expected = self.compile(original).stdout
        result = self.compile(original, output=self.queries)
        self.assertEqual((result.returncode, result.stdout), (0, b""), result.stderr)
        self.assertTrue(expected)
        self.assertEqual(self.queries.read_bytes(), expected)
        self.assertEqual(list(self.queries.parent.glob(".clotho-query-*")), [])

    def test_atomic_mode_keeps_previous_batch_even_when_pins_or_path_fail(self):
        original = b"device_id,P,p\n0001,2,3\n"
        updated = b"device_id,P,p\n0002,4,5\n"
        expected = self.compile(original).stdout
        self.queries.write_bytes(expected)
        for csv_pin in (None, "0" * 64):
            with self.subTest(csv_pin=csv_pin):
                result = self.compile(updated, csv_pin=csv_pin, output=self.queries)
                self.assertEqual((result.returncode, result.stdout), (2, b""))
                self.assertEqual(self.queries.read_bytes(), expected)
        missing = self.queries.parent / "missing" / "batch.json"
        result = self.compile(updated, output=missing)
        self.assertEqual((result.returncode, result.stdout), (2, b""))
        self.assertFalse(missing.parent.exists())
        self.assertEqual(list(self.queries.parent.glob(".clotho-query-*")), [])

    def test_replay_preflight_preserves_exact_query_bytes_and_atomic_mode(self):
        raw = b"device_id,P,p\n0001,2.0e+1,1/3\n"
        legacy = self.compile(raw)
        checked = self.compile(raw, replayable=True)
        self.assertEqual((checked.returncode, checked.stdout), (0, legacy.stdout), checked.stderr)
        checked = self.compile(raw, output=self.queries, replayable=True)
        self.assertEqual((checked.returncode, checked.stdout), (0, b""), checked.stderr)
        self.assertEqual(self.queries.read_bytes(), legacy.stdout)

    def test_replay_preflight_withholds_valid_input_whose_receipt_exceeds_cap(self):
        artifact = {
            "format": "MASKED_RIDGE_BRANCH_WEIGHTS_V1",
            "features": [{"name": "power", "scale": "1"}],
            "grid": [{"branch": "up", "voltage": str(i)} for i in range(48)],
            "weights": [{"intercept": "0", "coefficients": [f"1/{10**590 + 1}"]}] * 48,
        }
        self.model = json.dumps(artifact).encode()
        self.artifact.write_bytes(self.model)
        raw = b"device_id,power\n" + b"".join(f"owner-{i},1\n".encode() for i in range(180))
        self.assertEqual(self.compile(raw).returncode, 0)
        for destination in (None, self.queries):
            with self.subTest(destination=destination):
                checked = self.compile(raw, output=destination, replayable=True)
                self.assertEqual((checked.returncode, checked.stdout), (2, b""))
                self.assertIn(b"smaller query shards", checked.stderr)
                self.assertFalse(self.queries.exists())
                self.assertEqual(list(self.queries.parent.glob(".clotho-query-*")), [])

    def test_replay_preflight_rejects_arithmetic_overflow_even_for_small_batch(self):
        artifact = {
            "format": "MASKED_RIDGE_BRANCH_WEIGHTS_V1",
            "features": [{"name": "power", "scale": f"1/{10**600 + 1}"}],
            "grid": [{"branch": "up", "voltage": "0"}],
            "weights": [{"intercept": "0", "coefficients": [str(10**600)]}],
        }
        self.model = json.dumps(artifact).encode()
        self.artifact.write_bytes(self.model)
        raw = b"device_id,power\nowner,1\n"
        self.assertEqual(self.compile(raw).returncode, 0)
        checked = self.compile(raw, replayable=True, output=self.queries)
        self.assertEqual((checked.returncode, checked.stdout), (2, b""))
        self.assertIn(b"arithmetic budget", checked.stderr)
        self.assertFalse(self.queries.exists())

    def test_invalid_batch_does_not_publish_new_name(self):
        result = self.compile(b"device_id,P,p\na,0,NaN\n", output=self.queries)
        self.assertEqual((result.returncode, result.stdout), (2, b""))
        self.assertFalse(self.queries.exists())
        self.assertEqual(list(self.queries.parent.glob(".clotho-query-*")), [])

    def test_rejects_unsafe_or_ambiguous_csv(self):
        for bad in (
            b"device_id,P,P\na,1,2\n",
            b"device_id,P,p,truth\na,1,2,0\n",
            b"device_id,P,p \na,1,2\n",
            b"device_id,P,p\na,1\n",
            b"device_id,P,p\na,1,2,3\n",
            b"device_id,P,p\na,1,2\na,3,4\n",
            b"device_id,P,p\na ,1,2\n",
            b"device_id,P,p\na,1 ,2\n",
            b"device_id,P,p\na,,2\n",
            b"device_id,P,p\na,NaN,2\n",
            b"device_id,P,p\na,1/0,2\n",
            b'device_id,P,p\na,"1,2\n',
            b"device_id,P,p\n",
            b"device_id,P,p\n\n",
            b"\xef\xbb\xbfdevice_id,P,p\na,1,2\n",
        ):
            with self.subTest(csv=bad):
                with self.assertRaises((ValueError, ArithmeticError, csv.Error)):
                    compile_queries(ARTIFACT, bad)
        result = self.compile(b"device_id,P,p\na,1,2\n", identity="P")
        self.assertEqual((result.returncode, result.stdout), (2, b""))

    def test_compiler_structural_budget_matches_sparse_standalone_predictor(self):
        features = [f"x{i}" for i in range(12)]
        sparse = {
            "format": ARTIFACT["format"],
            "features": [{"name": f, "scale": "1"} for f in features],
            "grid": [{"branch": "up", "voltage": str(i)} for i in range(512)],
            "weights": [None] * 510 + [
                {"intercept": "1/2", "coefficients": ["0"] * 12},
                {"intercept": "1", "coefficients": ["2"] + ["0"] * 11},
            ],
        }
        dense = dict(sparse, weights=[{"intercept": "0", "coefficients": ["1"] * 12}] * 512)

        def batch(count):
            lines = ["device_id," + ",".join(features)]
            lines.extend("a" + str(i) + ",1" * 12 for i in range(count))
            return ("\n".join(lines) + "\n").encode()

        self.model = json.dumps(sparse).encode()
        self.artifact.write_bytes(self.model)
        # More than 1.25M would-be dense terms, but only 220 actual terms.
        result = self.compile(batch(220), replayable=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)["rows"]), 220)
        self.assertEqual(len(compile_queries(dense, batch(203))["rows"]), 203)
        with self.assertRaisesRegex(ValueError, "work limit"):
            compile_queries(dense, batch(204))
        # The real coordinate cap is above today's grid/row product limit;
        # use a smaller cap to exercise it independently of nonzero work.
        with patch("tools.prepare_portable_ridge_queries.MAX_PREDICTION_CELLS", 1024):
            self.assertEqual(len(compile_queries(sparse, batch(2))["rows"]), 2)
            with self.assertRaisesRegex(ValueError, "work limit"):
                compile_queries(sparse, batch(3))

    def test_at_predictor_row_limit(self):
        base = b"device_id,P,p\n" + b"".join(f"d{i},1,2\n".encode() for i in range(2048))
        self.assertEqual(len(compile_queries(ARTIFACT, base)["rows"]), 2048)
        with self.assertRaisesRegex(ValueError, "work limit"):
            compile_queries(ARTIFACT, base + b"extra,0,1\n")


if __name__ == "__main__":
    unittest.main()
