"""Frozen schema numeric CSV intake via actual dependency-free command aliases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench.verification import _SAFE_OPEN_SUPPORTED


@unittest.skipUnless(_SAFE_OPEN_SUPPORTED, "Requires local no-follow inputs")
class NumericCsvAuditCliTests(unittest.TestCase):
    def test_exact_schema_decimal_rows_through_both_aliases(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ, PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv, contract = root / "private values.csv", root / "private frozen.json"
            good = b'\xef\xbb\xbfprivate-id,private-value\r\n"text, id",9007199254740993.000000000000001\r\n"multi\r\nline",0\r\n'
            manifest = ('{"schema_version":1,"columns":["private-id","private-value"],'
                        '"numeric_columns":["private-value"],"expected_rows":2}')
            for route in (("groupbench",), ("mlworkflow", "tabular")):
                def invoke(*args):
                    return subprocess.run([sys.executable, "-S", "-m", *route, *args],
                                          cwd=root, env=env, capture_output=True, timeout=12)
                help_result = invoke("audit-numeric-csv", "--help")
                self.assertEqual((help_result.returncode, help_result.stderr), (0, b""))
                self.assertIn(b"decimal", help_result.stdout)
                args = ["audit-numeric-csv", csv.name, contract.name]
                csv.write_bytes(good)
                contract.write_text(manifest)
                before = {p.name: p.read_bytes() for p in root.iterdir()}
                good_run = invoke(*args)
                self.assertEqual((good_run.returncode, good_run.stderr), (0, b""))
                self.assertNotIn(b"private", good_run.stdout)
                self.assertNotIn(b"9007199254740993", good_run.stdout)
                output = json.loads(good_run.stdout)
                self.assertEqual((output["n_rows"], output["n_columns"], output["n_numeric_cells"]), (2, 2, 2))
                self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)
                for payload, spec in (
                    (good.replace(b"9007199254740993.000000000000001", b"NaN"), manifest),
                    (good.replace(b"9007199254740993.000000000000001", b" 1"), manifest),
                    (good.replace(b"9007199254740993.000000000000001", b"1e-201"), manifest),
                    (good.replace(b"9007199254740993.000000000000001", b"1e-200\x00"), manifest),
                    (good.replace(b'"text, id",', b'"text, id",extra,'), manifest),
                    (good.replace(b"private-id,private-value", b"private-value,private-id"), manifest),
                    (good, manifest.replace('"expected_rows":2', '"expected_rows":true')),
                    (good, manifest.replace('"expected_rows":2', '"expected_rows":3')),
                    (good, manifest.replace('["private-value"]', '["private-value","private-value"]')),
                ):
                    csv.write_bytes(payload)
                    contract.write_text(spec)
                    bad = invoke(*args)
                    self.assertEqual((bad.returncode, bad.stdout), (2, b""))
                    self.assertIn(b"numeric CSV audit rejected:", bad.stderr)
                    self.assertNotIn(b"private", bad.stderr)

    def test_optional_frozen_row_keys_detect_same_count_substitution(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ, PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv, contract, roster = [root / ("private " + name) for name in
                                     ("dataset.csv", "schema.json", "roster.json")]
            good = b"private-id,private-current\n001,0\n1,1e-200\n"
            contract.write_text('{"schema_version":1,"columns":["private-id","private-current"],'
                                '"numeric_columns":["private-current"],"expected_rows":2}')
            expected = '{"schema_version":1,"key_column":"private-id","expected_row_keys":["1","001"]}'
            for route in (("groupbench",), ("mlworkflow", "tabular")):
                def invoke(*args):
                    return subprocess.run([sys.executable, "-S", "-m", *route,
                                           "audit-numeric-csv", csv.name, contract.name, *args],
                                          cwd=root, env=env, capture_output=True, timeout=12)
                csv.write_bytes(good)
                roster.write_text(expected)
                originals = {p.name: p.read_bytes() for p in root.iterdir()}
                pinned = invoke("--expected-row-roster", roster.name)
                self.assertEqual((pinned.returncode, pinned.stderr), (0, b""))
                report = json.loads(pinned.stdout)
                self.assertEqual(report.pop("row_roster_checked"), "exact_unique_declared_keys")
                self.assertEqual(report, json.loads(invoke().stdout))
                self.assertNotIn(b"private", pinned.stdout)
                self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, originals)
                for wrong in (good.replace(b"001,0", b"1,0"), good.replace(b"001,0", b"002,0")):
                    csv.write_bytes(wrong)
                    self.assertEqual(invoke().returncode, 0)
                    invalid = invoke("--expected-row-roster", roster.name)
                    self.assertEqual((invalid.returncode, invalid.stdout), (2, b""))
                    self.assertNotIn(b"private", invalid.stderr)
                csv.write_bytes(good)
                for invalid_roster in (expected.replace('"1","001"', '"1","1"'),
                                       expected.replace('"1","001"', '1,"001"'),
                                       expected.replace('"1","001"', '"1"'),
                                       expected.replace('"key_column":"private-id"', '"key_column":"absent"')):
                    roster.write_text(invalid_roster)
                    invalid = invoke("--expected-row-roster", roster.name)
                    self.assertEqual((invalid.returncode, invalid.stdout), (2, b""))
                    self.assertNotIn(b"private", invalid.stderr)
