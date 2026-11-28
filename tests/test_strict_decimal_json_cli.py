"""Malformed numeric metadata must not escape the actual CLI as a traceback."""
from decimal import Decimal, InvalidOperation, localcontext
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench.budget_comparison import load_document


class StrictDecimalJsonCliTests(unittest.TestCase):
    def test_exact_values_still_decode_without_binary64_narrowing(self):
        parsed = load_document('[9007199254740993.000000000000001,1e-200,-0.0]')
        self.assertEqual(parsed, [Decimal("9007199254740993.000000000000001"),
                                  Decimal("1e-200"), Decimal("-0.0")])
        self.assertTrue(parsed[-1].is_signed())

    def test_invalid_exponent_remains_invalid_with_decimal_trap_disabled(self):
        with localcontext() as context:
            context.traps[InvalidOperation] = False
            with self.assertRaisesRegex(ValueError, "Invalid decimal JSON token"):
                load_document("[1e99999999999999999999999999999]")

    def test_unrepresentable_exponents_exit_cleanly_in_both_installed_routes(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ, PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inp, roster = root / "private data.json", root / "private roster.json"
            inp.write_text('{"schema_version":1,"rows":[["private-block",'
                           '1e99999999999999999999999999999,0,-1,0]]}')
            roster.write_text('{"schema_version":1,"expected_pairs":[["private-block",1]]}')
            before = {f.name: f.read_bytes() for f in root.iterdir()}
            for route in (("groupbench",), ("mlworkflow", "tabular")):
                for args, expected in (
                    (("compare-budgets", inp.name), b"Invalid decimal JSON token"),
                    (("audit-polarity-mirror", inp.name, roster.name), b"polarity mirror audit rejected:"),
                ):
                    with self.subTest(route=route, command=args[0]):
                        result = subprocess.run([sys.executable, "-S", "-m", *route, *args],
                                                cwd=root, env=env, capture_output=True, timeout=12)
                        self.assertEqual((result.returncode, result.stdout), (2, b""))
                        self.assertIn(expected, result.stderr)
                        for leaked in (b"Traceback", b"InvalidOperation", b"private", b"999999999"):
                            self.assertNotIn(leaked, result.stderr)
            self.assertEqual({f.name: f.read_bytes() for f in root.iterdir()}, before)
