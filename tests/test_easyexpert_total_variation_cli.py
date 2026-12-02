import tempfile
import unittest

import test_easyexpert_complete_iv_cli as fixture
from test_easyexpert_complete_iv_cli import ROWS, STRICT


class TerminalVariationTest(unittest.TestCase):
    FLAG = "--max-terminal-total-variation-v"

    def test_equal_endpoints_do_not_hide_interior_voltage_retracing(self):
        quiet = ROWS.replace("-20,2", "0,2").replace("20,-2", "0,-2")
        returning = quiet.replace("0,0,Valid,b", "20,0,Valid,b")
        for rows, bound, code in [
            (quiet, "0", 0), (returning, "0", 2), (returning, "0.04", 0),
            (returning, "0.039999999999999999999999999999", 2),
            (returning.replace("20,0", "-20,0"), "0.04", 0),
            (returning.replace("20,0", "20.000000000000000000000000001,0"), "0.04", 2),
        ]:
            with self.subTest(bound=bound, rows=rows), tempfile.TemporaryDirectory() as root:
                out, dest = fixture.CompleteIVTest().invoke(root, rows, [*STRICT, self.FLAG, bound])
                self.assertEqual(out.returncode, code, out.stderr)
                self.assertEqual(dest.exists(), code == 0)
                if code:
                    line = 5 if bound == "0" else 6
                    self.assertIn(f"line {line}: recorded terminal voltage total variation".encode(), out.stderr)
                    self.assertEqual(out.stdout, b"")

    def test_strict_extent_missing_rejection_and_default(self):
        rows_missing = ROWS.replace("0,0,Valid,b", ",0,Valid,b")
        for rows, opts, code, diagnostic in [
            (rows_missing, [*STRICT, self.FLAG, "1"], 2, b"missing measured voltage"),
            (ROWS, [*STRICT[1:], self.FLAG, "1"], 2, b"requires --require-complete-iv"),
            (ROWS, [*STRICT, self.FLAG, "-1"], 2, b"must be nonnegative"),
            (ROWS, STRICT, 0, b""),
            (ROWS, [*STRICT, self.FLAG, "0.04", "--max-sample-abs-power-w", "4e-8"], 0, b""),
        ]:
            with self.subTest(opts=opts), tempfile.TemporaryDirectory() as root:
                out, dest = fixture.CompleteIVTest().invoke(root, rows, opts)
                self.assertEqual(out.returncode, code, out.stderr)
                self.assertEqual(dest.exists(), code == 0)
                self.assertIn(diagnostic, out.stderr)
