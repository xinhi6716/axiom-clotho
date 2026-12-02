import tempfile
import unittest

import test_easyexpert_complete_iv_cli as fixture
from test_easyexpert_complete_iv_cli import ROWS, STRICT


class SamplePowerTest(unittest.TestCase):
    def test_inclusive_exact_bipolar_si_product(self):
        for rows, ok in [
            (ROWS, True),
            (ROWS.replace("20,-2", "20,-2.000000000000000000000000001"), False),
            (ROWS.replace("-20,2", "-20,2.000000000000000000000000001"), False),
            (ROWS.replace("20,-2", "19,-1.9"), True),
        ]:
            with self.subTest(ok=ok, rows=rows), tempfile.TemporaryDirectory() as root:
                result, out = fixture.CompleteIVTest().invoke(
                    root, rows, [*STRICT, "--max-sample-abs-power-w", "0.00000004"])
                self.assertEqual(result.returncode, 0 if ok else 2, result.stderr)
                self.assertEqual(out.exists(), ok)
                if not ok:
                    self.assertIn(b"|V*I| exceeds", result.stderr)
                    self.assertEqual(result.stdout, b"")

    def test_missing_is_not_zero_and_negative_bound_rejected(self):
        rows = ROWS.replace("20,-2", "20,")
        for opts, body, error in [
            (STRICT, rows, b"missing measured current"),
            (STRICT[1:], ROWS, b"requires --require-complete-iv"),
            (STRICT, ROWS, b"must be nonnegative"),
        ]:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as root:
                bound = "-1" if b"nonnegative" in error else "4e-8"
                res, out = fixture.CompleteIVTest().invoke(root, body, [*opts, "--max-sample-abs-power-w", bound])
                self.assertEqual(res.returncode, 2)
                self.assertIn(error, res.stderr)
                self.assertFalse(out.exists())

    def test_zero_limit_allows_only_zero_products_and_omission_changes_no_default(self):
        zero = ROWS.replace("-20,2", "-20,0").replace("20,-2", "20,0")
        for rows, options, code in [
            (zero, [*STRICT, "--max-sample-abs-power-w", "0"], 0),
            (ROWS, [*STRICT, "--max-sample-abs-power-w", "0"], 2),
            (ROWS, STRICT, 0),
        ]:
            with tempfile.TemporaryDirectory() as root:
                res, out = fixture.CompleteIVTest().invoke(root, rows, options)
                self.assertEqual(res.returncode, code, res.stderr)
                self.assertEqual(out.exists(), code == 0)
