from hashlib import sha256
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

from tools import compare_wheel_rebuild_payloads as check


ROOT = "demo-1.0.dist-info"
ROWS = [("demo/__init__.py", b"x = 1\n"),
        (f"{ROOT}/WHEEL", b"Wheel-Version: 1.0\n"),
        (f"{ROOT}/METADATA", b"Name: demo\nVersion: 1.0\n"),
        (f"{ROOT}/RECORD", b"intentionally not validated\n")]


class WheelRebuildCompare(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left = Path(tmp.name) / "left" / "demo-1.0-py3-none-any.whl"
        self.right = Path(tmp.name) / "right" / self.left.name
        for path in (self.left, self.right):
            path.parent.mkdir()

    def write(self, path, rows, method=zipfile.ZIP_STORED, year=2020, mode=0o644):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w") as archive:
                for name, data in rows:
                    info = zipfile.ZipInfo(name, (year, 1, 1, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | mode) << 16
                    info.compress_type = method
                    archive.writestr(info, data)

    @staticmethod
    def pin(path):
        return sha256(path.read_bytes()).hexdigest()

    def report(self):
        return check.compare(self.left, self.pin(self.left), self.right, self.pin(self.right))

    def test_bitwise_equal_then_metadata_only_changes(self):
        self.write(self.left, ROWS)
        self.write(self.right, ROWS)
        self.assertEqual(self.report()["status"], "BITWISE_IDENTICAL")
        self.write(self.right, reversed(ROWS), zipfile.ZIP_DEFLATED, year=2023, mode=0o755)
        result = self.report()
        self.assertEqual(result["status"], "SAME_MEMBER_BYTES_NOT_BITWISE")
        self.assertTrue(result["logical_member_equal"])
        self.assertFalse(result["bitwise_equal"])
        self.assertEqual(result["changed"], [])

    def test_changed_replaced_and_record_members(self):
        self.write(self.left, ROWS + [("old.py", b"")])
        self.write(self.right, [("demo/__init__.py", b"x = 2\n"), *ROWS[1:-1],
                                (f"{ROOT}/RECORD", b"different"), ("new.py", b"")])
        result = self.report()
        self.assertEqual(result["status"], "MEMBER_BYTES_DIFFER")
        self.assertEqual(result["changed"], [f"{ROOT}/RECORD", "demo/__init__.py"])
        self.assertEqual(result["left_only"], ["old.py"])
        self.assertEqual(result["right_only"], ["new.py"])

    def test_reject_ambiguous_members_and_missing_metadata(self):
        self.write(self.left, ROWS)
        for rows in (ROWS + [ROWS[0]], ROWS + [("Demo/new.py", b"")],
                     ROWS + [("demo", b"")], ROWS[:-1], ROWS + [("../outside", b"")]):
            with self.subTest(rows=rows):
                self.write(self.right, rows)
                with self.assertRaises(ValueError):
                    self.report()

    def test_truncated_or_changed_pin_no_success_receipt(self):
        self.write(self.left, ROWS)
        self.write(self.right, ROWS)
        left_pin, right_pin = self.pin(self.left), self.pin(self.right)
        cmd = [sys.executable, "-m", "tools.compare_wheel_rebuild_payloads",
               str(self.left), str(self.right), "--expected-left-sha256", left_pin,
               "--expected-right-sha256", right_pin]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(json.loads(proc.stdout)["status"], "BITWISE_IDENTICAL")
        self.write(self.right, ROWS + [("new.py", b"")])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(proc.stdout, "")
        cmd[-1] = self.pin(self.right)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout)["right_only"], ["new.py"])
        self.right.write_bytes(self.right.read_bytes()[:-22])
        cmd[-1] = self.pin(self.right)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("missing standard ZIP end record", proc.stderr)

    def test_enforces_archive_and_total_payload_budgets(self):
        from unittest.mock import patch
        self.write(self.left, ROWS)
        with patch.object(check.bounded, "MAX_ARCHIVE", 1), self.assertRaisesRegex(ValueError, "archive"):
            check.read_wheel(self.left, self.pin(self.left))
        with patch.object(check.bounded, "MAX_PAYLOAD", 1), self.assertRaisesRegex(ValueError, "uncompressed"):
            check.read_wheel(self.left, self.pin(self.left))


if __name__ == "__main__":
    unittest.main()
