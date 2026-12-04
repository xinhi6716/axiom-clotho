import base64
import csv
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

from tools.verify_wheel_archive_record import verify

ROOT = "demo-1.0.dist-info/"
RECORD = ROOT + "RECORD"


def record_value(data, algorithm="sha256"):
    digest = base64.urlsafe_b64encode(hashlib.new(algorithm, data).digest()).rstrip(b"=").decode()
    return f"{algorithm}={digest}"


def record_bytes(rows):
    txt = io.StringIO(newline="")
    csv.writer(txt, lineterminator="\n").writerows(rows)
    return txt.getvalue().encode()


class WheelRecord(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "demo-1.0-py3-none-any.whl"
        self.files = {"demo/__init__.py": b"VALUE = 1\n",
                      ROOT + "WHEEL": b"Wheel-Version: 1.0\n",
                      ROOT + "METADATA": b"Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n"}
        self.rows = [(k, record_value(v, a), str(len(v))) for (k, v), a in
                     zip(self.files.items(), ("sha256", "sha384", "sha512"), strict=True)]
        self.rows += [(RECORD, "", "")]

    def packed(self, rows=None, files=None, extras=(), compression=zipfile.ZIP_DEFLATED):
        if rows is None:
            rows = self.rows
        if files is None:
            files = self.files
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.path, "w", compression=compression) as zipped:
                for k, v in files.items():
                    zipped.writestr(k, v)
                zipped.writestr(RECORD, record_bytes(rows))
                for k, v in extras:
                    zipped.writestr(k, v)
        with zipfile.ZipFile(self.path) as zipped:
            self.assertIsNone(zipped.testzip())
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def test_external_pinned_sha_and_all_three_modern_record_digests(self):
        pin = self.packed()
        self.assertEqual(verify(self.path, pin), {
            "status": "VERIFIED_ARCHIVE_RECORD", "verified_record_digests": 3,
            "files": 4, "wheel_sha256": pin, "dist_info": ROOT[:-1]})
        with self.assertRaisesRegex(ValueError, "external"):
            verify(self.path, "0" * 64)

    def test_same_length_crc_clean_changes_do_not_override_internal_record(self):
        pin = self.packed(files={**self.files, "demo/__init__.py": b"VALUE = 2\n"})
        with self.assertRaisesRegex(ValueError, "RECORD digest differs"):
            verify(self.path, pin)

    def test_repacking_preserves_internal_logical_integrity_not_file_sha(self):
        a = self.packed()
        b = self.packed(files=dict(reversed(tuple(self.files.items()))),
                        compression=zipfile.ZIP_STORED)
        self.assertNotEqual(a, b)
        self.assertEqual(verify(self.path, b)["verified_record_digests"], 3)

    def test_duplicate_extra_missing_and_nonportable_members(self):
        for extra in ("demo/__init__.py", "other.txt", "DEMO/sub.py", ROOT + "RECORD.jws"):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    verify(self.path, self.packed(extras=[(extra, b"x")]))
        with self.assertRaisesRegex(ValueError, "unknown"):
            verify(self.path, self.packed(files={k: v for k, v in self.files.items() if k != "demo/__init__.py"}))

    def test_bad_record_roster_columns_hash_encodings_and_size(self):
        k, good, size = self.rows[0]
        noncanonical = next(ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
                            if ch != good[-1] and base64.urlsafe_b64decode(good[7:-1] + ch + "=")
                            == base64.urlsafe_b64decode(good[7:] + "="))
        for rows in (self.rows[:-1], self.rows + [self.rows[0]],
                     [(RECORD, "", "0"), *self.rows[:-1]],
                     [(k, good + "=", size), *self.rows[1:]],
                     [(k, good[:-1] + noncanonical, size), *self.rows[1:]],
                     [(k, good, "0" + size), *self.rows[1:]],
                     [(k, good, "1"), *self.rows[1:]], [(k, size), *self.rows[1:]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                verify(self.path, self.packed(rows=rows))

    def test_cli_nonzero_without_success_report(self):
        good = self.packed()
        cmd = [sys.executable, "-m", "tools.verify_wheel_archive_record",
               str(self.path), "--expected-wheel-sha256", good]
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
        self.packed(files={**self.files, "demo/__init__.py": b"VALUE = 2\n"})
        bad = subprocess.run(cmd, capture_output=True)
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(bad.stdout, b"")


if __name__ == "__main__":
    unittest.main()
