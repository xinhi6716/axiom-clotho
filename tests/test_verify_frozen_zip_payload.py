import hashlib
import json
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

from tools import verify_frozen_zip_payload as target


def sha(data):
    return hashlib.sha256(data).hexdigest()


class FrozenZip(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.manifest = Path(folder.name) / "frozen.json"
        self.archive = Path(folder.name) / "handoff.zip"
        self.files = {"reports/model.json": b"{}\n", "metadata.txt": b"", "reports/table.csv": b"a,b\n"}
        self.pin = self.write_manifest(self.files)

    def write_manifest(self, files):
        raw = json.dumps({"format": target.FORMAT, "files": [
            {"path": path, "size_bytes": len(data), "sha256": sha(data)}
            for path, data in files.items()]}).encode()
        self.manifest.write_bytes(raw)
        return sha(raw)

    def write_zip(self, rows, compress=zipfile.ZIP_DEFLATED, check_crc=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.archive, "w", compression=compress) as zipped:
                for name, data in rows:
                    zipped.writestr(name, data)
        if check_crc:
            with zipfile.ZipFile(self.archive) as zipped:
                self.assertIsNone(zipped.testzip())  # Baseline CRC test still passes.

    def test_verified_inputs_and_repacking(self):
        for compress, rows in ((zipfile.ZIP_STORED, self.files.items()),
                               (zipfile.ZIP_DEFLATED, reversed(tuple(self.files.items())))):
            self.write_zip(rows, compress)
            self.assertEqual(target.verify(self.manifest, self.pin, self.archive), {
                "status": "VERIFIED", "manifest_sha256": self.pin, "files": 3, "payload_bytes": 7
            })

    def test_rejects_crc_clean_false_positives(self):
        rows = list(self.files.items())
        for invalid in (rows + [("unexpected.txt", b"x")], rows[:-1],
                        rows[:-1] + [rows[0]], [(rows[0][0], b"xx\n"), *rows[1:]],
                        rows[:-1] + [("reports/Table.csv", rows[-1][1])],
                        [(rows[0][0], b"too long"), *rows[1:]]):
            with self.subTest(rows=invalid):
                self.write_zip(invalid)
                with self.assertRaises(ValueError):
                    target.verify(self.manifest, self.pin, self.archive)

    def test_non_regular_and_non_portable_compression(self):
        link = zipfile.ZipInfo("metadata.txt")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.write_zip([(link if k == link.filename else k, v) for k, v in self.files.items()])
        with self.assertRaisesRegex(ValueError, "portable regular"):
            target.verify(self.manifest, self.pin, self.archive)
        self.write_zip(self.files.items(), zipfile.ZIP_BZIP2)
        with self.assertRaisesRegex(ValueError, "portable regular"):
            target.verify(self.manifest, self.pin, self.archive)

    def test_manifest_requires_external_pin_and_strict_fields(self):
        self.write_zip(self.files.items())
        raw = self.manifest.read_bytes()
        for altered in (raw + b"\n", raw.replace(b'"files"', b'"format": "other", "files"')):
            self.manifest.write_bytes(altered)
            with self.assertRaisesRegex(ValueError, "manifest SHA"):
                target.verify(self.manifest, self.pin, self.archive)
        with self.assertRaisesRegex(ValueError, "duplicate manifest key"):
            target.verify(self.manifest, sha(altered), self.archive)
        for bad in (b"{}", b"[]", b'{"format":"FROZEN_ZIP_PAYLOAD_V1","files":[{}]}'):
            self.manifest.write_bytes(bad)
            with self.assertRaises(ValueError):
                target.verify(self.manifest, sha(bad), self.archive)

    def test_path_portability_and_prefix_collisions(self):
        for names in (["a/../b"], ["nul.txt"], ["a\\b"], ["a//b"], ["A/one", "a/two"],
                      ["file.", "normal"], ["alpha", "alpha/beta"], ["z/" + "a"*81]):
            pin = self.write_manifest(dict.fromkeys(names, b""))
            with self.subTest(names=names), self.assertRaises(ValueError):
                target.entries_from_manifest(self.manifest.read_bytes(), pin)

    def test_cli_no_success_receipt_on_rejected_package(self):
        self.write_zip(self.files.items())
        cmd = [sys.executable, str(Path(target.__file__).resolve()),
               str(self.manifest), str(self.archive), "--expect-manifest-sha256", self.pin]
        ok = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(ok.stdout)["status"], "VERIFIED")
        self.write_zip([*self.files.items(), ("extra", b"")])
        bad = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(bad.stdout, "")
        self.assertIn("ZIP verification failed", bad.stderr)

    def test_directory_preflight_bounds_resources_before_zip_parsing(self):
        self.write_zip(self.files.items())
        data = bytearray(self.archive.read_bytes())
        index = data.rfind(b"PK\x05\x06")
        struct.pack_into("<I", data, index + 12, target.MAX_CENTRAL_DIRECTORY + 1)
        self.archive.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "out-of-budget ZIP directory"):
            target.verify(self.manifest, self.pin, self.archive)

    def test_corrupt_member_does_not_verify(self):
        self.write_zip(self.files.items(), zipfile.ZIP_STORED)
        data = self.archive.read_bytes()
        self.archive.write_bytes(data.replace(b"a,b\n", b"x,b\n", 1))
        with self.assertRaises(zipfile.BadZipFile):
            target.verify(self.manifest, self.pin, self.archive)


if __name__ == "__main__":
    unittest.main()
