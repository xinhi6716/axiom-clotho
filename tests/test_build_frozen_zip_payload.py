import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from tools import build_frozen_zip_payload as target
from tools import verify_frozen_zip_payload as verifier


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


@unittest.skipUnless(hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
                     and os.open in os.supports_dir_fd, "requires POSIX no-follow directory descriptors")
class FrozenZipBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "input"
        self.root.mkdir()
        self.output = self.root.parent / "deliver.zip"
        self.manifest = self.root.parent / "manifest.json"
        self.files = {"nested/empty.txt": b"", "nested/model.json": b"{}\n", "row.csv": b"x,y\n1,2\n"}
        for name, data in self.files.items():
            p = self.root / name
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(data)
        self.pin = self.write_manifest(self.files)

    def write_manifest(self, files):
        raw = json.dumps({"format": verifier.FORMAT, "files": [
            {"path": name, "size_bytes": len(data), "sha256": sha(data)}
            for name, data in files.items()]}).encode()
        self.manifest.write_bytes(raw)
        return sha(raw)

    def build(self, output=None, pin=None, root=None):
        return target.build(self.manifest, pin or self.pin, root or self.root, output or self.output)

    def test_archive_is_deterministic_and_only_contains_frozen_members(self):
        (self.root / "unlisted.csv").write_bytes(b"do not include")
        first = self.build()
        old = self.output.read_bytes()
        new_pin = self.write_manifest(dict(reversed(tuple(self.files.items()))))
        os.chmod(self.root / "row.csv", 0o600)
        os.utime(self.root / "row.csv", (100000, 200000))
        second_path = self.root.parent / "second.zip"
        second = self.build(second_path, new_pin)
        self.assertEqual(old, second_path.read_bytes())
        self.assertEqual(first["archive_sha256"], sha(old))
        self.assertEqual(first["archive_sha256"], second["archive_sha256"])
        self.assertEqual(second["manifest_sha256"], new_pin)
        self.assertEqual(first["archive_bytes"], len(old))
        self.assertEqual(verifier.verify(self.manifest, new_pin, second_path)["files"], 3)
        with zipfile.ZipFile(second_path) as archive:
            self.assertEqual(archive.namelist(), sorted(self.files))
            self.assertIsNone(archive.testzip())
            for member in archive.infolist():
                self.assertEqual(member.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(member.date_time, target.FIXED_TIME)
                self.assertEqual(member.external_attr >> 16, stat.S_IFREG | 0o644)

    def test_rejects_missing_member_changed_bytes_and_changed_manifest(self):
        p = self.root / "nested/model.json"
        p.write_bytes(b"!!\n")
        with self.assertRaisesRegex(ValueError, "source SHA-256"):
            self.build()
        p.write_bytes(b"longer")
        with self.assertRaisesRegex(ValueError, "source size"):
            self.build()
        p.unlink()
        with self.assertRaises(FileNotFoundError):
            self.build()
        with self.assertRaisesRegex(ValueError, "manifest SHA-256"):
            self.build(pin="0"*64)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.glob(".clotho-zip-*")), [])

    def test_symlinked_file_and_parent_are_rejected_even_for_matching_bytes(self):
        file = self.root / "row.csv"
        outside = self.root.parent / "row.csv"
        file.rename(outside)
        file.symlink_to(outside)
        with self.assertRaises(OSError):
            self.build()
        file.unlink()
        outside.rename(file)
        folder = self.root / "nested"
        outside_folder = self.root.parent / "outside"
        folder.rename(outside_folder)
        folder.symlink_to(outside_folder, target_is_directory=True)
        with self.assertRaises(OSError):
            self.build()
        alias = self.root.parent / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError):
            self.build(root=alias)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires FIFO support")
    def test_non_regular_member_is_not_read(self):
        file = self.root / "row.csv"
        file.unlink()
        os.mkfifo(file)
        with self.assertRaisesRegex(ValueError, "not a regular"):
            self.build()

    def test_existing_and_concurrent_outputs_are_not_clobbered(self):
        self.output.write_bytes(b"prior")
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.output.read_bytes(), b"prior")
        self.output.unlink()

        def competing_publish(*args):
            result = real_verify(*args)
            self.output.write_bytes(b"competitor")
            return result

        real_verify = verifier.verify
        with patch.object(verifier, "verify", side_effect=competing_publish):
            with self.assertRaises(FileExistsError):
                self.build()
        self.assertEqual(self.output.read_bytes(), b"competitor")

    def test_failed_final_verifier_and_archive_budget_leave_no_output(self):
        with patch.object(verifier, "verify", side_effect=ValueError("synthetic rejection")):
            with self.assertRaisesRegex(ValueError, "synthetic rejection"):
                self.build()
        with patch.object(verifier, "MAX_ARCHIVE", 50):
            with self.assertRaisesRegex(ValueError, "archive byte budget"):
                self.build()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.output.parent.glob(".clotho-zip-*")), [])

    def test_cli_reports_sealable_digest_and_no_stdout_for_wrong_pin(self):
        cmd = [sys.executable, str(Path(target.__file__).resolve()), str(self.manifest),
               str(self.root), str(self.output), "--expect-manifest-sha256"]
        rejected = subprocess.run([*cmd, "0"*64], capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 2)
        self.assertEqual(rejected.stdout, "")
        self.assertIn("manifest SHA-256", rejected.stderr)
        accepted = subprocess.run([*cmd, self.pin], capture_output=True, text=True, check=True)
        record = json.loads(accepted.stdout)
        self.assertEqual(record["status"], "BUILT_AND_VERIFIED")
        self.assertEqual(record["archive_sha256"], sha(self.output.read_bytes()))


if __name__ == "__main__":
    unittest.main()
