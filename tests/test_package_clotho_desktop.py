import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

from tools import package_clotho_desktop as desktop


class DesktopPackageTests(unittest.TestCase):
    def test_shipped_zip_matches_allowlisted_sources(self):
        expected = desktop.source_bytes()
        desktop.verify(desktop.DEFAULT_ZIP, expected)
        self.assertEqual(desktop.build(expected), desktop.build(expected))

    def test_publish_replaces_existing_archive_and_drops_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "distribution.zip"
            target.write_bytes(b"previous bytes")
            expected = {"demo.txt": b"replacement"}
            desktop.publish(target, expected)
            self.assertEqual(target.read_bytes(), desktop.build(expected))
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_publish_retains_good_archive_if_staged_verification_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "distribution.zip"
            old = {"demo.txt": b"known-good"}
            target.write_bytes(desktop.build(old))
            actual_verify = desktop.verify

            def verify_with_corruption(archive, expected):
                if isinstance(archive, Path):
                    self.assertEqual(archive.parent, target.parent)
                    self.assertNotEqual(archive, target)
                    archive.write_bytes(b"partial staged write")
                return actual_verify(archive, expected)

            with patch.object(desktop, "verify", side_effect=verify_with_corruption):
                with self.assertRaises(zipfile.BadZipFile):
                    desktop.publish(target, {"demo.txt": b"replacement"})
            actual_verify(target, old)
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_publish_retains_good_archive_if_sync_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "distribution.zip"
            old = {"demo.txt": b"known-good"}
            target.write_bytes(desktop.build(old))
            with patch.object(desktop.os, "fsync", side_effect=OSError("sync failed")):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    desktop.publish(target, {"demo.txt": b"replacement"})
            desktop.verify(target, old)
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_publish_retains_good_archive_if_replacement_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "distribution.zip"
            old = {"demo.txt": b"known-good"}
            target.write_bytes(desktop.build(old))
            with patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    desktop.publish(target, {"demo.txt": b"replacement"})
            desktop.verify(target, old)
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_launcher_normalized_and_unlisted_files_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in desktop.FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"one\ntwo\r\n" if name.endswith(".cmd") else name.encode())
            (root / "samples" / "not-for-publication.csv").write_bytes(b"never included")
            source = desktop.source_bytes(root)
            self.assertEqual(source[desktop.PREFIX + "START_Clotho.cmd"], b"one\r\ntwo\r\n")
            self.assertNotIn(desktop.PREFIX + "samples/not-for-publication.csv", source)

    def test_nonportable_compression_rejected_even_with_exact_payload(self):
        expected = {"demo.txt": b"same"}
        for method in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
            with self.subTest(method=method):
                archive = io.BytesIO()
                with zipfile.ZipFile(archive, "w") as zipped:
                    zipped.writestr("demo.txt", b"same", compress_type=method)
                with zipfile.ZipFile(archive) as zipped:
                    self.assertEqual(zipped.read("demo.txt"), b"same")
                with self.assertRaisesRegex(ValueError, "does not use Store or Deflate"):
                    desktop.verify(archive, expected)

    def test_dos_directory_attribute_rejected_even_with_exact_payload(self):
        expected = {"demo.txt": b"same"}
        archive = io.BytesIO()
        info = zipfile.ZipInfo("demo.txt")
        info.create_system = 0
        info.external_attr = 0x10  # DOS directory, even without a trailing slash.
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(info, b"same")
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            desktop.verify(archive, expected)

    def test_windows_portable_stored_and_deflate_compression_accepted(self):
        expected = {"demo.txt": b"same"}
        for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            with self.subTest(method=method):
                archive = io.BytesIO()
                with zipfile.ZipFile(archive, "w") as zipped:
                    zipped.writestr("demo.txt", b"same", compress_type=method)
                desktop.verify(archive, expected)

    def test_modified_duplicate_and_extra_entries_rejected(self):
        expected = {"demo.txt": b"same"}
        for entries, message in [
            ([("demo.txt", b"diff")], "payload differs"),
            ([("demo.txt", b"same"), ("demo.txt", b"same")], "duplicate paths"),
            ([("demo.txt", b"same"), ("../outside", b"x")], "file list differs"),
            ([], "file list differs"),
        ]:
            with self.subTest(entries=entries):
                archive = io.BytesIO()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    with zipfile.ZipFile(archive, "w") as zipped:
                        for name, data in entries:
                            zipped.writestr(name, data)
                with self.assertRaisesRegex(ValueError, message):
                    desktop.verify(archive, expected)


if __name__ == "__main__":
    unittest.main()
