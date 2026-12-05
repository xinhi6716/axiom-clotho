import io
from pathlib import Path
import subprocess
import sys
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

    def test_cli_build_refuses_output_symlink_without_modifying_target(self):
        for exists in (True, False):
            with self.subTest(target_exists=exists), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                output = root / "distribution.zip"
                target = root / "unrelated.txt"
                if exists:
                    target.write_bytes(b"keep these unrelated bytes")
                try:
                    output.symlink_to(target)
                except (NotImplementedError, OSError) as exc:
                    self.skipTest(f"No symlink support: {exc}")
                result = subprocess.run(
                    [sys.executable, str(Path(desktop.__file__)), "--output", str(output)],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("output may not be a symlink", result.stderr)
                self.assertTrue(output.is_symlink())
                if exists:
                    self.assertEqual(target.read_bytes(), b"keep these unrelated bytes")
                else:
                    self.assertFalse(target.exists())

    def test_cli_check_can_read_archive_via_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "distribution.zip"
            try:
                output.symlink_to(desktop.DEFAULT_ZIP)
            except (NotImplementedError, OSError) as exc:
                self.skipTest(f"No symlink support: {exc}")
            result = subprocess.run(
                [sys.executable, str(Path(desktop.__file__)), "--check", "--output", str(output)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertTrue(output.is_symlink())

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

    def test_text_eol_checkout_does_not_change_payload_or_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "lf", root / "crlf"
            for name in desktop.FILES:
                for app, newline in ((first, b"\n"), (second, b"\r\n")):
                    file = app / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(name.encode() + newline + b"tail" + newline)
            expected = desktop.source_bytes(first)
            actual = desktop.source_bytes(second)
            self.assertEqual(actual, expected)
            self.assertEqual(desktop.build(expected), desktop.build(actual))
            self.assertTrue(actual[desktop.PREFIX + "index.html"].endswith(b"tail\n"))
            self.assertTrue(actual[desktop.PREFIX + "START_Clotho.cmd"].endswith(b"tail\r\n"))

    def test_future_binary_and_lone_cr_not_normalized(self):
        names = ("data.dat", "README.md")
        with tempfile.TemporaryDirectory() as tmp, patch.object(desktop, "FILES", names):
            root = Path(tmp)
            (root / "data.dat").write_bytes(b"\x00\r\n\r")
            (root / "README.md").write_bytes(b"one\r\ntwo\r")
            payload = desktop.source_bytes(root)
            self.assertEqual(payload[desktop.PREFIX + "data.dat"], b"\x00\r\n\r")
            self.assertEqual(payload[desktop.PREFIX + "README.md"], b"one\ntwo\r")

    def test_sources_changed_during_read_are_not_published_as_mixed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(desktop, "FILES", ("page.html", "ui.js")):
            root = Path(tmp)
            first = root / "page.html"
            second = root / "ui.js"
            first.write_bytes(b"version 1")
            second.write_bytes(b"version 1")
            read_bytes = Path.read_bytes

            def read_with_concurrent_edit(path):
                if path == second:
                    first.write_bytes(b"revised HTML")
                    second.write_bytes(b"revised script")
                return read_bytes(path)

            self.assertEqual(desktop.source_bytes(root), {
                desktop.PREFIX + "page.html": b"version 1",
                desktop.PREFIX + "ui.js": b"version 1",
            })
            with patch.object(Path, "read_bytes", read_with_concurrent_edit):
                with self.assertRaisesRegex(ValueError, "changed while packaging: page.html"):
                    desktop.source_bytes(root)

    def test_nonregular_source_rejected_before_attempting_read(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(desktop, "FILES", ("index.html",)):
            root = Path(tmp)
            (root / "index.html").mkdir()
            with patch.object(Path, "read_bytes", side_effect=AssertionError("must not open a nonregular path")):
                with self.assertRaisesRegex(ValueError, "not a regular file: index.html"):
                    desktop.source_bytes(root)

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
