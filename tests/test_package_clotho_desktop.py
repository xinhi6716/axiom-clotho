import io
from pathlib import Path
import tempfile
import unittest
import warnings
import zipfile

from tools import package_clotho_desktop as desktop


class DesktopPackageTests(unittest.TestCase):
    def test_shipped_zip_matches_allowlisted_sources(self):
        expected = desktop.source_bytes()
        desktop.verify(desktop.DEFAULT_ZIP, expected)
        self.assertEqual(desktop.build(expected), desktop.build(expected))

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
