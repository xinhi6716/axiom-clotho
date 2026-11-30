"""Verify real source archives retain runnable examples and validation tools."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = "rust/clotho-core/examples"
DOCUMENTED_EXAMPLE = f"{EXAMPLES}/knn_process.rs"


class SourceDistributionRustExamplesTests(unittest.TestCase):
    def test_source_archive_retains_exact_rust_example_and_tool_sources(self):
        try:
            installed = version("setuptools")
        except PackageNotFoundError:
            self.skipTest("source archive test needs the project's setuptools build backend")
        match = re.match(r"(\d+)\.(\d+)\.(\d+)", installed)
        if match is None or tuple(map(int, match.groups())) < (77, 0, 3):
            self.skipTest("source archive test needs setuptools >= 77.0.3")

        self.assertTrue((ROOT / DOCUMENTED_EXAMPLE).is_file())
        paths = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / EXAMPLES).rglob("*.rs")
            if path.is_file()
        }
        tools = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "tools").glob("*.py")
            if path.is_file()
        } | {"tools/doc_version_contract.json"}
        self.assertIn("tools/check_installed_smoke.py", tools)
        self.assertIn("tools/preflight_rram_thermal_coverage.py", tools)
        # Build in a disposable copy; the backend writes egg-info in its source.
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "source"
            shutil.copytree(ROOT, source, ignore=shutil.ignore_patterns(
                ".git", ".venv", "venv", "dist", "build", "target",
                "*.egg-info", "__pycache__", ".pytest_cache",
            ))
            archive_dir = work / "dist"
            archive_dir.mkdir()
            built = subprocess.run(
                [sys.executable, "-I", "-c",
                 "import sys; from setuptools.build_meta import build_sdist; build_sdist(sys.argv[1])",
                 str(archive_dir)],
                cwd=source, capture_output=True, text=True, check=False, timeout=90,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            archives = list(archive_dir.glob("*.tar.gz"))
            self.assertEqual(len(archives), 1)
            with tarfile.open(archives[0], "r:gz") as archive:
                files = {
                    member.name.partition("/")[2]: member
                    for member in archive.getmembers()
                    if member.isfile()
                }
                self.assertEqual(
                    {name for name in files if name.startswith(EXAMPLES + "/")},
                    paths,
                )
                self.assertEqual(
                    {name for name in files if name.startswith("tools/")},
                    tools,
                )
                for name in sorted(paths | tools):
                    with self.subTest(path=name), archive.extractfile(files[name]) as file:
                        self.assertEqual(file.read(), (ROOT / name).read_bytes())
                self.assertTrue({"rust/Cargo.toml", "rust/Cargo.lock",
                                 "rust/clotho-core/Cargo.toml"} <= files.keys())


if __name__ == "__main__":
    unittest.main()
