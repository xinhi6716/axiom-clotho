#!/usr/bin/env python3
"""Build or check the offline Clotho desktop download, using only the stdlib."""

import argparse
import io
import os
from pathlib import Path
import stat
import sys
import tempfile
import zipfile

APP = Path(__file__).resolve().parents[1] / "apps" / "clotho-desktop"
DEFAULT_ZIP = APP / "downloads" / "Clotho_Interactive_Windows.zip"
PREFIX = "Clotho_Interactive/"
STAMP = (2026, 12, 1, 0, 0, 0)  # Fixed ZIP metadata, not build time.
# Keep the download readable by ZIP extractors that support only the common
# Store and Deflate methods. Python's zipfile also reads BZIP2 and LZMA.
PORTABLE_METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
DOS_VOLUME_OR_DIRECTORY = 0x08 | 0x10
# Public assets of these types are text, independent of Git core.autocrlf.
LF_TEXT_SUFFIXES = frozenset({".html", ".js", ".css", ".md", ".ipynb", ".csv"})
# Explicit allowlist: never accidentally bundle a user's CSV or a test artifact.
FILES = (
    "START_Clotho.cmd",
    "index.html",
    "csv3d.js",
    "csv3d.css",
    "rram.html",
    "app.js",
    "model.js",
    "examples.js",
    "README.md",
    "Clotho_CSV_ML_Colab.ipynb",
    "samples/01_rail_active.csv",
    "samples/02_wide_rail.csv",
    "samples/03_interior.csv",
    "samples/04_predict_no_truth.csv",
    "samples/3d_sensor_demo.csv",
    "samples/3d_sweep_demo.csv",
    "samples/Clotho_Practice_Synthetic.csv",
)


def source_bytes(app=APP):
    root = app.resolve()

    def fingerprint(path, name):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or path.resolve() != root / name:
            raise ValueError(f"Package source may not be a symlink: {name}")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Package source is not a regular file: {name}")
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    # Capture all source fingerprints before the first read. An edit to an
    # already-read or not-yet-read source could otherwise mix two versions.
    sources = [(root / name, name, fingerprint(root / name, name)) for name in FILES]
    output = {}
    for path, name, _ in sources:
        contents = path.read_bytes()
        suffix = path.suffix
        if suffix == ".cmd":
            # Keep the Windows launcher CRLF, even with an LF source export.
            contents = contents.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        elif suffix in LF_TEXT_SUFFIXES:
            # Windows checkout may expand these files to CRLF even when their
            # Git blobs are LF. Package the same public text on either platform.
            contents = contents.replace(b"\r\n", b"\n")
        output[PREFIX + name] = contents
    for path, name, before in sources:
        if fingerprint(path, name) != before:
            raise ValueError(f"Package source changed while packaging: {name}")
    return output


def verify(archive, expected):
    with zipfile.ZipFile(archive) as zipped:
        entries = zipped.infolist()
        actual = [entry.filename for entry in entries]
        if len(actual) != len(set(actual)):
            raise ValueError("Archive contains duplicate paths")
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        if missing or extra:
            raise ValueError(f"Archive file list differs: missing={missing}; extra={extra}")
        for entry in entries:
            unix_type = stat.S_IFMT(entry.external_attr >> 16)
            if unix_type not in (0, stat.S_IFREG) or entry.external_attr & DOS_VOLUME_OR_DIRECTORY:
                raise ValueError(f"Archive entry is not a regular file: {entry.filename}")
            if entry.compress_type not in PORTABLE_METHODS:
                raise ValueError(f"Archive entry does not use Store or Deflate: {entry.filename}")
            data = expected[entry.filename]
            if entry.file_size != len(data) or zipped.read(entry) != data:
                raise ValueError(f"Archive payload differs: {entry.filename}")


def build(expected):
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w") as zipped:
        for name, contents in expected.items():
            info = zipfile.ZipInfo(name, date_time=STAMP)
            info.create_system = 3  # Platform-independent metadata.
            zipped.writestr(info, contents, compress_type=zipfile.ZIP_DEFLATED)
    verify(result, expected)
    return result.getvalue()


def publish(path, expected):
    """Validate an on-disk sibling before atomically replacing the destination."""
    if path.is_symlink():
        raise ValueError("Archive output may not be a symlink")
    payload = build(expected)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".part",
            dir=path.parent, delete=False,
        ) as staged:
            temporary = Path(staged.name)
            if path.exists():
                temporary.chmod(stat.S_IMODE(path.stat().st_mode) & 0o777)
            staged.write(payload)
            staged.flush()
            os.fsync(staged.fileno())
        # Close the handle before verifying/replacing, especially on Windows.
        verify(temporary, expected)
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ZIP,
                        help="ZIP to write or verify (default: desktop download)")
    parser.add_argument("--check", action="store_true",
                        help="verify Windows ZIP compatibility, file list and exact payloads without writing")
    args = parser.parse_args()
    try:
        expected = source_bytes()
        if args.check:
            verify(args.output, expected)
        else:
            # Resolve directory aliases only, never the output leaf: otherwise
            # atomic replacement would target a symlink's referent.
            path = args.output.parent.resolve() / args.output.name
            if any(path == (APP / name).resolve() for name in FILES):
                raise ValueError("Output would overwrite a package source")
            publish(path, expected)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"Clotho desktop ZIP: {exc}", file=sys.stderr)
        return 1
    print(f"{'Verified' if args.check else 'Built and verified'} {len(expected)} files: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
