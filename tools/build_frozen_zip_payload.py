#!/usr/bin/env python3
"""Build a portable ZIP from only the files named by a pinned manifest.

Source reads require POSIX no-follow directory descriptors. The destination
parent is a caller-controlled directory, and an existing output is never
replaced. ZIP payload and metadata are deterministic; no original filesystem
times, owner, or permissions enter the archive.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import tempfile
import zipfile

if __package__:
    from . import verify_frozen_zip_payload as frozen
else:
    import verify_frozen_zip_payload as frozen

FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def require_descriptor_support():
    if not (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
            and hasattr(os, "O_NONBLOCK") and os.open in os.supports_dir_fd):
        raise OSError("source no-follow directory descriptors are unavailable")


@contextmanager
def below(parent_fd, subdirs):
    fd = os.dup(parent_fd)
    try:
        for component in subdirs:
            next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd
    finally:
        os.close(fd)


@contextmanager
def directory(path):
    path = Path(path).absolute()
    if ".." in path.parts:
        raise ValueError("source directory path must not contain '..'")
    initial = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with below(initial, path.parts[1:]) as fd:
            yield fd
    finally:
        os.close(initial)


@contextmanager
def open_source(parent_fd, name):
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent_fd)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"not a regular source file: {name!r}")
        yield stream


def add_file(archive, root_fd, name, size, expected_sha):
    parts = frozen.portable_name(name)
    with below(root_fd, parts[:-1]) as parent_fd, open_source(parent_fd, parts[-1]) as source:
        if os.fstat(source.fileno()).st_size != size:
            raise ValueError(f"source size differs from manifest: {name!r}")
        info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
        info.create_system = 3
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        info.compress_type = zipfile.ZIP_STORED
        info.file_size = size
        seen = sha256()
        with archive.open(info, "w") as member:
            remaining = size
            while remaining:
                block = source.read(min(frozen.BLOCK, remaining))
                if not block:
                    raise ValueError(f"truncated source file: {name!r}")
                remaining -= len(block)
                seen.update(block)
                member.write(block)
            if source.read(1):
                raise ValueError(f"oversized source file: {name!r}")
        if seen.hexdigest() != expected_sha:
            raise ValueError(f"source SHA-256 differs from manifest: {name!r}")


def build(manifest, expected_sha, source_root, output):
    require_descriptor_support()
    manifest, output = Path(manifest), Path(output)
    with directory(manifest.parent) as parent_fd, open_source(parent_fd, manifest.name) as source:
        raw = source.read(frozen.MAX_MANIFEST + 1)
    if len(raw) > frozen.MAX_MANIFEST:
        raise ValueError("manifest exceeds byte budget")
    entries, payload_bytes = frozen.entries_from_manifest(raw, expected_sha)
    names = sorted(entries)
    # Stored members have 30-byte local and 46-byte central headers,
    # plus the name in both. No extra fields, descriptors, or comments.
    central_bytes = sum(46 + len(n) for n in names)
    archive_bytes = payload_bytes + central_bytes + sum(30 + len(n) for n in names) + frozen.EOCD.size
    if central_bytes > frozen.MAX_CENTRAL_DIRECTORY or archive_bytes > frozen.MAX_ARCHIVE:
        raise ValueError("stored ZIP exceeds archive byte budget")

    if os.path.lexists(output):
        raise FileExistsError(f"refusing to replace output: {output}")
    with tempfile.TemporaryDirectory(prefix=".clotho-zip-", dir=output.parent) as tmp:
        snapshot = Path(tmp) / "manifest.json"
        snapshot.write_bytes(raw)
        candidate = Path(tmp) / "candidate.zip"
        with directory(source_root) as root_fd, zipfile.ZipFile(candidate, "x",
                compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
            for name in names:
                add_file(archive, root_fd, name, *entries[name])
        if candidate.stat().st_size != archive_bytes:
            raise RuntimeError("unexpected ZIP metadata or size")
        verified = frozen.verify(snapshot, expected_sha, candidate)
        archive_hash = sha256()
        with candidate.open("rb") as completed:
            for block in iter(lambda: completed.read(frozen.BLOCK), b""):
                archive_hash.update(block)
        # A same-filesystem hard link publishes complete verified bytes
        # atomically and still fails if a destination appeared during build.
        os.link(candidate, output)
    return {**verified, "status": "BUILT_AND_VERIFIED",
            "archive_bytes": archive_bytes, "archive_sha256": archive_hash.hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expect-manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = build(args.manifest, args.expect_manifest_sha256, args.source_root, args.output)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        parser.exit(2, f"ZIP build failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
