#!/usr/bin/env python3
"""Verify a closed-world ZIP against an independently pinned JSON manifest.

This checks membership, size and SHA-256 without extracting anything. A digest
from the ZIP's sender is not independent evidence of the intended manifest.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import zipfile
import zlib

FORMAT = "FROZEN_ZIP_PAYLOAD_V1"
MAX_MANIFEST = 2 * 1024**2
MAX_ARCHIVE = 512 * 1024**2
MAX_PAYLOAD = 512 * 1024**2
MAX_MEMBERS = 4096
MAX_CENTRAL_DIRECTORY = 2 * 1024**2
EOCD = struct.Struct("<4s4H2IH")
BLOCK = 1024**2
SHA = re.compile(r"[0-9a-f]{64}")
PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL", *(
    f"{kind}{n}" for kind in ("COM", "LPT") for n in range(10)
)}


def unique_keys(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate manifest key")
        result[k] = v
    return result


def portable_name(value):
    if type(value) is not str or len(value) > 240:
        raise ValueError("invalid portable member name")
    parts = value.split("/")
    if any(not PART.fullmatch(p) or p.endswith(".")
           or p.split(".")[0].upper() in WINDOWS_DEVICES for p in parts):
        raise ValueError(f"invalid portable member name: {value!r}")
    return parts


def entries_from_manifest(raw, expected_digest):
    if not SHA.fullmatch(expected_digest) or hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("manifest SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
    if type(doc) is not dict or doc.keys() != {"format", "files"} or doc["format"] != FORMAT:
        raise ValueError("invalid ZIP manifest schema")
    files = doc["files"]
    if type(files) is not list or not 1 <= len(files) <= MAX_MEMBERS:
        raise ValueError("invalid manifest member count")
    entries, file_paths, dirs, canonical = {}, set(), set(), {}
    total = 0
    for row in files:
        if type(row) is not dict or row.keys() != {"path", "size_bytes", "sha256"}:
            raise ValueError("invalid manifest entry schema")
        name, size, digest = row["path"], row["size_bytes"], row["sha256"]
        parts = portable_name(name)
        for i in range(1, len(parts)+1):
            path = "/".join(parts[:i])
            if canonical.setdefault(path.lower(), path) != path:
                raise ValueError("member paths have ambiguous case")
            (dirs if i < len(parts) else file_paths).add(path)
        if name in entries:
            raise ValueError("duplicate manifest member")
        if type(size) is not int or not 0 <= size <= MAX_PAYLOAD - total:
            raise ValueError("manifest exceeds uncompressed byte budget or has invalid size")
        if type(digest) is not str or not SHA.fullmatch(digest):
            raise ValueError("invalid member SHA-256")
        entries[name] = (size, digest)
        total += size
    if dirs & file_paths:
        raise ValueError("file path is also a directory prefix")
    return entries, total


def open_regular(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0)
                 | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("expected a regular file")
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def preflight_directory(file, size, expected_members):
    # Use standard single-disk ZIP only. Bound central-directory allocation
    # before ZipFile parses it (checking infolist afterwards is too late).
    tail_offset = max(0, size - EOCD.size - 65535)
    file.seek(tail_offset)
    tail = file.read(size - tail_offset)
    index = tail.rfind(b"PK\x05\x06")
    if index < 0 or len(tail) - index < EOCD.size:
        raise zipfile.BadZipFile("missing standard ZIP end record")
    _, disk, dir_disk, on_disk, total, nbytes, offset, comment = EOCD.unpack_from(tail, index)
    if (disk or dir_disk or on_disk != total or total != expected_members
        or nbytes > MAX_CENTRAL_DIRECTORY or offset + nbytes != tail_offset + index
        or EOCD.size + comment != len(tail) - index):
        raise ValueError("unsupported or out-of-budget ZIP directory")


def verify(manifest, expected_digest, archive):
    with open_regular(manifest) as file:
        raw = file.read(MAX_MANIFEST + 1)
    if len(raw) > MAX_MANIFEST:
        raise ValueError("manifest exceeds byte budget")
    entries, total = entries_from_manifest(raw, expected_digest)
    with open_regular(archive) as file:
        before = os.fstat(file.fileno())
        if not 0 < before.st_size <= MAX_ARCHIVE:
            raise ValueError("archive is not a bounded regular file")
        preflight_directory(file, before.st_size, len(entries))
        with zipfile.ZipFile(file) as zipped:
            infos = zipped.infolist()
            if len(infos) != len(entries):
                raise ValueError("archive member count differs from manifest")
            physical = [info.orig_filename for info in infos]
            if len(set(physical)) != len(physical) or set(physical) != entries.keys():
                raise ValueError("archive members must equal manifest exactly once")
            for info in infos:
                name = info.orig_filename
                size, digest = entries[name]
                unix_type = stat.S_IFMT(info.external_attr >> 16)
                if (info.filename != name or unix_type not in (0, stat.S_IFREG)
                    or info.external_attr & 0x18 or info.flag_bits & 1
                    or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError(f"not a portable regular ZIP member: {name!r}")
                if info.file_size != size:
                    raise ValueError(f"member size differs: {name!r}")
                observed = hashlib.sha256()
                with zipped.open(info) as stream:
                    remaining = size
                    while remaining:
                        block = stream.read(min(BLOCK, remaining))
                        if not block:
                            raise ValueError(f"truncated member: {name!r}")
                        remaining -= len(block)
                        observed.update(block)
                    if stream.read(1):
                        raise ValueError(f"oversized member: {name!r}")
                if observed.hexdigest() != digest:
                    raise ValueError(f"member SHA-256 differs: {name!r}")
        after = os.fstat(file.fileno())
        if (before.st_size, before.st_ctime_ns, before.st_mtime_ns) != (
            after.st_size, after.st_ctime_ns, after.st_mtime_ns
        ):
            raise ValueError("archive changed during verification")
    return {"status": "VERIFIED", "manifest_sha256": expected_digest,
            "files": len(entries), "payload_bytes": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expect-manifest-sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.manifest, args.expect_manifest_sha256, args.archive),
                         sort_keys=True))
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
        parser.exit(2, f"ZIP verification failed: {exc}\n")


if __name__ == "__main__":
    main()
