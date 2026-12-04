#!/usr/bin/env python3
"""Compare independently pinned wheel rebuilds without installing or extracting.

Logical equality means identical regular-member names and SHA-256 hashes,
including dist-info files. ZIP timestamps, ordering, compression, ownership
and permissions are not part of that comparison. This is not a RECORD,
publisher, or build-environment verification.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import zipfile
import zlib

if __package__:
    from . import verify_frozen_zip_payload as bounded
else:
    import verify_frozen_zip_payload as bounded


def read_digest(stream, size):
    digest = sha256()
    remaining = size
    while remaining:
        block = stream.read(min(remaining, bounded.BLOCK))
        if not block:
            raise ValueError("unexpected end of data")
        digest.update(block)
        remaining -= len(block)
    if stream.read(1):
        raise ValueError("data exceeds declared size")
    return digest.hexdigest()


def directory_count(stream, size):
    stream.seek(max(0, size - bounded.EOCD.size - 65535))
    tail = stream.read(bounded.EOCD.size + 65535)
    end = tail.rfind(b"PK\x05\x06")
    if end < 0 or len(tail) - end < bounded.EOCD.size:
        raise zipfile.BadZipFile("missing standard ZIP end record")
    count = bounded.EOCD.unpack_from(tail, end)[4]
    if not 1 <= count <= bounded.MAX_MEMBERS:
        raise ValueError("directory member count outside configured bounds")
    bounded.preflight_directory(stream, size, count)
    return count


def inventory(stream, count):
    files, implicit_directories, path_case = {}, set(), {}
    size_used = 0
    with zipfile.ZipFile(stream) as archive:
        infos = archive.infolist()
        if len(infos) != count:
            raise ValueError("ZIP directory member count differs from end record")
        for info in infos:
            name = info.orig_filename
            parts = bounded.portable_name(name)
            if name in files:
                raise ValueError(f"duplicate archive member: {name!r}")
            for i in range(1, len(parts) + 1):
                prefix = "/".join(parts[:i])
                if path_case.setdefault(prefix.lower(), prefix) != prefix:
                    raise ValueError("member paths have ambiguous case")
                if i < len(parts):
                    implicit_directories.add(prefix)
            unix_type = stat.S_IFMT(info.external_attr >> 16)
            if (name != info.filename or unix_type not in (0, stat.S_IFREG)
                or info.external_attr & 0x18 or info.flag_bits & 1
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                raise ValueError(f"not a portable regular wheel member: {name!r}")
            size_used += info.file_size
            if size_used > bounded.MAX_PAYLOAD:
                raise ValueError("wheel exceeds uncompressed byte budget")
            files[name] = info
        if files.keys() & implicit_directories:
            raise ValueError("file path is also a directory prefix")
        dist_roots = {name.split("/")[0] for name in files
                      if name.split("/")[0].endswith(".dist-info")}
        if len(dist_roots) != 1:
            raise ValueError("expected exactly one wheel metadata directory")
        dist_root = next(iter(dist_roots))
        if any(f"{dist_root}/{member}" not in files for member in ("WHEEL", "METADATA", "RECORD")):
            raise ValueError("expected WHEEL, METADATA and RECORD archive members")
        payload = {}
        for name, info in sorted(files.items()):
            with archive.open(info) as member:
                payload[name] = (info.file_size, read_digest(member, info.file_size))
    return payload


def read_wheel(path, expected_sha):
    if not bounded.SHA.fullmatch(expected_sha):
        raise ValueError("expected a lower-case SHA-256 pin")
    with bounded.open_regular(path) as stream:
        before = os.fstat(stream.fileno())
        if not 0 < before.st_size <= bounded.MAX_ARCHIVE:
            raise ValueError("wheel archive exceeds file byte bounds")
        actual = read_digest(stream, before.st_size)
        if actual != expected_sha:
            raise ValueError(f"wheel SHA-256 does not match pin: {path}")
        files = inventory(stream, directory_count(stream, before.st_size))
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_ctime_ns, before.st_mtime_ns) != (
                after.st_size, after.st_ctime_ns, after.st_mtime_ns):
            raise ValueError("wheel changed during comparison")
    return actual, files


def compare(left, left_sha, right, right_sha):
    sha_left, files_left = read_wheel(left, left_sha)
    sha_right, files_right = read_wheel(right, right_sha)
    left_only = sorted(files_left.keys() - files_right.keys())
    right_only = sorted(files_right.keys() - files_left.keys())
    changed = sorted(name for name in files_left.keys() & files_right.keys()
                     if files_left[name] != files_right[name])
    same_raw = sha_left == sha_right
    same_payload = not (left_only or right_only or changed)
    if same_raw and not same_payload:
        raise ValueError("identical archive pins produced inconsistent member inventories")
    status = ("BITWISE_IDENTICAL" if same_raw else
              "SAME_MEMBER_BYTES_NOT_BITWISE" if same_payload else "MEMBER_BYTES_DIFFER")
    return {"scope": "WHEEL_MEMBER_SHA256_COMPARE_NOT_RECORD_OR_PROVENANCE",
            "status": status, "bitwise_equal": same_raw, "logical_member_equal": same_payload,
            "left_sha256": sha_left, "right_sha256": sha_right,
            "left_member_count": len(files_left), "right_member_count": len(files_right),
            "left_only": left_only, "right_only": right_only, "changed": changed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument(side, type=Path)
        parser.add_argument(f"--expected-{side}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(args.left, args.expected_left_sha256, args.right, args.expected_right_sha256)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, zlib.error) as exc:
        parser.exit(2, f"wheel rebuild comparison unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["logical_member_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
