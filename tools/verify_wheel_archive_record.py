#!/usr/bin/env python3
"""Read-only integrity gate for a pinned modern portable wheel archive.

Checks closed membership and RECORD hashes, not publisher identity or installed
RECORD semantics. Narrow release profile: standard single-disk ZIP with
regular portable members, SHA-256/384/512, and no deprecated signature files.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import zipfile
import zlib

if __package__:
    from . import verify_frozen_zip_payload as frozen
else:
    import verify_frozen_zip_payload as frozen

ALGORITHMS = {"sha256": 43, "sha384": 64, "sha512": 86}
URLSAFE = re.compile(r"[A-Za-z0-9_-]+")
DECIMAL_SIZE = re.compile(r"(?:0|[1-9][0-9]{0,8})")


def inventory_limit(file, size):
    tail_size = min(size, frozen.EOCD.size + 65535)
    file.seek(size - tail_size)
    tail = file.read(tail_size)
    idx = tail.rfind(b"PK\x05\x06")
    if idx < 0 or len(tail) - idx < frozen.EOCD.size:
        raise ValueError("missing standard ZIP end record")
    total = frozen.EOCD.unpack_from(tail, idx)[4]
    if not 3 <= total <= frozen.MAX_MEMBERS:
        raise ValueError("invalid wheel member count")
    frozen.preflight_directory(file, size, total)
    return total


def record_rows(raw, record, names):
    if len(raw) > frozen.MAX_MANIFEST:
        raise ValueError("RECORD exceeds byte budget")
    records = {}
    for row in csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True):
        if len(row) != 3:
            raise ValueError("RECORD must have exactly three CSV columns")
        name, hashed, size = row
        if name not in names or name in records:
            raise ValueError("unknown or duplicate RECORD member")
        if name == record:
            if hashed or size:
                raise ValueError("RECORD must leave its own hash and size blank")
            records[name] = None
            continue
        algo, sep, digest = hashed.partition("=")
        if (not sep or algo not in ALGORITHMS or len(digest) != ALGORITHMS[algo]
            or not URLSAFE.fullmatch(digest) or not DECIMAL_SIZE.fullmatch(size)):
            raise ValueError(f"invalid or unsupported RECORD hash/size at {name!r}")
        decoded = base64.urlsafe_b64decode(digest + "=" * ((-len(digest)) % 4))
        if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != digest:
            raise ValueError(f"noncanonical RECORD digest at {name!r}")
        records[name] = (algo, decoded, int(size))
    if records.keys() != names:
        raise ValueError("RECORD roster must equal all wheel members")
    return records


def inventory(zipped, expected_count):
    records = {}
    roots, dirs, names = set(), set(), {}
    payload = 0
    if len(zipped.infolist()) != expected_count:
        raise ValueError("actual wheel member count differs from directory end record")
    for info in zipped.infolist():
        name = info.orig_filename
        parts = frozen.portable_name(name)
        for i in range(1, len(parts) + 1):
            fragment = "/".join(parts[:i])
            if names.setdefault(fragment.lower(), fragment) != fragment:
                raise ValueError("ambiguous portable member case")
            if i < len(parts):
                dirs.add(fragment)
        if parts[0].endswith(".dist-info"):
            roots.add(parts[0])
        if name in records:
            raise ValueError("duplicate wheel member")
        if (info.filename != name or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)
            or info.external_attr & 0x18 or info.flag_bits & 1
            or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise ValueError(f"not a portable regular wheel member: {name!r}")
        if not 0 <= info.file_size <= frozen.MAX_PAYLOAD - payload:
            raise ValueError("wheel exceeds uncompressed size budget")
        payload += info.file_size
        records[name] = info
    if dirs.intersection(records) or len(roots) != 1:
        raise ValueError("wheel needs one unambiguous .dist-info root and portable file paths")
    root, = roots
    required = {root + "/" + n for n in ("RECORD", "METADATA", "WHEEL")}
    if not required.issubset(records) or any(root + "/" + n in records for n in ("RECORD.jws", "RECORD.p7s")):
        raise ValueError("missing wheel metadata or unsupported legacy RECORD signature")
    return records, root


def verify(path, expected_sha256):
    if not frozen.SHA.fullmatch(expected_sha256):
        raise ValueError("invalid expected SHA-256")
    with frozen.open_regular(path) as file:
        before = os.fstat(file.fileno())
        if not 0 < before.st_size <= frozen.MAX_ARCHIVE:
            raise ValueError("wheel exceeds archive byte budget or is empty")
        observed = hashlib.sha256()
        remaining = before.st_size
        while remaining:
            block = file.read(min(remaining, frozen.BLOCK))
            if not block:
                raise ValueError("wheel became shorter while pinning")
            remaining -= len(block)
            observed.update(block)
        if file.read(1):
            raise ValueError("wheel grew while pinning")
        if observed.hexdigest() != expected_sha256:
            raise ValueError("external wheel SHA-256 mismatch")
        expected_count = inventory_limit(file, before.st_size)
        with zipfile.ZipFile(file) as zipped:
            infos, root = inventory(zipped, expected_count)
            record = root + "/RECORD"
            with zipped.open(infos[record]) as stream:
                rows = record_rows(stream.read(frozen.MAX_MANIFEST + 1), record, infos.keys())
            for member, value in rows.items():
                if member == record:
                    continue
                algo, digest, size = value
                if infos[member].file_size != size:
                    raise ValueError(f"RECORD size differs at {member!r}")
                hashed = hashlib.new(algo)
                with zipped.open(infos[member]) as stream:
                    remaining = size
                    while remaining:
                        block = stream.read(min(remaining, frozen.BLOCK))
                        if not block:
                            raise ValueError(f"short member at {member!r}")
                        remaining -= len(block)
                        hashed.update(block)
                    if stream.read(1):
                        raise ValueError(f"long member at {member!r}")
                if hashed.digest() != digest:
                    raise ValueError(f"RECORD digest differs at {member!r}")
        after = os.fstat(file.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise ValueError("wheel changed during verification")
    return {"status": "VERIFIED_ARCHIVE_RECORD", "wheel_sha256": expected_sha256,
            "files": len(infos), "verified_record_digests": len(infos) - 1, "dist_info": root}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--expected-wheel-sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.wheel, args.expected_wheel_sha256), sort_keys=True))
    except (OSError, RuntimeError, ValueError, csv.Error, zipfile.BadZipFile, zlib.error) as exc:
        parser.exit(2, f"Wheel archive verification failed: {exc}\n")


if __name__ == "__main__":
    main()
