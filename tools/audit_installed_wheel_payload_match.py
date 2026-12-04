#!/usr/bin/env python3
"""Compare exact pinned wheel package payload bytes with an explicit install root.

Select top-level package names; this does not import the wheel, run scripts,
scan other distributions, or assert provenance. Installed RECORD membership,
when requested, is a scoped index assertion only. Generated scripts, bytecode
and other install files not explicitly distributed in a selected wheel package
are outside the comparison.
"""
import argparse
import csv
from hashlib import sha256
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
    from .build_frozen_zip_payload import below, directory, open_source, require_descriptor_support
else:
    import verify_frozen_zip_payload as frozen
    from build_frozen_zip_payload import below, directory, open_source, require_descriptor_support

PACKAGE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,79}")
MAX_INDEX = 2 * 1024**2
MAX_SELECTED_BYTES = 128 * 1024**2


def snapshot(file):
    s = os.fstat(file.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def digest(file, size):
    h = sha256()
    remain = size
    while remain:
        b = file.read(min(remain, frozen.BLOCK))
        if not b:
            raise ValueError("file is shorter than its declared length")
        h.update(b)
        remain -= len(b)
    if file.read(1):
        raise ValueError("file is longer than its declared length")
    return h.hexdigest()


def archive_count(file, size):
    n = min(size, frozen.EOCD.size + 65535)
    file.seek(size - n)
    tail = file.read(n)
    index = tail.rfind(b"PK\x05\x06")
    if index < 0 or len(tail) - index < frozen.EOCD.size:
        raise zipfile.BadZipFile("missing standard ZIP end record")
    count = frozen.EOCD.unpack_from(tail, index)[4]
    if not 1 <= count <= frozen.MAX_MEMBERS:
        raise ValueError("wheel member count exceeds audit budget")
    frozen.preflight_directory(file, size, count)
    return count


def index_members(root_fd, record, selected):
    parts = frozen.portable_name(record)
    try:
        with below(root_fd, parts[:-1]) as parent, open_source(parent, parts[-1]) as file:
            raw = file.read(MAX_INDEX + 1)
    except FileNotFoundError:
        return set()
    if len(raw) > MAX_INDEX:
        raise ValueError("installed RECORD exceeds audit budget")
    seen = set()
    for row in csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True):
        if len(row) != 3 or not row[0]:
            raise ValueError("malformed installed RECORD")
        if row[0] in selected:
            if row[0] in seen:
                raise ValueError("duplicate selected installed RECORD path")
            seen.add(row[0])
    return seen


def compare_file(root_fd, name, size, expected):
    parts = frozen.portable_name(name)
    result = {"path": name, "expected_size": size, "expected_sha256": expected,
              "installed_size": None, "installed_sha256": None}
    try:
        with below(root_fd, parts[:-1]) as parent, open_source(parent, parts[-1]) as file:
            s = snapshot(file)
            if s[2] != size:
                return {**result, "installed_size": s[2], "status": "SIZE_MISMATCH"}
            actual = digest(file, size)
            if s != snapshot(file):
                return {**result, "status": "UNSTABLE"}
    except FileNotFoundError:
        return {**result, "status": "MISSING"}
    except (ValueError, OSError):
        return {**result, "status": "NOT_REGULAR_OR_UNREADABLE"}
    return {**result, "installed_size": size, "installed_sha256": actual,
            "status": "MATCH" if actual == expected else "SHA256_MISMATCH"}


def audit(wheel, expected_sha, site_packages, packages, require_installed_index=False):
    require_descriptor_support()
    if (not 1 <= len(packages) <= 32 or len(packages) != len({p.lower() for p in packages})
        or any(not PACKAGE.fullmatch(p) for p in packages)):
        raise ValueError("choose distinct top-level package names")
    chosen = set(packages)
    chosen_folded = {p.lower() for p in packages}
    present = set()
    expected = {}
    records = []
    with frozen.open_regular(wheel) as file:
        s = snapshot(file)
        size = s[2]
        if not 0 < size <= frozen.MAX_ARCHIVE or not frozen.SHA.fullmatch(expected_sha):
            raise ValueError("wheel is not bounded or expected SHA-256 is invalid")
        if digest(file, size) != expected_sha:
            raise ValueError("wheel SHA-256 mismatch")
        count = archive_count(file, size)
        budget = MAX_SELECTED_BYTES
        with zipfile.ZipFile(file) as archive:
            infos = archive.infolist()
            names = [i.orig_filename for i in infos]
            if len(infos) != count or len(set(names)) != count:
                raise ValueError("duplicate or inconsistent wheel inventory")
            normalized_paths = {}
            files, dirs = set(), set()
            for info in infos:
                name = info.orig_filename
                head, sep, tail = name.partition("/")
                if head.endswith(".dist-info") and tail == "RECORD":
                    records.append(name)
                if head not in chosen:
                    if head.lower() in chosen_folded:
                        raise ValueError("case-ambiguous selected wheel package")
                    continue
                parts = frozen.portable_name(name.rstrip("/") if info.is_dir() else name)
                for idx in range(1, len(parts) + 1):
                    prefix = "/".join(parts[:idx])
                    if normalized_paths.setdefault(prefix.lower(), prefix) != prefix:
                        raise ValueError("case-ambiguous selected wheel paths")
                    (dirs if idx < len(parts) or info.is_dir() else files).add(prefix)
                if info.is_dir():
                    continue
                if not sep:
                    raise ValueError("selected package is not a directory")
                mode = stat.S_IFMT(info.external_attr >> 16)
                if (info.filename != name or mode not in (0, stat.S_IFREG)
                    or info.external_attr & 0x18 or info.flag_bits & 1
                    or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("invalid selected wheel member")
                if not 0 <= info.file_size <= budget:
                    raise ValueError("selected wheel payload exceeds byte budget")
                budget -= info.file_size
                with archive.open(info) as member:
                    expected[name] = (info.file_size, digest(member, info.file_size))
                present.add(head)
            if files & dirs:
                raise ValueError("selected wheel path is both a file and a directory")
        if s != snapshot(file):
            raise ValueError("wheel changed while being audited")
    if present != chosen:
        raise ValueError("wheel lacks selected package file(s): " + ", ".join(sorted(chosen - present)))
    if require_installed_index and len(records) != 1:
        raise ValueError("wheel has no unique top-level distribution RECORD")
    with directory(site_packages) as root_fd:
        indexed = index_members(root_fd, records[0], expected) if require_installed_index else None
        results = []
        for name in sorted(expected):
            r = compare_file(root_fd, name, *expected[name])
            r["installed_record_membership"] = None if indexed is None else name in indexed
            results.append(r)
    ok = all(r["status"] == "MATCH" and r["installed_record_membership"] is not False
             for r in results)
    return {"scope": "EXACT_WHEEL_TO_INSTALLED_SELECTED_PACKAGE_BYTES_NOT_PROVENANCE",
            "status": "MATCH" if ok else "HOLD", "wheel_sha256": expected_sha,
            "packages": sorted(chosen), "requires_installed_record": require_installed_index,
            "files": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("site_packages", type=Path)
    parser.add_argument("--expected-wheel-sha256", required=True)
    parser.add_argument("--package", action="append", required=True)
    parser.add_argument("--require-installed-index", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = audit(args.wheel, args.expected_wheel_sha256, args.site_packages,
                       args.package, args.require_installed_index)
    except (OSError, RuntimeError, ValueError, csv.Error, zipfile.BadZipFile, zlib.error) as exc:
        parser.exit(2, f"installed payload audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["status"] == "MATCH" else 1


if __name__ == "__main__":
    raise SystemExit(main())
