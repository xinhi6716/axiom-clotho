#!/usr/bin/env python3
"""Audit ZIP directory/filename sweep labels, without opening any member.

Plan: {root, expected_ordinals, location_kind, ordinal_marker}. A sweep is a
visible CSV strictly beneath the root in a location directory. LITERAL_ID
compares the immediate directory basename to the filename prefix before the
ordinal marker. DIAMETER_XY compares one bounded "<d>um(<x>,<y>)" token in
each, ignoring other label text. Full relative directory paths group declared
locations; neither rule certifies physical ID, units, content, or chronology.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import struct
import zipfile

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded

MAX_ARCHIVE = 128 * 1024 * 1024
MAX_EXPANDED = 512 * 1024 * 1024
MAX_MEMBER = 128 * 1024 * 1024
MAX_ENTRIES = 12000
MAX_DIRECTORY = 8 * 1024 * 1024
MARKER = re.compile(r"[_-][A-Za-z][A-Za-z0-9_-]{0,19}")
ORDINAL = re.compile(r"([1-9][0-9]{0,5})(?:[_-][A-Za-z0-9][A-Za-z0-9_.-]{0,79})?")
COORD = re.compile(r"(?<![0-9])([0-9]{1,6})um\((-?[0-9]{1,9}),(-?[0-9]{1,9})\)")
PIN = re.compile(r"[0-9a-f]{64}")


def parts(name, directory=False):
    if (type(name) is not str or not name or len(name) > 1024
            or any(ord(c) < 32 or 127 <= ord(c) <= 159 or c in "\\:" for c in name)):
        raise ValueError("unsafe ZIP path")
    elems = (name[:-1] if directory and name.endswith("/") else name).split("/")
    if len(elems) > 48 or any(e in ("", ".", "..") or len(e) > 255 for e in elems):
        raise ValueError("unsafe ZIP path")
    return elems


def schema(plan):
    if type(plan) is not dict or plan.keys() != {
            "root", "expected_ordinals", "location_kind", "ordinal_marker"}:
        raise ValueError("unexpected sweep audit plan fields")
    root = parts(plan["root"])
    seq = plan["expected_ordinals"]
    if (type(seq) is not list or not 1 <= len(seq) <= 1000
            or any(type(i) is not int or not 1 <= i <= 999999 for i in seq)
            or len(set(seq)) != len(seq)):
        raise ValueError("expected_ordinals must be unique positive integers")
    marker, kind = plan["ordinal_marker"], plan["location_kind"]
    if type(marker) is not str or not MARKER.fullmatch(marker):
        raise ValueError("invalid literal ordinal marker")
    if kind not in ("LITERAL_ID", "DIAMETER_XY"):
        raise ValueError("invalid location kind")
    return root, set(seq), kind, marker


def label(name, kind):
    if kind == "LITERAL_ID":
        return name or None
    matches = COORD.findall(name)
    if len(matches) != 1:
        return None
    d, x, y = map(int, matches[0])
    return [d, x, y] if d > 0 else None


def audit(archive, plan):
    root, expected, kind, marker = schema(plan)
    entries = archive.infolist()
    if len(entries) > MAX_ENTRIES:
        raise ValueError("ZIP entry budget exceeded")
    names, expanded = Counter(), 0
    malformed, conflicts, by_dir = [], [], defaultdict(Counter)
    csvs = 0
    for info in entries:
        name = info.orig_filename
        elems = parts(name, directory=info.is_dir())
        names[name] += 1
        mode = stat.S_IFMT(info.external_attr >> 16) if info.create_system == 3 else 0
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or (
                mode != 0 and (mode == stat.S_IFDIR) != info.is_dir()):
            raise ValueError("unsupported ZIP member type")
        expanded += info.file_size
        if (not 0 <= info.file_size <= MAX_MEMBER or not 0 <= info.compress_size <= MAX_ARCHIVE
                or expanded > MAX_EXPANDED):
            raise ValueError("ZIP declared size budget exceeded")
        if info.is_dir() or elems[:len(root)] != root or len(elems) <= len(root):
            continue
        rel = elems[len(root):]
        if any(e.startswith(".") or e == "__MACOSX" for e in rel):
            continue
        file = rel[-1]
        if not file.lower().endswith(".csv") or names[name] > 1:
            continue
        csvs += 1
        if len(rel) < 2:
            malformed.append({"member": name, "reason": "NO_LOCATION_DIRECTORY"})
            continue
        bucket = by_dir["/".join(rel[:-1])]
        stem = file[:-4]
        if stem.count(marker) != 1:
            malformed.append({"member": name, "reason": "MISSING_OR_AMBIGUOUS_ORDINAL_MARKER"})
            continue
        base, tail = stem.split(marker)
        ordinal = ORDINAL.fullmatch(tail)
        if not ordinal or not base:
            malformed.append({"member": name, "reason": "INVALID_SWEEP_ORDINAL_OR_PREFIX"})
            continue
        bucket[int(ordinal[1])] += 1
        folder_label, file_label = label(rel[-2], kind), label(base, kind)
        if folder_label is None or file_label is None or folder_label != file_label:
            conflicts.append({"member": name, "folder_label": folder_label, "file_label": file_label})

    locations, any_roster_problem = {}, False
    for folder, seq in sorted(by_dir.items()):
        present = set(seq)
        missing, additional = sorted(expected - present), sorted(present - expected)
        duplicate = {str(i): seq[i] for i in sorted(present) if seq[i] > 1}
        locations[folder] = {"observed_ordinals": sorted(present), "missing_ordinals": missing,
                             "additional_ordinals": additional, "duplicate_ordinals": duplicate}
        any_roster_problem |= bool(missing or additional or duplicate)
    duplicates = {n: k for n, k in sorted(names.items()) if k > 1}
    return {"scope": "CENTRAL_DIRECTORY_METADATA_DECLARED_LOCATION_LABELS_ONLY",
            "status": "HOLD" if not locations or any_roster_problem or malformed or conflicts or duplicates
            else "PASS",
            "archive_member_count": len(entries), "candidate_unique_csv_names": csvs,
            "location_count": len(locations), "locations": locations,
            "malformed_members": sorted(malformed, key=lambda x: x["member"]),
            "identity_conflicts": sorted(conflicts, key=lambda x: x["member"]),
            "duplicate_member_names": duplicates}


def archive_file(path):
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= MAX_ARCHIVE:
        raise ValueError("expected bounded regular ZIP file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    f = os.fdopen(os.open(path, flags), "rb")
    if snapshot(os.fstat(f.fileno())) != snapshot(before):
        f.close()
        raise ValueError("ZIP changed before opening")
    return f


def snapshot(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_mtime_ns, st.st_ctime_ns


def preflight_directory(f, size):
    # A bounded EOCD check before ZipFile allocates the central-directory
    # buffer. This CLI accepts single-disk classic directory records only;
    # members may otherwise use any compression because none are opened.
    tail_size = min(size, 22 + 65535)
    f.seek(size - tail_size)
    tail = f.read(tail_size)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0 or pos + 22 > len(tail):
        raise ValueError("missing classic ZIP end record")
    disk, cd_disk, on_disk, total, cd_size, cd_offset, comment = struct.unpack_from(
        "<4H2IH", tail, pos + 4)
    end_offset = size - tail_size + pos
    locator_offset = end_offset - 20
    if locator_offset >= 0:
        f.seek(locator_offset)
        if f.read(4) == b"PK\x06\x07":
            raise ValueError("ZIP64 end records are not supported")
    if (pos + 22 + comment != len(tail) or disk or cd_disk or on_disk != total
            or total > MAX_ENTRIES or cd_size > MAX_DIRECTORY
            or cd_offset + cd_size > end_offset or 46 * total > cd_size):
        raise ValueError("invalid or over-budget ZIP central directory")
    # A lying EOCD count is not sufficient protection; count bounded
    # central headers before ZipFile allocates one object per member.
    f.seek(end_offset - cd_size)
    directory = f.read(cd_size)
    cursor = 0
    for _ in range(total):
        if cursor + 46 > len(directory) or directory[cursor:cursor + 4] != b"PK\x01\x02":
            raise ValueError("ZIP central header count does not match end record")
        name_len, extra_len, comment_len = struct.unpack_from("<3H", directory, cursor + 28)
        cursor += 46 + name_len + extra_len + comment_len
    if cursor != len(directory):
        raise ValueError("ZIP central header count does not match end record")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--expected-archive-sha256")
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args(argv)
    try:
        raw = read_bounded(args.plan)
        if len(raw) > 65536:
            raise ValueError("sweep audit plan exceeds byte limit")
        plan_digest = sha256(raw).hexdigest()
        if args.expected_plan_sha256 is not None and plan_digest != args.expected_plan_sha256:
            raise ValueError("sweep audit plan SHA-256 mismatch")
        plan = json.loads(raw, object_pairs_hook=unique_fields)
        schema(plan)
        with archive_file(args.archive) as f:
            token = snapshot(os.fstat(f.fileno()))
            archive_digest = None
            expected = args.expected_archive_sha256
            if expected is not None:
                if not PIN.fullmatch(expected):
                    raise ValueError("invalid ZIP SHA-256 pin")
                remaining = token[2]
                hh = sha256()
                while remaining:
                    block = f.read(min(1 << 20, remaining))
                    if not block:
                        raise ValueError("ZIP shortened during checksum")
                    hh.update(block)
                    remaining -= len(block)
                archive_digest = hh.hexdigest()
                if archive_digest != expected:
                    raise ValueError("ZIP SHA-256 mismatch")
            preflight_directory(f, token[2])
            with zipfile.ZipFile(f) as z:
                result = audit(z, plan)
            if token != snapshot(os.fstat(f.fileno())) or token != snapshot(args.archive.lstat()):
                raise ValueError("ZIP changed while auditing")
        result.update(archive_sha256=archive_digest, plan_sha256=plan_digest)
    except (ValueError, OSError, OverflowError, RecursionError, NotImplementedError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
