#!/usr/bin/env python3
"""Detect exact trace-content aliases across splits in an independently pinned CSV.

Header: split,trace_id,trace_sha256. A trace ID is a logical archive-relative
key; the tool never opens it. Generate each trace digest from original bytes.
This check neither verifies those original bytes nor certifies device lineage.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat


MAX_BYTES = 4 * 1024 * 1024
MAX_ROWS = 20_000
HEADER = ["split", "trace_id", "trace_sha256"]
HEX = re.compile(r"[a-f0-9]{64}")
SPLIT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
KEY_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_. -]{0,119}")


def valid_key(key):
    return (0 < len(key) <= 240
            and all(KEY_PART.fullmatch(part) and not part.endswith((" ", "."))
                    for part in key.split("/")))


def audit(raw, expected_sha256):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("manifest must be bytes within the size cap")
    if not isinstance(expected_sha256, str) or not HEX.fullmatch(expected_sha256):
        raise ValueError("expected manifest SHA-256 must be lowercase hexadecimal")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError("manifest SHA-256 does not match the external pin")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != HEADER:
        raise ValueError("expected split,trace_id,trace_sha256 header")
    grouped = defaultdict(lambda: defaultdict(list))
    observations, digest_by_trace = set(), {}
    sizes = defaultdict(int)
    for row in reader:
        if len(row) != 3 or len(observations) >= MAX_ROWS:
            raise ValueError("invalid manifest row width or row cap exceeded")
        split, trace_id, digest = row
        if not SPLIT.fullmatch(split) or not valid_key(trace_id) or not HEX.fullmatch(digest):
            raise ValueError("invalid split, logical trace ID or trace SHA-256")
        if (split, trace_id) in observations:
            raise ValueError("duplicate trace ID within a split")
        if digest_by_trace.setdefault(trace_id, digest) != digest:
            raise ValueError("one logical trace ID claims different trace digests")
        observations.add((split, trace_id))
        grouped[digest][split].append(trace_id)
        sizes[split] += 1
    if len(sizes) < 2:
        raise ValueError("at least two nonempty declared splits required")
    aliases = [
        {"trace_sha256": digest,
         "trace_ids_by_split": {name: sorted(ids) for name, ids in sorted(per_split.items())}}
        for digest, per_split in sorted(grouped.items()) if len(per_split) > 1
    ]
    return {
        "scope": "PINNED_DECLARED_TRACE_DIGESTS_NOT_PHYSICAL_DEVICE_INDEPENDENCE",
        "manifest_sha256": actual,
        "trace_rows_by_split": dict(sorted(sizes.items())),
        "distinct_declared_digests": len(grouped),
        "cross_split_digest_group_count": len(aliases),
        "cross_split_digest_groups": aliases,
        "declared_digests_disjoint_across_splits": not aliases,
    }


def read_bounded(path):
    def fingerprint(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mode, info.st_mtime_ns,
                info.st_ctime_ns)

    first = path.lstat()
    if not stat.S_ISREG(first.st_mode) or first.st_size > MAX_BYTES:
        raise ValueError("manifest must be a bounded regular file")
    flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) |
             getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    fd = os.open(path, flags)
    try:
        if fingerprint(os.fstat(fd)) != fingerprint(first):
            raise ValueError("manifest changed before the read")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(MAX_BYTES + 1)
        if (len(raw) != first.st_size or fingerprint(os.fstat(fd)) != fingerprint(first)
                or fingerprint(path.lstat()) != fingerprint(first)):
            raise ValueError("manifest changed during the read")
    finally:
        os.close(fd)
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_bounded(args.manifest), args.expected_manifest_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split digest audit unavailable: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["declared_digests_disjoint_across_splits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
