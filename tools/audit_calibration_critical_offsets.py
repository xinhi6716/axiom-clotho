#!/usr/bin/env python3
"""Audit worst loss counts or minimum coherent outages for predefined critical offsets.

The two role-specific CSV files are pinned by externally supplied byte hashes.
Probe radius and lost-source budget are deterministic assumptions, not probabilities.
A zero-measure offset counts as one critical point; this is not an interval-width audit.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import stat


MAX_BYTES = 256 * 1024
CRITICAL_CAP = 4096
PROBE_CAP = 256
SOURCE_CAP = 12
EXACT = re.compile(r"[+-]?(?:[0-9]{1,24}(?:\.[0-9]{1,24})?|\.[0-9]{1,24})")
SOURCE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
SHA = re.compile(r"[a-f0-9]{64}")


def offset(text):
    if not isinstance(text, str) or not EXACT.fullmatch(text):
        raise ValueError("offset and radius must be bounded exact decimal strings")
    return Fraction(text)


def pinned_rows(raw, digest, header, cap):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("roster exceeds byte cap or is not bytes")
    if not isinstance(digest, str) or not SHA.fullmatch(digest) or sha256(raw).hexdigest() != digest:
        raise ValueError("roster does not match the independently pinned SHA-256")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != header:
        raise ValueError("incorrect roster schema")
    rows = []
    for row in reader:
        if len(row) != len(header) or len(rows) >= cap:
            raise ValueError("incorrect roster row width or row cap exceeded")
        rows.append(row)
    if not rows:
        raise ValueError("roster must be nonempty")
    return rows


def audit(critical_raw, critical_sha256, probes_raw, probes_sha256, radius,
          losses=None, *, target_newly_lost=None):
    """Score a common lost-source subset, always retaining nominal gaps separately."""
    radius = offset(radius)
    if radius < 0:
        raise ValueError("require nonnegative radius")
    if (losses is None) == (target_newly_lost is None):
        raise ValueError("provide one of source-loss budget or newly lost target")
    if losses is not None and (type(losses) is not int or not 0 <= losses <= SOURCE_CAP):
        raise ValueError("require source-loss count at most 12 and nonnegative")
    if target_newly_lost is not None and (type(target_newly_lost) is not int or
                                          not 1 <= target_newly_lost <= CRITICAL_CAP):
        raise ValueError("require a positive newly lost target within the critical roster cap")
    critical = [offset(row[0]) for row in pinned_rows(
        critical_raw, critical_sha256, ["critical_offset"], CRITICAL_CAP)]
    if len(critical) != len(set(critical)):
        raise ValueError("duplicate numeric critical offset")
    probes = []
    for point, source in pinned_rows(probes_raw, probes_sha256, ["probe_offset", "source_id"], PROBE_CAP):
        if not SOURCE.fullmatch(source):
            raise ValueError("invalid source ID")
        probes.append((offset(point), source))
    if len(probes) != len(set(probes)):
        raise ValueError("duplicate numeric probe offset for the same source")
    sources = sorted({source for _, source in probes})
    if len(sources) > SOURCE_CAP:
        raise ValueError("coherent loss audit supports at most 12 sources")
    source_bits = {source: 1 << i for i, source in enumerate(sources)}
    counts = [0] * (1 << len(sources))
    coverage = {}
    for point in sorted(critical):
        mask = 0
        for observed, source in probes:
            if abs(point - observed) <= radius:
                mask |= source_bits[source]
        counts[mask] += 1
        coverage[point] = mask
    nominal = counts[0]
    counts[0] = 0
    # A point is newly lost by a mask exactly when all its nonempty covering
    # sources are in that mask. Sum the coverage-mask histogram over subsets.
    for bit in source_bits.values():
        for mask in range(len(counts)):
            if mask & bit:
                counts[mask] += counts[mask ^ bit]

    def names(mask):
        return tuple(source for source, bit in source_bits.items() if mask & bit)

    report = {
        "scope": "PINNED_CRITICAL_OFFSETS_ONE_COHERENT_OUTAGE_NOT_PROBABILITY",
        "critical_offsets_sha256": critical_sha256,
        "probe_sources_sha256": probes_sha256,
        "radius_exact": str(radius),
        "critical_offset_count": len(critical),
        "nominal_gap_count": nominal,
        "nominal_gap_offsets_exact": [str(x) for x, m in coverage.items() if not m],
    }
    if losses is not None:
        witness = min((m for m in range(len(counts)) if m.bit_count() <= losses),
                      key=lambda m: (-counts[m], m.bit_count(), names(m)))
        report.update(max_lost_sources=losses, maximum_newly_lost_count=counts[witness])
    else:
        witness = min((m for m in range(len(counts)) if counts[m] >= target_newly_lost),
                      key=lambda m: (m.bit_count(), names(m)), default=None)
        report.update(
            target_newly_lost_count=target_newly_lost,
            maximum_possible_newly_lost_count=counts[-1],
            target_reachable=witness is not None,
            minimum_lost_source_count=witness.bit_count() if witness is not None else None,
            witness_newly_lost_count=counts[witness] if witness is not None else None,
        )
    report.update(
        witness_lost_sources=list(names(witness)) if witness is not None else None,
        witness_newly_lost_offsets_exact=[
            str(x) for x, m in coverage.items() if m and not (m & ~witness)
        ] if witness is not None else None,
    )
    return report


def read_capped(path):
    selected = path.lstat()
    if not stat.S_ISREG(selected.st_mode) or selected.st_size > MAX_BYTES:
        raise ValueError("roster must be a bounded regular file")
    # The independent byte hash below remains authoritative; a metadata check
    # is only a bounded-file/read guard, not a chain-of-custody assertion.
    flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) |
             getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_size > MAX_BYTES or
                (opened.st_dev, opened.st_ino) != (selected.st_dev, selected.st_ino)):
            raise ValueError("roster changed before bounded file read")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read(MAX_BYTES + 1)
    finally:
        os.close(descriptor)
    if len(raw) > MAX_BYTES:
        raise ValueError("roster exceeds byte cap")
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--critical-offsets", type=Path, required=True)
    parser.add_argument("--critical-sha256", required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--probe-sha256", required=True)
    parser.add_argument("--radius", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--losses", type=int, help="maximize loss under this source-loss cap")
    mode.add_argument("--target-newly-lost", type=int,
                      help="find the fewest lost sources needed to newly lose at least this many offsets;"
                           " ties use lexicographic source IDs, not the size of target overshoot")
    args = parser.parse_args(argv)
    try:
        result = audit(read_capped(args.critical_offsets), args.critical_sha256,
                       read_capped(args.probes), args.probe_sha256, args.radius, args.losses,
                       target_newly_lost=args.target_newly_lost)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"critical-offset audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
