#!/usr/bin/env python3
"""Check declared device keys across splits in an externally pinned CSV.

Header: split,trace_id,device_namespace,device_id. Use a stable identity
namespace, not a split name. Trace IDs are logical keys and are never opened.
Keys are exact, case-sensitive declarations, not verified physical identities.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

if __package__:
    from .audit_trace_split_digests import HEX, MAX_BYTES, MAX_ROWS, SPLIT, read_bounded, valid_key
else:
    from audit_trace_split_digests import HEX, MAX_BYTES, MAX_ROWS, SPLIT, read_bounded, valid_key


HEADER = ["split", "trace_id", "device_namespace", "device_id"]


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
        raise ValueError("expected split,trace_id,device_namespace,device_id header")
    grouped = defaultdict(lambda: defaultdict(list))
    sizes, device_by_trace, observations = defaultdict(int), {}, set()
    for row in reader:
        if len(row) != 4 or len(observations) >= MAX_ROWS:
            raise ValueError("invalid manifest row width or row cap exceeded")
        split, trace, namespace, device = row
        if (not SPLIT.fullmatch(split) or not valid_key(trace)
                or not valid_key(namespace) or not valid_key(device)):
            raise ValueError("invalid split, trace key, namespace or device ID")
        if (split, trace) in observations:
            raise ValueError("duplicate trace ID within a split")
        key = (namespace, device)
        if device_by_trace.setdefault(trace, key) != key:
            raise ValueError("one logical trace ID claims different device keys")
        observations.add((split, trace))
        grouped[key][split].append(trace)
        sizes[split] += 1
    if len(sizes) < 2:
        raise ValueError("at least two nonempty declared splits required")
    conflicts = [
        {"device_namespace": namespace, "device_id": device,
         "trace_ids_by_split": {name: sorted(ids) for name, ids in sorted(per_split.items())}}
        for (namespace, device), per_split in sorted(grouped.items())
        if len(per_split) > 1
    ]
    return {
        "scope": "PINNED_DECLARED_DEVICE_KEYS_NOT_VERIFIED_PHYSICAL_DEVICE_INDEPENDENCE",
        "manifest_sha256": actual,
        "trace_rows_by_split": dict(sorted(sizes.items())),
        "distinct_declared_device_keys": len(grouped),
        "cross_split_device_key_count": len(conflicts),
        "cross_split_device_keys": conflicts,
        "declared_device_keys_disjoint_across_splits": not conflicts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(read_bounded(args.manifest), args.expected_manifest_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split device audit unavailable: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["declared_device_keys_disjoint_across_splits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
