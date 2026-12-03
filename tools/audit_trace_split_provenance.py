#!/usr/bin/env python3
"""Reconcile independently pinned digest and device declarations before splitting.

Each manifest must declare the identical (split, trace_id) roster. A declared
digest assigned to several namespaced device keys is flagged even within one
split. Matching declarations do not verify raw bytes or physical identities.
"""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path

if __package__:
    from . import audit_trace_split_devices as devices
    from . import audit_trace_split_digests as digests
else:
    import audit_trace_split_devices as devices
    import audit_trace_split_digests as digests


def _validated_rows(raw):
    # Only called after the corresponding auditor has verified the same bytes.
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    next(reader)
    return reader


def audit(digest_raw, digest_pin, device_raw, device_pin):
    digest_report = digests.audit(digest_raw, digest_pin)
    device_report = devices.audit(device_raw, device_pin)
    digest_at = {(split, trace): digest
                 for split, trace, digest in _validated_rows(digest_raw)}
    device_at = {(split, trace): (namespace, device)
                 for split, trace, namespace, device in _validated_rows(device_raw)}
    if digest_at.keys() != device_at.keys():
        n_digest_only = len(digest_at.keys() - device_at.keys())
        n_device_only = len(device_at.keys() - digest_at.keys())
        raise ValueError(f"manifest (split, trace_id) rosters disagree: "
                         f"{n_digest_only} digest-only and {n_device_only} device-only rows")

    by_digest = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (split, trace), digest in digest_at.items():
        by_digest[digest][device_at[(split, trace)]][split].append(trace)
    aliases = []
    for digest, by_device in sorted(by_digest.items()):
        if len(by_device) < 2:
            continue
        splits = {split for by_split in by_device.values() for split in by_split}
        aliases.append({
            "trace_sha256": digest,
            "different_device_keys_cross_splits": len(splits) > 1,
            "declared_devices": [
                {"device_namespace": namespace, "device_id": device,
                 "trace_ids_by_split": {split: sorted(ids) for split, ids in sorted(per_split.items())}}
                for (namespace, device), per_split in sorted(by_device.items())
            ],
        })
    return {
        "scope": "PINNED_JOINED_DECLARATIONS_NOT_VERIFIED_TRACE_BYTES_OR_PHYSICAL_PROVENANCE",
        "digest_manifest_sha256": digest_report["manifest_sha256"],
        "device_manifest_sha256": device_report["manifest_sha256"],
        "matched_trace_rows_by_split": digest_report["trace_rows_by_split"],
        "cross_split_digest_group_count": digest_report["cross_split_digest_group_count"],
        "cross_split_device_key_count": device_report["cross_split_device_key_count"],
        "digest_groups_with_multiple_declared_device_keys": aliases,
        "cross_split_digest_groups_with_different_device_keys": sum(
            group["different_device_keys_cross_splits"] for group in aliases),
        "no_declared_conflicts": (digest_report["declared_digests_disjoint_across_splits"]
                                  and device_report["declared_device_keys_disjoint_across_splits"]
                                  and not aliases),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digests", type=Path, required=True)
    parser.add_argument("--digests-sha256", required=True)
    parser.add_argument("--devices", type=Path, required=True)
    parser.add_argument("--devices-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(digests.read_bounded(args.digests), args.digests_sha256,
                       digests.read_bounded(args.devices), args.devices_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split provenance audit unavailable: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["no_declared_conflicts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
