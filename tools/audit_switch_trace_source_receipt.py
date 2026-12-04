#!/usr/bin/env python3
"""Preflight declared archived switching traces, without opening trace payloads.

Two external pins bind the expected source roster/review and the received
metadata. IDs are globally scoped within this source; byte intervals are
half-open offsets into exact *uncompressed* archive members. Positive status
means declared metadata eligible for later payload verification, not that
the source, license, physical identities or archived bytes were authenticated.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MAX_BYTES = 8_000_000
MAX_TRACES = 10_000
MAX_POS = (1 << 63) - 1
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:+-]{0,95}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
PATH_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,95}\Z")
POLICY = {"source_uri", "archive_sha256", "license_id", "purpose", "license_review",
          "expected_trace_ids"}
ROW_FIELDS = {"lot_id", "wafer_id", "sample_id", "chip_id", "acquisition_index",
              "order_basis", "member", "byte_start", "byte_end", "trace_sha256",
              "time_unit", "voltage_unit", "current_unit", "time_basis",
              "voltage_role", "current_role"}
UNITS = {"time_unit": {"s", "ms", "us", "ns"}, "voltage_unit": {"V", "mV", "uV"},
         "current_unit": {"A", "mA", "uA", "nA", "pA"}}


def _identified(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def _digest(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _load(raw, pin, fields):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected nonempty bounded receipt bytes")
    if not _digest(pin) or sha256(raw).hexdigest() != pin:
        raise ValueError("receipt SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(doc) is not dict or doc.keys() != fields:
        raise ValueError("unexpected metadata receipt fields")
    return doc


def _member(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 384:
        return False
    return all(PATH_PART.fullmatch(p) and not p.endswith((".", " "))
               for p in value.split("/"))


def _position(value):
    return type(value) is int and 0 <= value <= MAX_POS


def _public_locator(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 512:
        return False
    if not value.isascii() or any(ord(c) <= 32 for c in value):
        return False
    p = urlsplit(value)
    # This is only a syntax check. Even valid HTTPS is not source authentication.
    return p.scheme == "https" and bool(p.hostname) and p.username is None and p.password is None


def _classify(ids, rows):
    flags = {k: set() for k in ids}
    wafers, samples, chips = (defaultdict(list) for _ in range(3))
    order = defaultdict(list)
    regions, payload = defaultdict(list), defaultdict(list)
    for k in ids:
        r = rows.get(k)
        f = flags[k]
        if k not in rows:
            f.add("MISSING_MANIFEST_TRACE")
            continue
        if r is None:
            f.add("UNDOCUMENTED_TRACE")
            continue
        if type(r) is not dict or r.keys() != ROW_FIELDS:
            f.add("INCOMPLETE_OR_MALFORMED_METADATA")
            continue

        identity = [r[x] for x in ("lot_id", "wafer_id", "sample_id", "chip_id")]
        if not all(map(_identified, identity)):
            f.add("MISSING_OR_INVALID_PHYSICAL_ID")
        else:
            lot, wafer, sample, chip = identity
            wafers[wafer].append((lot, k))
            samples[sample].append(((lot, wafer), k))
            chips[chip].append(((lot, wafer, sample), k))
            if _position(r["acquisition_index"]):
                order[chip, r["acquisition_index"]].append(k)
        if r["order_basis"] != "VERIFIED_ACQUISITION_SEQUENCE" or not _position(r["acquisition_index"]):
            f.add("UNVERIFIED_ACQUISITION_ORDER")
        if r["time_basis"] != "VERIFIED_ACQUISITION_ELAPSED_TIME":
            f.add("UNVERIFIED_TIME_BASIS")
        if r["voltage_role"] != "SENSED_TERMINAL":
            f.add("VOLTAGE_NOT_SENSED_TERMINAL")
        if r["current_role"] != "MEASURED_TERMINAL":
            f.add("CURRENT_NOT_MEASURED_TERMINAL")
        for key, valid in UNITS.items():
            if not isinstance(r[key], str) or r[key] not in valid:
                f.add("UNVERIFIED_" + key.upper())
        m, a, b = r["member"], r["byte_start"], r["byte_end"]
        if not _member(m) or not _position(a) or not _position(b) or a >= b:
            f.add("INVALID_ARCHIVE_REGION")
        else:
            regions[m].append((a, b, k))
        if not _digest(r["trace_sha256"]):
            f.add("MISSING_TRACE_DIGEST")
        else:
            payload[r["trace_sha256"]].append(k)

    def add(keys, reason):
        for k in keys:
            flags[k].add(reason)

    for levels, reason in [(wafers, "WAFER_PARENT_CONFLICT"), (samples, "SAMPLE_PARENT_CONFLICT"),
                           (chips, "CHIP_PARENT_CONFLICT")]:
        for records in levels.values():
            if len({parent for parent, _ in records}) > 1:
                add((k for _, k in records), reason)
    for blocks, reason in [(order, "ACQUISITION_INDEX_COLLISION"), (payload, "REPEATED_TRACE_DIGEST")]:
        for keys in blocks.values():
            if len(keys) > 1:
                add(keys, reason)
    for segments in regions.values():
        # An interval loses if it overlaps any predecessor. Retaining the
        # farthest-ending predecessor suffices to mark all affected IDs.
        previous_end, previous_key = -1, None
        for start, end, key in sorted(segments):
            if start < previous_end:
                add((previous_key, key), "OVERLAPPING_ARCHIVE_REGION")
            if end > previous_end:
                previous_end, previous_key = end, key
    return flags


def audit(policy_raw, manifest_raw, *, expected_policy_sha256, expected_manifest_sha256):
    plan = _load(policy_raw, expected_policy_sha256, POLICY)
    doc = _load(manifest_raw, expected_manifest_sha256, {"archive_sha256", "traces"})
    if not _public_locator(plan["source_uri"]) or not _digest(plan["archive_sha256"]):
        raise ValueError("expected a bounded HTTPS source locator and exact archive digest")
    if not _identified(plan["license_id"]) or not _identified(plan["purpose"]):
        raise ValueError("license and specific purpose must be declared")
    review = plan["license_review"]
    if review not in ("EXTERNALLY_APPROVED_FOR_PURPOSE", "UNVERIFIED", "NOT_ALLOWED"):
        raise ValueError("unknown external license review status")
    roster = plan["expected_trace_ids"]
    rows = doc["traces"]
    if (not isinstance(roster, list) or not 1 <= len(roster) <= MAX_TRACES
            or not all(map(_identified, roster)) or len(set(roster)) != len(roster)):
        raise ValueError("expected bounded unique trace roster")
    if type(rows) is not dict or len(rows) > MAX_TRACES or not all(map(_identified, rows)):
        raise ValueError("expected bounded trace metadata map")
    flags = _classify(sorted(roster), rows)
    unexpected = sorted(rows.keys() - set(roster))
    global_hold = []
    if review != "EXTERNALLY_APPROVED_FOR_PURPOSE":
        global_hold.append("PURPOSE_LICENSE_NOT_EXTERNALLY_APPROVED")
    if doc["archive_sha256"] != plan["archive_sha256"]:
        global_hold.append("ARCHIVE_DIGEST_MISMATCH")
    if unexpected or set(roster) - rows.keys():
        global_hold.append("MANIFEST_ROSTER_MISMATCH")
    passed = sorted(k for k, f in flags.items() if not f)
    eligible = [] if global_hold else passed
    # Even a fully present valid-looking subset never changes source status.
    return {
        "scope": "DECLARED_METADATA_ONLY_NO_PAYLOAD_OR_PHYSICAL_VERIFICATION",
        "status": ("DECLARED_METADATA_PASS" if len(eligible) == len(roster)
                   else "HOLD_SOURCE"),
        "source_uri": plan["source_uri"], "archive_sha256": plan["archive_sha256"],
        "license_id": plan["license_id"], "purpose": plan["purpose"], "license_review": review,
        "expected_policy_sha256": expected_policy_sha256,
        "expected_manifest_sha256": expected_manifest_sha256,
        "total_expected_trace_count": len(roster), "manifest_trace_count": len(rows),
        "metadata_eligible_before_global_checks": len(passed),
        "eligible_for_payload_verification_count": len(eligible),
        "eligible_trace_ids": eligible, "unexpected_trace_ids": unexpected,
        "source_hold_reasons": global_hold,
        "trace_hold_reasons": {key: sorted(value) for key, value in flags.items() if value},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "manifest"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args(argv)
    try:
        with a.policy.open("rb") as f, a.manifest.open("rb") as g:
            r = audit(f.read(MAX_BYTES+1), g.read(MAX_BYTES+1),
                      expected_policy_sha256=a.expected_policy_sha256,
                      expected_manifest_sha256=a.expected_manifest_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        p.exit(2, f"switch trace source preflight unavailable: {exc}\n")
    print(json.dumps(r, sort_keys=True))
    return int(r["status"] != "DECLARED_METADATA_PASS")


if __name__ == "__main__":
    raise SystemExit(main())
