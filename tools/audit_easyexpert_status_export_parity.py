#!/usr/bin/env python3
"""Compare pinned status declarations keyed by (operation_id, record_id).

Native-visible authority must have been obtained independently of the tabular
export. This does not parse native workspace bytes or authenticate either source.
Status values are opaque, exact nonempty strings or null; absent evidence is
unknown, never a normal completion or an implied instrument status.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_benchmark_input_parity import IDENT, entries, fields, pinned, token
else:
    from audit_benchmark_input_parity import IDENT, entries, fields, pinned, token


def rows(doc, source, minimum):
    fields(doc, {"source", "rows"})
    if doc["source"] != source:
        raise ValueError("unexpected status declaration source")
    result = {}
    for row in entries(doc["rows"], minimum):
        keys = {"operation_id", "record_id"}
        if type(row) is not dict or not keys <= row.keys() <= keys | {"status"}:
            raise ValueError("invalid status row fields")
        key = tuple(token(row[k], IDENT) for k in ("operation_id", "record_id"))
        if key in result:
            raise ValueError("duplicate operation and record identity")
        status = row.get("status")
        if status is not None and (
            type(status) is not str or not 0 < len(status) <= 120
            or status.strip() != status or any(not ch.isprintable() for ch in status)
        ):
            raise ValueError("status must be an opaque nonempty printable string or null")
        result[key] = status
    return result


def audit(native, tabular):
    expected = rows(native, "NATIVE_VISIBLE", 1)
    actual = rows(tabular, "TABULAR_EXPORT", 0)
    issues = []
    matched = 0
    bad = False
    for k in sorted(expected.keys() | actual.keys()):
        a, b = expected.get(k), actual.get(k)
        if k not in expected:
            why, conflict = "UNPLANNED_RECORD", True
        elif k not in actual:
            why, conflict = "MISSING_TABULAR_RECORD", False
        elif a is None or b is None:
            why, conflict = ("STATUS_UNKNOWN_BOTH" if a is None and b is None else
                             "NATIVE_STATUS_UNKNOWN" if a is None else
                             "TABULAR_STATUS_UNKNOWN"), False
        elif a != b:
            why, conflict = "STATUS_CONTRADICTED", True
        else:
            matched += 1
            continue
        bad |= conflict
        issues.append({"operation_id": k[0], "record_id": k[1], "reason": why,
                       "native_status": a, "tabular_status": b})
    return {"status": "CONTRADICTED" if bad else "HOLD" if issues else "MATCH",
            "scope": "DECLARED_NATIVE_VISIBLE_VS_TABULAR_STATUS_NOT_EXECUTION_ATTESTATION",
            "native_records": len(expected), "tabular_records": len(actual),
            "matched": matched, "issues": issues}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "tabular"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(pinned(args.native, args.expected_native_sha256),
                       pinned(args.tabular, args.expected_tabular_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"status parity unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] != "MATCH")


if __name__ == "__main__":
    raise SystemExit(main())
