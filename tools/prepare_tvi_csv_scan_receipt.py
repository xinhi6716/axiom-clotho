#!/usr/bin/env python3
"""Convert a pinned CSV scan to exact signed SI values without inferring units.

The plan identifies three distinct source columns, explicit SI-unit symbols,
and a nonempty unit evidence reference supplied by the caller. The receipt
does not authenticate that evidence, reconstruct time between files, or
identify the physical device, terminal, or acquisition branch. An optional
per-token missing-current cap is a completeness gate, not a diagnosis of
what an instrument code means; unconfigured caps do not imply a pass.
"""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded


ROLES = ("time", "voltage", "current")
UNITS = {
    "time": {"s": 0, "ms": -3, "us": -6, "µs": -6, "μs": -6, "ns": -9},
    "voltage": {"V": 0, "mV": -3, "uV": -6, "µV": -6, "μV": -6, "nV": -9},
    "current": {"A": 0, "mA": -3, "uA": -6, "µA": -6, "μA": -6, "nA": -9, "pA": -12},
}
NUMERIC = re.compile(r"[+-]?(?:[0-9]{1,48}(?:\.[0-9]{0,48})?|\.[0-9]{1,48})(?:[eE]([+-]?[0-9]{1,3}))?")
PIN = re.compile(r"[0-9a-f]{64}")
MAX_PLAN = 32_768
MAX_CSV = 4 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 128


def fields(value, keys):
    if type(value) is not dict or value.keys() != set(keys):
        raise ValueError("unexpected scan plan fields")


def valid_text(x, length, allow_empty=False):
    return (type(x) is str and len(x) <= length and (allow_empty or bool(x.strip()))
            and all(ord(c) >= 32 and ord(c) != 127 and not 0xD800 <= ord(c) <= 0xDFFF for c in x))


def rational(field, prefix):
    match = NUMERIC.fullmatch(field)
    if not match or abs(int(match[1] or "0")) > 60:
        raise ValueError("expected bounded finite decimal")
    return Fraction(Decimal(field)) * Fraction(10) ** prefix


def parse_scan(plan, raw):
    required = {"columns", "units", "unit_evidence", "missing_current_tokens"}
    cap_key = "missing_current_max_counts"
    if type(plan) is not dict or not required <= plan.keys() <= required | {cap_key}:
        raise ValueError("unexpected scan plan fields")
    columns, units = plan["columns"], plan["units"]
    fields(columns, ROLES)
    fields(units, ROLES)
    names = [columns[k] for k in ROLES]
    if not all(valid_text(c, 256) for c in names) or len(set(names)) != 3:
        raise ValueError("expected distinct explicit column names")
    if any(type(units[k]) is not str or units[k] not in UNITS[k] for k in ROLES):
        raise ValueError("unknown explicit unit")
    if not valid_text(plan["unit_evidence"], 1024):
        raise ValueError("missing caller-supplied unit evidence")
    missing = plan["missing_current_tokens"]
    if (type(missing) is not list or len(missing) > 16
            or any(not valid_text(v, 64, allow_empty=True) or NUMERIC.fullmatch(v) for v in missing)
            or len(set(missing)) != len(missing)):
        raise ValueError("invalid explicit missing-current tokens")
    masked = set(missing)
    caps = plan[cap_key] if cap_key in plan else None
    if cap_key in plan and (type(caps) is not dict or caps.keys() != masked
                            or any(type(n) is not int or not 0 <= n <= MAX_ROWS for n in caps.values())):
        raise ValueError("missing-current max counts require one bounded nonnegative integer per exact token")
    counts = dict.fromkeys(missing, 0)
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_CSV:
        raise ValueError("expected a bounded nonempty CSV")
    if b"\0" in raw:
        raise ValueError("NUL byte in CSV")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = next(reader, [])
        if (not 3 <= len(header) <= MAX_COLUMNS or any(not valid_text(x, 256) for x in header)
                or len(set(header)) != len(header) or not set(names) <= set(header)):
            raise ValueError("invalid, duplicate or missing CSV header")
        ti, vi, ii = [header.index(c) for c in names]
        prefixes = [UNITS[k][units[k]] for k in ROLES]
        result, prev = [], None
        while True:
            start = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if len(row) != len(header) or len(result) >= MAX_ROWS:
                raise ValueError(f"line {start}: bad CSV row width or row count limit")
            try:
                t, v = rational(row[ti], prefixes[0]), rational(row[vi], prefixes[1])
                current_token = row[ii]
                i = None if current_token in masked else rational(current_token, prefixes[2])
                if i is None:
                    counts[current_token] += 1
                    if caps is not None and counts[current_token] > caps[current_token]:
                        raise ValueError(f"missing-current cap exceeded for exact token {current_token!r}")
            except ValueError as exc:
                raise ValueError(f"line {start}: {exc}") from exc
            if prev is not None and t <= prev:
                raise ValueError(f"line {start}: scan timestamps must strictly increase")
            prev = t
            result.append({"line_start": start, "line_end": reader.line_num,
                           "t_s": str(t), "v_v": str(v), "i_a": None if i is None else str(i)})
    except csv.Error as exc:
        raise ValueError(f"CSV parse error near physical line {reader.line_num}") from exc
    if not result:
        raise ValueError("no data records")
    return {"scope": "SINGLE_CSV_EXPLICIT_UNIT_SCAN_ORDER_ONLY",
            "csv_sha256": sha256(raw).hexdigest(), "unit_evidence": plan["unit_evidence"],
            "source_columns": dict(columns), "source_units": dict(units),
            "missing_current_token_counts": counts, "missing_current_max_counts": caps, "rows": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("raw_csv", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-csv-sha256", required=True)
    a = parser.parse_args(argv)
    try:
        plan, raw = map(read_bounded, (a.plan, a.raw_csv))
        if len(plan) > MAX_PLAN:
            raise ValueError("plan byte limit exceeded")
        for label, content, pin in (("plan", plan, a.expected_plan_sha256),
                                    ("CSV", raw, a.expected_csv_sha256)):
            if not PIN.fullmatch(pin) or sha256(content).hexdigest() != pin:
                raise ValueError(f"{label} SHA-256 mismatch")
        receipt = parse_scan(json.loads(plan, object_pairs_hook=unique_fields), raw)
        receipt["plan_sha256"] = a.expected_plan_sha256
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"scan receipt unavailable: {exc}\n")
    print(json.dumps(receipt, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
