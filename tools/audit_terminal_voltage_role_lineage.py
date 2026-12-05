#!/usr/bin/env python3
"""Audit the independently frozen origin of command and terminal-voltage streams.

Plan and observed receipt must be JSON with the same schema:
{"trace_id":"run-42","command":{"kind":"SOURCE_SETPOINT","channel":"smu1",
 "path":"force","column":"Vd","sha256":"..."},"terminal":{
 "kind":"INDEPENDENT_VOLTAGE_MONITOR","channel":"scope-ch1","path":"dut-sense",
 "column":"voltage","sha256":"..."}}

Use globally distinct canonical channel and acquisition path IDs within the run.
The plan, frozen after source review, must come from outside the export pipeline.
Pin its bytes out of band; a receipt rewritten to match an untrusted plan is not
evidence. Separate CSV inputs are exact-byte checked against the plan and must
contain the selected field. An optional expected_data_rows on BOTH roles in
both declarations freezes their independent counts and additionally requires
every CSV data record to be rectangular with a nonempty selected field.
Counts may differ across roles. This checks export shape, not capture
completeness. Numeric values, timing, monitor isolation and electrical
correctness are not evaluated. Matching bytes and metadata do not authenticate
how a source measured them.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MANIFEST_LIMIT = 16_384
CSV_LIMIT = 16_000_000
ROW_LIMIT = 1_000_000
ROW_FIELD = "expected_data_rows"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}")
SHA = re.compile(r"[a-f0-9]{64}")
ROLES = {"command": "SOURCE_SETPOINT", "terminal": "INDEPENDENT_VOLTAGE_MONITOR"}


def _matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _bounded(raw, limit, name):
    if type(raw) is not bytes or not 0 < len(raw) <= limit:
        raise ValueError(f"{name} has invalid byte size")
    return raw


def _load(raw, name):
    obj = json.loads(_bounded(raw, MANIFEST_LIMIT, name).decode("utf-8"),
                     object_pairs_hook=unique_fields)
    if type(obj) is not dict or obj.keys() != {"trace_id", *ROLES}:
        raise ValueError(f"{name} does not have a complete unambiguous role declaration")
    trace_id = obj["trace_id"]
    if not _matches(ID, trace_id):
        raise ValueError(f"{name} has invalid trace identity")
    row_count_roles = set()
    for role, kind in ROLES.items():
        row = obj[role]
        fields = {"kind", "channel", "path", "column", "sha256"}
        if type(row) is not dict or not fields <= row.keys() <= fields | {ROW_FIELD}:
            raise ValueError(f"{name} has missing or unexpected {role} fields")
        if ROW_FIELD in row:
            n = row[ROW_FIELD]
            if type(n) is not int or not 1 <= n <= ROW_LIMIT:
                raise ValueError(f"{name} {role} has invalid expected data row count")
            row_count_roles.add(role)
        if row["kind"] != kind:
            raise ValueError(f"{name} {role} is not declared as {kind}")
        for field in ("channel", "path"):
            if not _matches(ID, row[field]):
                raise ValueError(f"{name} {role} has invalid {field} identity")
        column = row["column"]
        if (type(column) is not str or not 1 <= len(column) <= 128
                or column.strip() != column or not column.isprintable()):
            raise ValueError(f"{name} {role} has invalid column label")
        if not _matches(SHA, row["sha256"]):
            raise ValueError(f"{name} {role} has invalid SHA-256")
    if row_count_roles and row_count_roles != set(ROLES):
        raise ValueError(f"{name} must declare expected data rows for both roles")
    for field in ("channel", "path", "sha256"):
        if obj["command"][field].casefold() == obj["terminal"][field].casefold():
            raise ValueError(f"{name} command and terminal require distinct {field} identities")
    return obj


def _stream(raw, expected, role):
    raw = _bounded(raw, CSV_LIMIT, role)
    if sha256(raw).hexdigest() != expected["sha256"]:
        raise ValueError(f"{role} CSV bytes differ from frozen plan SHA-256")
    reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if (any(not col.strip() for col in header)
            or len({col.strip().casefold() for col in header}) != len(header)
            or expected["column"] not in header):
        raise ValueError(f"{role} CSV has missing or ambiguous selected column")
    position = header.index(expected["column"])
    if ROW_FIELD not in expected:
        row = next(reader, [])
        if len(row) != len(header) or not row[position].strip():
            raise ValueError(f"{role} CSV lacks a first data row for selected column")
        return
    count = 0
    for count, row in enumerate(reader, 1):
        if count > expected[ROW_FIELD]:
            raise ValueError(f"{role} CSV has more data rows than frozen count")
        if len(row) != len(header) or not row[position].strip():
            raise ValueError(f"{role} CSV data row {count} lacks a complete selected column")
    if count != expected[ROW_FIELD]:
        raise ValueError(f"{role} CSV has fewer data rows than frozen count")


def audit(plan_raw, receipt_raw, command_raw, terminal_raw, *, expected_plan_sha256):
    _bounded(plan_raw, MANIFEST_LIMIT, "plan")
    if not _matches(SHA, expected_plan_sha256) or sha256(plan_raw).hexdigest() != expected_plan_sha256:
        raise ValueError("frozen plan SHA-256 mismatch")
    plan, receipt = _load(plan_raw, "plan"), _load(receipt_raw, "receipt")
    if receipt["trace_id"] != plan["trace_id"]:
        raise ValueError("receipt trace ID differs from frozen plan")
    for role, raw in (("command", command_raw), ("terminal", terminal_raw)):
        if receipt[role] != plan[role]:
            raise ValueError(f"{role} receipt lineage differs from frozen plan")
        _stream(raw, plan[role], role)
    return {"status": "DECLARED_ROLE_LINEAGE_MATCH",
            "scope": "NO_ELECTRICAL_CORRECTNESS_OR_CLOCK_VERIFICATION",
            "trace_id": plan["trace_id"], "plan_sha256": expected_plan_sha256,
            "receipt_sha256": sha256(receipt_raw).hexdigest(),
            **{role: plan[role] for role in ROLES}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt", "command_csv", "terminal_csv"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    a = p.parse_args(argv)

    def read(path, limit):
        with path.open("rb") as f:
            return f.read(limit + 1)

    try:
        result = audit(read(a.plan, MANIFEST_LIMIT), read(a.receipt, MANIFEST_LIMIT),
                       read(a.command_csv, CSV_LIMIT), read(a.terminal_csv, CSV_LIMIT),
                       expected_plan_sha256=a.expected_plan_sha256)
    except (ValueError, OSError, csv.Error, RecursionError) as exc:
        p.exit(2, f"terminal role lineage HOLD: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
