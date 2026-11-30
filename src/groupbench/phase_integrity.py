"""Check a saved replay contract or an exact-byte typed CSV structure."""

from __future__ import annotations

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .budget_comparison import _keys, _label, _read_input, load_document

_ROLES = ("initialization", "feedback", "score", "unused")
_DOMAINS = ("finite", "nonnegative", "positive")
_LIMIT = 20_000


def _rows(doc, keys, name):
    _keys(doc, keys, name)
    if type(doc["schema_version"]) is not int or doc["schema_version"] != 1:
        raise ValueError(f"{name} requires schema version 1")
    rows = doc["rows"]
    if type(rows) is not list or not 1 <= len(rows) <= _LIMIT:
        raise ValueError(f"{name} requires 1 to {_LIMIT} rows")
    return rows


def _row_id(value):
    if type(value) is not str or not 1 <= len(value) <= 256:
        raise ValueError("Row identifiers must be bounded text")
    return _label(value)


def _value_status(value, domain):
    if value is None:
        return "missing"
    # Keep JSON decimal tokens exact: a tiny negative number cannot round to
    # signed zero and pass a nonnegative contract. No float64 conversion here.
    if type(value) not in (int, float, Decimal):
        return "invalid_type"
    number = Decimal(str(value))
    if not number.is_finite():
        return "invalid_numeric"
    if (domain == "positive" and number <= 0) or (domain == "nonnegative" and number < 0):
        return "outside_domain"
    return "valid"


def audit_saved_phase_integrity(plan, saved):
    """Return descriptor counts without fitting, scoring, or publishing values.

    The caller must independently declare a complete roster with one role per
    row for the audited replay stage. Timeliness, units, intended use and
    whether the actual replay honored this roster are not verified here.
    """
    declared = _rows(plan, {"schema_version", "value_domain", "rows"}, "Plan")
    domain = plan["value_domain"]
    if type(domain) is not str or domain not in _DOMAINS:
        raise ValueError("Plan value_domain must be finite, nonnegative or positive")
    expected = {}
    for row in declared:
        _keys(row, {"row_id", "role"}, "Plan row")
        key, role = _row_id(row["row_id"]), row["role"]
        if key in expected:
            raise ValueError("Duplicate row identifier in plan")
        if type(role) is not str or role not in _ROLES:
            raise ValueError("Invalid declared row role")
        expected[key] = role
    if "score" not in expected.values():
        raise ValueError("Plan must declare a nonempty score roster")

    supplied = _rows(saved, {"schema_version", "rows"}, "Saved values")
    tallies = {r: dict.fromkeys(
        ("expected", "valid", "missing", "invalid_type", "invalid_numeric",
         "outside_domain", "not_checked"), 0) for r in _ROLES}
    pending = expected.copy()
    for row in supplied:
        _keys(row, {"row_id", "value"}, "Saved row")
        key = _row_id(row["row_id"])
        if key not in pending:
            raise ValueError("Duplicate or unexpected saved row")
        role = pending.pop(key)
        counts = tallies[role]
        counts["expected"] += 1
        status = "not_checked" if role == "unused" else _value_status(row["value"], domain)
        counts[status] += 1
    if pending:
        raise ValueError("Saved values omit declared rows; use null for explicit missing values")

    inputs_pass = all(tallies[r]["expected"] == tallies[r]["valid"]
                      for r in ("initialization", "feedback"))
    score_pass = tallies["score"]["expected"] == tallies["score"]["valid"]
    return {
        "schema_version": 1,
        "value_domain": domain,
        "status": "pass" if inputs_pass and score_pass else "fail",
        "model_input_integrity": ("not_applicable"
                                  if not any(tallies[r]["expected"] for r in ("initialization", "feedback"))
                                  else "pass" if inputs_pass else "fail"),
        "score_value_integrity": "pass" if score_pass else "fail",
        "score_denominator": tallies["score"]["expected"],
        "roles": tallies,
    }


_CSV_LIMIT = 8_000_000
_MAX_COLUMNS = 512
_MAX_RECORD_LENGTH = 65_536


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("CSV digest must be 64 lowercase hexadecimal characters")
    return value


def _literal(value, *, empty=False):
    if (type(value) is not str or not (0 if empty else 1) <= len(value) <= 128
            or value != value.strip()
            or any(ord(c) < 32 or 0x7f <= ord(c) <= 0x9f or 0xd800 <= ord(c) <= 0xdfff
                   or c == "\ufeff" for c in value)):
        raise ValueError("CSV declarations must use bounded literal text without control codes")
    return value


def _columns(value):
    if type(value) is not list or not 1 <= len(value) <= _MAX_COLUMNS:
        raise ValueError(f"CSV declarations require 1 to {_MAX_COLUMNS} ordered columns")
    columns = []
    identities = set()
    for slot in value:
        _keys(slot, {"role", "unit", "occurrence", "nullable"}, "CSV column")
        fields = tuple(_literal(slot[k]) for k in ("role", "unit", "occurrence"))
        identity = (fields[0], fields[2])
        if identity in identities or any("|" in text for text in fields):
            raise ValueError("CSV columns require unambiguous role and occurrence identities")
        if type(slot["nullable"]) is not bool:
            raise ValueError("CSV column nullable must be boolean")
        identities.add(identity)
        columns.append((*fields, slot["nullable"]))
    return tuple(columns)


def _receipt_plan(plan):
    _keys(plan, {"schema_version", "sha256", "delimiter", "line_ending", "header_mode",
                 "null_token", "columns"}, "CSV contract")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("CSV contract requires schema version 1")
    if plan["delimiter"] not in (",", ";", "\t"):
        raise ValueError("CSV delimiter must be comma, semicolon or tab")
    if plan["line_ending"] not in ("lf", "crlf"):
        raise ValueError("CSV line_ending must be lf or crlf")
    if plan["header_mode"] not in ("typed", "headerless"):
        raise ValueError("CSV header_mode must be typed or headerless")
    return (_digest(plan["sha256"]), _columns(plan["columns"]),
            _literal(plan["null_token"], empty=True))


def _records(text, line_ending):
    """One bounded CSV record per physical line; final terminator optional."""
    start = 0
    while start < len(text):
        j = text.find("\n", start)
        stop = len(text) if j < 0 else j
        if j >= 0 and line_ending == "crlf":
            if j == start or text[j - 1] != "\r":
                yield None
                return
            stop -= 1
        if not 1 <= stop - start <= _MAX_RECORD_LENGTH:
            yield None
            return
        record = text[start:stop]
        if "\r" in record:
            yield None
            return
        yield record
        if j < 0:
            return
        start = j + 1


def _record_fields(record, delimiter, field_pattern):
    if record is None:
        return None
    fields = []
    start = 0
    while True:
        match = field_pattern.match(record, start)
        if match is None:
            return None
        text = match[2] if match[1] is None else match[1].replace('""', '"')
        fields.append(text)
        stop = match.end()
        if stop == len(record):
            return fields
        if record[stop] != delimiter:
            return None
        start = stop + 1


def _first_difference(expected, observed):
    for index, (a, b) in enumerate(zip(expected, observed), 1):
        if a != b:
            return index
    return None if len(expected) == len(observed) else min(len(expected), len(observed)) + 1


def audit_typed_csv_receipt(plan, raw, *, declared_manifest=None):
    """Check a pinned CSV against a frozen ordered structural contract.

    Typed header tokens are literal role|unit|occurrence triples. Headerless
    input needs a separately supplied manifest (schema_version, sha256,
    columns) tied to the same bytes. The caller establishes its authority;
    agreement here cannot authenticate a publisher, physical quantity, or
    acquisition identity. No measurement is converted or scored. Reports
    contain only counts, verdicts and 1-based coordinates, never tokens.
    """
    expected_sha, columns, null_token = _receipt_plan(plan)
    mode = plan["header_mode"]
    manifest_columns = None
    manifest_sha = None
    if declared_manifest is not None:
        if mode != "headerless":
            raise ValueError("An external CSV column manifest is only used with headerless mode")
        _keys(declared_manifest, {"schema_version", "sha256", "columns"}, "CSV column manifest")
        if (type(declared_manifest["schema_version"]) is not int
                or declared_manifest["schema_version"] != 1):
            raise ValueError("CSV column manifest requires schema version 1")
        manifest_sha = _digest(declared_manifest["sha256"])
        manifest_columns = _columns(declared_manifest["columns"])
    if type(raw) is not bytes or len(raw) > _CSV_LIMIT:
        raise ValueError(f"CSV input must be bytes of at most {_CSV_LIMIT} bytes")
    report = {
        "protocol": "typed-csv-structural-receipt-v1",
        "status": "hold",
        "reason": "digest_mismatch",
        "digest_matches": False,
        "header_mode": mode,
        "schema_evidence": "none",
        "independent_semantics_verified": False,
        "columns_expected": len(columns),
        "rows_checked": 0,
        "null_slots": 0,
    }

    def stop(reason, *, row=None, column=None, width=None):
        report["reason"] = reason
        if row is not None:
            report["physical_row"] = row
        if column is not None:
            report["column"] = column
        if width is not None:
            report["columns_observed"] = width
        return report

    if sha256(raw).hexdigest() != expected_sha:
        return report
    report["digest_matches"] = True
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        return stop("invalid_utf8")
    if content.startswith("\ufeff"):
        return stop("invalid_utf8_bom")
    if "\x00" in content:
        return stop("invalid_nul")
    delim = plan["delimiter"]
    # An unquoted field excludes the delimiter and quotes. Quoting may only
    # start at the first character of a field; doubled quotes escape quotes.
    token_pattern = re.compile(r'"((?:[^"]|"")*)"|([^"' + re.escape(delim) + r']*)')
    header = tuple("|".join(slot[:3]) for slot in columns)
    for row, record in enumerate(_records(content, plan["line_ending"]), 1):
        is_header = mode == "typed" and row == 1
        if row > _LIMIT + int(mode == "typed"):
            return stop("data_row_limit", row=row)
        fields = _record_fields(record, delim, token_pattern)
        if fields is None:
            return stop("invalid_csv_record", row=row)
        if len(fields) != len(columns):
            return stop("row_width_mismatch", row=row, width=len(fields))
        if is_header:
            index = _first_difference(header, fields)
            if index is not None:
                return stop("ordered_header_mismatch", row=row, column=index)
            report["schema_evidence"] = "literal_typed_header"
            continue
        row_nulls = 0
        for index, (field, slot) in enumerate(zip(fields, columns), 1):
            if field == "":
                if null_token != "" or not slot[3]:
                    return stop("null_policy_mismatch", row=row, column=index)
            elif field != null_token:
                continue
            elif not slot[3]:
                return stop("null_policy_mismatch", row=row, column=index)
            row_nulls += 1
        report["null_slots"] += row_nulls
        report["rows_checked"] += 1

    if not report["rows_checked"]:
        return stop("no_data_rows")
    if mode == "headerless":
        if manifest_columns is None:
            return stop("column_evidence_missing")
        if manifest_sha != expected_sha:
            return stop("column_manifest_digest_mismatch")
        index = _first_difference(columns, manifest_columns)
        if index is not None:
            return stop("ordered_manifest_mismatch", column=index)
        report["schema_evidence"] = "caller_declared_exact_byte_manifest"
    report["status"] = "pass"
    report["reason"] = "structural_agreement"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plan", type=Path, help="Independently declared UTF-8 JSON row-role plan")
    parser.add_argument("values", type=Path, help="UTF-8 JSON with one value per declared row")
    parser.add_argument("--typed-csv", action="store_true",
                        help="Check exact CSV bytes against an ordered structural contract")
    parser.add_argument("--column-manifest", type=Path,
                        help="Separate bound JSON column declaration for a headerless CSV")
    args = parser.parse_args(argv)
    if args.column_manifest is not None and not args.typed_csv:
        parser.error("--column-manifest requires --typed-csv")

    def read_json(path):
        return load_document(_read_input(path, raw_bytes=True).decode("utf-8"))

    try:
        plan = read_json(args.plan)
        if args.typed_csv:
            manifest = read_json(args.column_manifest) if args.column_manifest is not None else None
            report = audit_typed_csv_receipt(
                plan, _read_input(args.values, raw_bytes=True), declared_manifest=manifest)
        else:
            report = audit_saved_phase_integrity(plan, read_json(args.values))
    except (ValueError, OSError) as exc:
        print(f"phase integrity rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
