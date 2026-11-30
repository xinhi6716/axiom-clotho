"""Check a saved replay against a separate declared row-role and value contract."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("plan", type=Path, help="Independently declared UTF-8 JSON row-role plan")
    parser.add_argument("values", type=Path, help="UTF-8 JSON with one value per declared row")
    args = parser.parse_args(argv)
    try:
        docs = [load_document(_read_input(p, raw_bytes=True).decode("utf-8"))
                for p in (args.plan, args.values)]
        report = audit_saved_phase_integrity(*docs)
    except (ValueError, OSError) as exc:
        print(f"phase integrity rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
