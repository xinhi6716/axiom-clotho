"""Audit occurrence capacity under a declared projection, without using row order."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata

_MAX_ROWS = 20_000
_MAX_COLUMNS = 32
_UNRESOLVED_SCOPES = {"unknown", "unreported", "not_reported"}
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,4})?")


def _label(value):
    return (type(value) is str and 1 <= len(value) <= 256 and value == value.strip()
            and not any(unicodedata.category(ch) in {"Cc", "Cs"} for ch in value))


def _columns(columns):
    if type(columns) is not list or not 1 <= len(columns) <= _MAX_COLUMNS:
        raise ValueError("expected a bounded nonempty column roster")
    for column in columns:
        if (type(column) is not list or len(column) != 2
                or type(column[0]) is not str or column[0] not in {"text", "integer", "decimal"}
                or not _label(column[1])):
            raise ValueError("columns must declare a supported type and an exact unit")
    return columns


def _coordinate(value, kind):
    if kind == "text" and _label(value):
        return value
    if kind == "integer" and type(value) is int and -(2**63) <= value < 2**63:
        return value
    if (kind == "decimal" and type(value) is str and len(value) <= 128
            and _NUMBER.fullmatch(value)):
        # Decimal string construction does not round through binary64 or use
        # the current context precision. Fail instead of fitting a tolerance.
        return Decimal(value)
    raise ValueError("invalid coordinate for its declared type")


def _classes(rows, columns, selected):
    if type(rows) is not list or len(rows) > _MAX_ROWS:
        raise ValueError("expected a bounded row roster")
    counts = Counter()
    for row in rows:
        if (type(row) is not list or len(row) != 2 or not _label(row[0])
                or row[0].casefold() in _UNRESOLVED_SCOPES
                or type(row[1]) is not list or len(row[1]) != len(columns)):
            raise ValueError("rows require a literal scope and exactly the declared coordinates")
        scope, values = row
        values = [_coordinate(value, column[0]) for value, column in zip(values, columns)]
        counts[(scope, *(values[index] for index in selected))] += 1
    return counts


def audit_projected_occurrence_capacity(manifest):
    """Count maximum support and classify complete nonreusing assignments.

    Each row is a labeled occurrence scoped by a caller-supplied identifier;
    an occurrence cannot serve two derived rows. Only independently declared
    projection indexes, type/unit metadata and exact values define matches;
    roster order is ignored. The output is aggregate compatibility, not proof
    of authorship, physical identity, source completeness or independence.
    """
    keys = {"schema_version", "source_columns", "derived_columns",
            "source_indices_for_derived", "source_rows", "derived_rows"}
    if (type(manifest) is not dict or set(manifest) != keys
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1):
        raise ValueError("invalid projected occurrence manifest")
    source = _columns(manifest["source_columns"])
    derived = _columns(manifest["derived_columns"])
    projection = manifest["source_indices_for_derived"]
    if (type(projection) is not list or len(projection) != len(derived)
            or any(type(i) is not int or not 0 <= i < len(source) for i in projection)
            or len(set(projection)) != len(projection)):
        raise ValueError("projection must name one distinct source index per derived column")
    if any(source[i] != column for i, column in zip(projection, derived)):
        raise ValueError("projection must preserve declared coordinate types and units")
    capacity = _classes(manifest["source_rows"], source, projection)
    demand = _classes(manifest["derived_rows"], derived, list(range(len(derived))))
    shortage = sum(max(0, wanted - capacity[key]) for key, wanted in demand.items())
    # Labeled assignments in each class are n!/(n-d)!, independently.
    # For any demanded class with n>1 the product is >=2 when feasible.
    count_cap_two = (0 if shortage else 2 if any(capacity[key] > 1 for key in demand) else 1)
    n_derived = sum(demand.values())
    return {
        "schema_version": 1,
        "diagnostic": "projected_occurrence_capacity",
        "source_occurrences": sum(capacity.values()),
        "derived_occurrences": n_derived,
        "maximum_matchable_derived_occurrences": n_derived - shortage,
        "unmatchable_derived_occurrences": shortage,
        "complete_assignments_capped_at_two": count_cap_two,
        "complete_assignment_status": ("impossible", "unique", "ambiguous")[count_cap_two],
    }


def main(argv=None):
    from .budget_comparison import _read_input, load_document

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path, help="bounded JSON manifest")
    args = parser.parse_args(argv)
    try:
        report = audit_projected_occurrence_capacity(load_document(_read_input(args.manifest)))
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "error: invalid projected occurrence manifest or unreadable input\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
