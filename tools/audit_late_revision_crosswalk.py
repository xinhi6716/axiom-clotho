#!/usr/bin/env python3
"""Audit contrast across explicitly qualified pairs of early and late revisions.

One frozen physical roster, fixed stratum sizes, and one endpoint definition.
An independent complete crosswalk lists admissible revision pairs: matching
local revision names or taking their Cartesian product is not a substitute.
Missing late outcomes must be defined binary outcomes. An optional separately
certified exact total constrains each candidate. Incompatible candidates are
reported; no compatible pair means the receipts conflict. The result is the
exact extrema, not a dense support or authentication of the receipt claims.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

try:
    from .audit_late_stratum_success_contrast import SCOPE, _count, _fields, _identity, _unique_fields
except ImportError:
    from audit_late_stratum_success_contrast import SCOPE, _count, _fields, _identity, _unique_fields


MAX_BYTES = 2_000_000
MAX_ROWS = 10_000
MAX_VERSIONS = 64
MAX_CELLS_TIMES_PAIRS = 200_000


def audit(data):
    base = ("roster", "early", "late", "crosswalk")
    if type(data) is not dict:
        raise ValueError("expected a revision audit object")
    _fields(data, (*base, "aggregate") if "aggregate" in data else base)
    roster = data["roster"]
    _fields(roster, (*SCOPE, "source_id", "cells", "n_a",
                     "missing_outcomes_are_defined_binary"))
    for k in SCOPE:
        _identity(roster[k])
    if roster["missing_outcomes_are_defined_binary"] is not True:
        raise ValueError("missing outcomes must be defined and binary")
    cells = roster["cells"]
    if type(cells) is not list or not 2 <= len(cells) <= MAX_ROWS:
        raise ValueError("expected bounded labeled physical roster")
    frozen = {_identity(x) for x in cells}
    if len(frozen) != len(cells):
        raise ValueError("duplicate cell identity")
    na = _count(roster["n_a"], 1, len(cells)-1)
    nb = len(cells)-na
    sources = {"roster": _identity(roster["source_id"])}

    def qualify(name, extra, certified):
        receipt = data[name]
        _fields(receipt, (*SCOPE, "source_id", *extra))
        source = _identity(receipt["source_id"])
        if any(_identity(receipt[k]) != roster[k] for k in SCOPE):
            raise ValueError("revision evidence scope must match the frozen roster and endpoint")
        if certified and (source in sources.values() or receipt["independently_certified"] is not True):
            raise ValueError("crosswalk and aggregate require distinct certified evidence")
        sources[name] = source
        return receipt

    def revisions(name, key):
        objects = qualify(name, ("versions",), False)["versions"]
        if type(objects) is not list or not 1 <= len(objects) <= MAX_VERSIONS:
            raise ValueError("version count outside bounded range")
        out = {}
        for obj in objects:
            _fields(obj, ("version_id", key))
            version = _identity(obj["version_id"])
            if version in out:
                raise ValueError("duplicate local revision identifier")
            out[version] = obj[key]
        return out

    early, late = revisions("early", "a_cells"), revisions("late", "outcomes")
    for identity, assigned in early.items():
        if type(assigned) is not list or len(assigned) != na:
            raise ValueError("early revision changes frozen stratum cardinality")
        members = {_identity(x) for x in assigned}
        if len(members) != na or not members <= frozen:
            raise ValueError("early revision contains repeated or foreign physical cells")
        early[identity] = members
    for rev in late.values():
        _fields(rev, frozen)
        for value in rev.values():
            if value is not None:
                _count(value, 0, 1)
    crosswalk = qualify("crosswalk", ("independently_certified", "exhaustive", "pairs"), True)
    if crosswalk["exhaustive"] is not True:
        raise ValueError("crosswalk must declare all admissible pairs")
    rows = crosswalk["pairs"]
    if type(rows) is not list or not rows or len(rows)*len(cells) > MAX_CELLS_TIMES_PAIRS:
        raise ValueError("expected nonempty bounded crosswalk")
    edges = set()
    for row in rows:
        if (type(row) is not list or len(row) != 2
                or any(type(x) is not str for x in row)
                or row[0] not in early or row[1] not in late or tuple(row) in edges):
            raise ValueError("crosswalk contains repeated or unknown version pair")
        edges.add(tuple(row))
    total = None
    if "aggregate" in data:
        ag = qualify("aggregate", ("independently_certified", "total_success"), True)
        total = _count(ag["total_success"], 0, len(cells))
    lower = upper = None
    excluded = 0
    for e, l in sorted(edges):
        group, values = early[e], late[l]
        a = b = ma = mb = 0
        for cell, v in values.items():
            if cell in group:
                a += v == 1
                ma += v is None
            else:
                b += v == 1
                mb += v is None
        if total is None:
            lo, hi = (0, mb), (ma, 0)
        else:
            m = total-a-b
            if not 0 <= m <= ma+mb:
                excluded += 1
                continue
            xlo, xhi = max(0, m-mb), min(ma, m)
            lo, hi = (xlo, m-xlo), (xhi, m-xhi)

        def edge(completion):
            x, y = completion
            return (Fraction(a+x, na)-Fraction(b+y, nb),
                    dict(early_version=e, late_version=l, missing_success=[x,y],
                         total_success=a+b+x+y))

        low_pair, high_pair = edge(lo), edge(hi)
        if lower is None or low_pair[0] < lower[0]:
            lower = low_pair
        if upper is None or high_pair[0] > upper[0]:
            upper = high_pair
    if lower is None:
        raise ValueError("counts conflict: no crosswalk pair compatible with same-roster total")
    low, lw = lower
    high, hw = upper
    return dict(scope={k: roster[k] for k in SCOPE}, source_ids=sources, enrolled=[na,nb],
                paired_revision_count=len(edges), incompatible_pairs=excluded,
                contrast_bounds=dict(lower_inclusive=str(low), upper_inclusive=str(high)),
                direction="A_GREATER" if low > 0 else "B_GREATER" if high < 0 else None,
                endpoint_witnesses=dict(lower=lw, upper=hw))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("input exceeds receipt byte limit")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
