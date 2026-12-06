#!/usr/bin/env python3
"""Bound late A-minus-B success rates despite qualified early-label exchanges.

The physical roster stays fixed. An independent same-scope certificate must
specify both stratum size and a cap of zero, one or two cardinality-preserving
exchanges. Simultaneous exchanges cannot reuse a cell, and two allowed pairings
of the same moved cells count as one corrected membership, not two.
An optional list restricts the qualified (recorded A, recorded B) pairs; if
omitted, all such pairs are possible. Each late label is either a locked
observed binary outcome or an unobserved but well-defined binary outcome.
An independent late total can constrain missing completions but does not
authenticate the grouping. Output is the extrema, not a dense support.
"""

import argparse
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path

try:
    from .audit_late_stratum_success_contrast import SCOPE, _count, _fields, _identity, _unique_fields
except ImportError:
    from audit_late_stratum_success_contrast import SCOPE, _count, _fields, _identity, _unique_fields

MAX_BYTES = 2_000_000
MAX_ROWS = 20_000
MAX_EXCHANGES = 100_000


def audit(data):
    if type(data) is not dict:
        raise ValueError("expected an exchange audit object")
    required = ("observed", "membership")
    _fields(data, (*required, "aggregate") if "aggregate" in data else required)
    obs, membership = data["observed"], data["membership"]
    _fields(obs, (*SCOPE, "observation_source_id", "missing_outcomes_are_defined_binary", "cells"))
    for key in (*SCOPE, "observation_source_id"):
        _identity(obs[key])
    if obs["missing_outcomes_are_defined_binary"] is not True:
        raise ValueError("missing outcomes must be defined and binary")
    used = {obs["observation_source_id"]}

    def qualify(receipt, extra):
        _fields(receipt, (*SCOPE, "source_id", "independently_certified", *extra))
        if any(_identity(receipt[k]) != obs[k] for k in SCOPE):
            raise ValueError("evidence scope must match the frozen cohort and outcome")
        key = _identity(receipt["source_id"])
        if key in used or receipt["independently_certified"] is not True:
            raise ValueError("evidence must declare a distinct certified source")
        used.add(key)
        return key

    mkeys = ("n_a", "max_exchanges")
    if type(membership) is not dict:
        raise ValueError("expected membership receipt object")
    msource = qualify(membership, (*mkeys, "allowed_swaps") if "allowed_swaps" in membership else mkeys)
    budget = _count(membership["max_exchanges"], 0, 2)
    rows = obs["cells"]
    if type(rows) is not list or not 2 <= len(rows) <= MAX_ROWS:
        raise ValueError("expected bounded nonempty physical cell roster")
    na = _count(membership["n_a"], 1, len(rows)-1)
    nb = len(rows)-na
    cell_values, by_group = {}, {"A": [], "B": []}
    n_success, n_missing = [0, 0], [0, 0]
    for row in rows:
        _fields(row, ("cell_id", "recorded_stratum", "late"))
        key = _identity(row["cell_id"])
        group = row["recorded_stratum"]
        if type(group) is not str or group not in by_group or key in cell_values:
            raise ValueError("invalid group or repeated physical cell")
        value = row["late"]
        if value is not None:
            _count(value, 0, 1)
        cell_values[key] = value
        by_group[group].append(key)
        ind = group == "B"
        n_success[ind] += value == 1
        n_missing[ind] += value is None
    if len(by_group["A"]) != na:
        raise ValueError("recorded and certified cardinality must match an exchange model")

    has_two = budget == 2 and na >= 2 and nb >= 2
    a_order, b_order = (sorted(ids) for ids in by_group.values())
    if "allowed_swaps" in membership:
        edges, listed = membership["allowed_swaps"], set()
        if type(edges) is not list or len(edges) > MAX_EXCHANGES or (edges and budget == 0):
            raise ValueError("invalid swap restriction under the frozen budget")
        a_ids, b_ids = set(a_order), set(b_order)
        for edge in edges:
            if (type(edge) is not list or len(edge) != 2
                    or any(type(cell) is not str for cell in edge)
                    or edge[0] not in a_ids or edge[1] not in b_ids or tuple(edge) in listed):
                raise ValueError("swaps must uniquely name (recorded A, recorded B) cells")
            listed.add(tuple(edge))
        singles = len(listed)
        pair_trials = singles*(singles-1)//2 if has_two else 0
        if singles+pair_trials > MAX_EXCHANGES:
            raise ValueError("restricted swap search exceeds work limit")
        ordered = sorted(listed)
        swaps = iter(ordered)

        def double_swaps():
            if not has_two:
                return
            seen = set()
            for first, second in combinations(ordered, 2):
                i, j = first
                k, ell = second
                if i == k or j == ell:
                    continue
                key = (i, k, min(j, ell), max(j, ell))
                if key not in seen:
                    seen.add(key)
                    yield first, second
    else:
        singles = na*nb if budget else 0
        pair_trials = (na*(na-1)//2)*(nb*(nb-1)//2) if has_two else 0
        if singles+pair_trials > MAX_EXCHANGES:
            raise ValueError("unrestricted swap search exceeds work limit")
        swaps = product(a_order, b_order) if budget else iter(())

        def double_swaps():
            if has_two:
                # Every matching exists in the unconstrained graph. One
                # canonical matching is enough per corrected membership.
                for left, right in product(combinations(a_order, 2), combinations(b_order, 2)):
                    yield tuple(zip(left, right))

    total = None
    aggregate_source = None
    if "aggregate" in data:
        ag = data["aggregate"]
        aggregate_source = qualify(ag, ("total_success",))
        h = sum(n_success)
        total = _count(ag["total_success"], h, h+sum(n_missing))
    best_lower = best_upper = None
    count = 0

    def take(edges, a, b, ma, mb):
        nonlocal best_lower, best_upper, count
        count += 1
        if total is None:
            low, high = (0, mb), (ma, 0)
        else:
            m = total-a-b
            xlo, xhi = max(0, m-mb), min(ma, m)
            low, high = (xlo, m-xlo), (xhi, m-xhi)
        def record(which):
            x, y = which
            f = Fraction(a+x, na)-Fraction(b+y, nb)
            witness = dict(missing_success=[x, y], total_success=a+b+x+y)
            if budget == 2:
                witness["swaps"] = [list(edge) for edge in edges]
            else:
                witness["swap"] = list(edges[0]) if edges else None
            return f, witness
        lo, hi = record(low), record(high)
        if best_lower is None or lo[0] < best_lower[0]:
            best_lower = lo
        if best_upper is None or hi[0] > best_upper[0]:
            best_upper = hi

    a0, b0 = n_success
    ma0, mb0 = n_missing
    take((), a0, b0, ma0, mb0)

    def apply(edges):
        ds = dm = 0
        for i, j in edges:
            vi, vj = cell_values[i], cell_values[j]
            ds += (vj == 1)-(vi == 1)
            dm += (vj is None)-(vi is None)
        take(edges, a0+ds, b0-ds, ma0+dm, mb0-dm)

    for pair in swaps:
        apply((pair,))
    for two in double_swaps():
        apply(two)
    lower, lw = best_lower
    upper, uw = best_upper
    return dict(scope={k: obs[k] for k in SCOPE}, membership_source_id=msource,
                aggregate_source_id=aggregate_source, enrolled=[na, nb],
                candidate_membership_count=count,
                contrast_bounds=dict(lower_inclusive=str(lower), upper_inclusive=str(upper)),
                direction="A_GREATER" if lower > 0 else "B_GREATER" if upper < 0 else None,
                endpoint_witnesses={"lower": lw, "upper": uw})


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
