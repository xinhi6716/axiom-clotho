#!/usr/bin/env python3
"""Check a frozen passive calibration design against a signed target row.

The declared linear nuisance is s*d + i*(r + q*k): s is the signed
slew coefficient, i signed current, and q the declared path state ±1.
Ranks concern exact supplied coordinates only; they do not certify actual
currents, route, heat history, conditioning, held values, or measurement.
A separate capture group must supply a held passive row with the same
coordinates. An unestimable target or absent matched holdout remains HOLD.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, budget, unique_fields
else:
    from audit_paired_current_dwell import number, budget, unique_fields

MAX_BYTES = 128_000
MAX_ROWS = 256
ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")


def _key(x):
    if type(x) is not str or not ID.fullmatch(x):
        raise ValueError("invalid frozen row or capture group ID")
    return x


def _row(x, role):
    if type(x) is not dict or x.keys() != {"id", "capture_group", "s", "i", "q"}:
        raise ValueError(f"unexpected {role} row fields")
    q = x["q"]
    if type(q) is not int or q not in (-1, 1):
        raise ValueError("path state q must be integer ±1")
    s, i = number(x["s"]), number(x["i"])
    return _key(x["id"]), _key(x["capture_group"]), (s, i, q)


def _coords(row):
    s, i, q = row
    return s, i, i*q


def _insert(basis, values):
    row = list(values)
    for p, vector in sorted(basis.items()):
        a = row[p]
        row = [x-a*y for x,y in zip(row,vector)]
        budget(*row)
    pivot = next((j for j, x in enumerate(row) if x), None)
    if pivot is None:
        return False
    new = tuple(x / row[pivot] for x in row)
    budget(*new)
    basis[pivot] = new
    return True


def audit(plan):
    if type(plan) is not dict or plan.keys() != {"fit_passive", "held_passive", "target"}:
        raise ValueError("unexpected design fields")
    fit, held = plan["fit_passive"], plan["held_passive"]
    if (type(fit) is not list or type(held) is not list or not fit or
        len(fit)+len(held)>MAX_ROWS):
        raise ValueError("need a nonempty and bounded passive calibration design")
    fit, held = ([_row(x,kind) for x in rows] for kind,rows in (("fit",fit),("held",held)))
    target = _row(plan["target"], "target")
    if len({x[0] for x in fit+held+[target]}) != len(fit)+len(held)+1:
        raise ValueError("row IDs must be distinct across roles")
    fit_groups = {g for _,g,_ in fit}
    held_groups = {g for _,g,_ in held}
    overlap = sorted((fit_groups & held_groups) | ({target[1]} & (fit_groups | held_groups)))
    basis = {}
    for _,_,x in fit:
        _insert(basis, _coords(x))
    rank = len(basis)
    estimable = not _insert(basis.copy(), _coords(target[2]))
    # Matching declared coordinates is stronger than matching the induced
    # nuisance row: q changes leave i*q identical at i==0.
    match = sorted(name for name,g,x in held
                   if x == target[2] and g not in fit_groups and g != target[1])
    holds = []
    if overlap:
        holds.append("CAPTURE_GROUP_REUSED_ACROSS_ROLES")
    if not estimable:
        holds.append("TARGET_NOT_ESTIMABLE_FROM_PASSIVE_FIT")
    if not match:
        holds.append("NO_INDEPENDENT_TARGET_MATCHED_PASSIVE_HOLDOUT")
    return {"status":"HOLD" if holds else "DESIGN_READY",
            "scope":"DECLARED_LINEAR_DESIGN_AND_CAPTURE_ROSTER_ONLY",
            "fit_rank": rank, "target_estimable": estimable,
            "matched_holdout_ids":match, "reused_capture_groups":overlap,
            "hold_reasons":holds}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.plan.open("rb") as f:
            raw=f.read(MAX_BYTES+1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest()!=args.expected_sha256:
            raise ValueError("design size or external SHA-256 mismatch")
        result=audit(json.loads(raw.decode("utf8"),object_pairs_hook=unique_fields))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        print(json.dumps({"status":"INVALID","reason":str(exc)},sort_keys=True))
        return 2
    print(json.dumps(result,sort_keys=True))
    return 0 if result["status"]=="DESIGN_READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())
