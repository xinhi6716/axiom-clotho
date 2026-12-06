#!/usr/bin/env python3
"""Check a frozen passive calibration design against a signed target row.

The declared linear nuisance is s*d + i*(r + q*k): s is the signed
slew coefficient, i signed current, and q the declared path state ±1.
Ranks concern exact supplied coordinates only; they do not certify actual
currents, route, heat history, conditioning, held values, or measurement.
An optional frozen weight witness must reconstruct that target exactly and
obey a worst-case bound for declared signed fit errors. Optional frozen
common terms provide a signed loading per fit row and one hard radius
per term. Each loading has either a fixed factor or inclusive factor_lo and
factor_hi bounds. Loading intervals, common terms, and row residuals are
mutually unconstrained inside their declared bounds: intervals do not imply
matched coefficients or paired endpoints. Per-row radii describe residuals
only. The tool does not infer shared terms from common equipment. The radii
are declared hard bounds, not standard uncertainties or benchmarks;
this verifies the supplied witness, not existence of a better one.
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


MAX_SHARED_TERMS = 64


def _shared_bounds(terms, weights, fit_ids):
    if type(terms) is not list or not 1 <= len(terms) <= MAX_SHARED_TERMS:
        raise ValueError("need a nonempty bounded frozen shared error term roster")
    seen = set()
    report = {}
    total = Fraction()
    any_bounded = False
    for term in terms:
        if type(term) is not dict or term.keys() != {"term_id", "radius_v", "loadings"}:
            raise ValueError("unexpected shared error term fields")
        key = _key(term["term_id"])
        radius = number(term["radius_v"])
        loads = term["loadings"]
        if (key in seen or radius < 0 or type(loads) is not list or
            not 1 <= len(loads) <= len(fit_ids)):
            raise ValueError("invalid shared error term")
        seen.add(key)
        fit_seen = set()
        lo = hi = Fraction()
        bounded = False
        for loading in loads:
            if type(loading) is not dict or loading.keys() not in (
                {"fit_id", "factor"}, {"fit_id", "factor_lo", "factor_hi"}
            ):
                raise ValueError("expected one fixed or interval signed fit loading")
            row = _key(loading["fit_id"])
            if "factor" in loading:
                low = high = number(loading["factor"])
            else:
                low, high = number(loading["factor_lo"]), number(loading["factor_hi"])
                bounded = True
            if low > high:
                raise ValueError("reversed shared loading interval")
            if row not in fit_ids or row in fit_seen or (low == high == 0):
                raise ValueError("shared loadings must name distinct fit rows and nonzero factors")
            fit_seen.add(row)
            weight = weights.get(row, 0)
            a, b = weight * low, weight * high
            lo += min(a, b)
            hi += max(a, b)
            budget(a, b, lo, hi)
        # One common error multiplies the total signed loading. Under the
        # declared product set both endpoints are attainable; the symmetric
        # common term makes each term attain either sign of its worst case.
        worst = max(abs(lo), abs(hi)) * radius
        total += worst
        budget(worst, total)
        details = {"radius_v": str(radius), "worst_case_error_v": str(worst)}
        if bounded:
            details.update(signed_target_loading_lo=str(lo), signed_target_loading_hi=str(hi))
        else:
            details["signed_target_loading"] = str(lo)
        report[key] = details
        any_bounded |= bounded
    return total, dict(sorted(report.items())), any_bounded


def _reconstruction(payload, fit, target):
    keys = {"weights", "max_target_error_v"}
    if type(payload) is not dict or payload.keys() not in (keys, keys | {"shared_error_terms"}):
        raise ValueError("unexpected signed reconstruction fields")
    rows = payload["weights"]
    if type(rows) is not list or len(rows)>len(fit):
        raise ValueError("invalid number of frozen reconstruction weights")
    cap = number(payload["max_target_error_v"])
    if cap < 0:
        raise ValueError("target error limit must be nonnegative")
    by_id = {name: _coords(x) for name,_,x in fit}
    used = {}
    total = [Fraction(), Fraction(), Fraction()]
    error = Fraction()
    for row in rows:
        if type(row) is not dict or row.keys() != {"fit_id", "weight", "max_abs_error_v"}:
            raise ValueError("unexpected signed weight fields")
        key = _key(row["fit_id"])
        if key not in by_id or key in used:
            raise ValueError("weights must name distinct fit rows only")
        w, err = number(row["weight"]), number(row["max_abs_error_v"])
        if not w or err < 0:
            raise ValueError("use nonzero signed weights with nonnegative fit error radii")
        used[key] = w
        total = [v + w*x for v,x in zip(total,by_id[key])]
        error += abs(w)*err
        budget(*total,error)
    exact = tuple(total) == _coords(target)
    extra = {}
    scope = "DECLARED_CARTESIAN_HARD_BOUNDS"
    if "shared_error_terms" in payload:
        shared, details, bounded = _shared_bounds(payload["shared_error_terms"], used, by_id.keys())
        extra = {"row_residual_error_v":str(error) if exact else None,
                 "shared_term_error_v":str(shared) if exact else None,
                 "shared_terms": details if exact else None}
        error += shared
        budget(error)
        scope = ("DECLARED_CARTESIAN_RESIDUALS_AND_BOUNDED_SIGNED_COMMON_LOADINGS"
                 if bounded else "DECLARED_CARTESIAN_RESIDUALS_AND_FIXED_SIGNED_COMMON_LOADINGS")
    return {"rows_with_nonzero_weight":len(used),
            "exact_target_reconstruction":exact,
            "worst_case_target_error_v":str(error) if exact else None,
            "max_target_error_v":str(cap),
            "max_target_error_met":error <= cap if exact else None,
            "error_scope":scope, **extra}


def audit(plan):
    keys = {"fit_passive", "held_passive", "target"}
    if type(plan) is not dict or plan.keys() not in (keys, keys | {"reconstruction"}):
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
    extra = {}
    if "reconstruction" in plan:
        c = _reconstruction(plan["reconstruction"], fit, target[2])
        if not c["exact_target_reconstruction"]:
            holds.append("FROZEN_WEIGHTS_DO_NOT_RECONSTRUCT_TARGET")
        elif not c["max_target_error_met"]:
            holds.append("FROZEN_WEIGHT_ERROR_EXCEEDS_TARGET_LIMIT")
        extra["reconstruction"] = c
    return {"status":"HOLD" if holds else "DESIGN_READY",
            "scope":"DECLARED_LINEAR_DESIGN_AND_CAPTURE_ROSTER_ONLY",
            "fit_rank": rank, "target_estimable": estimable,
            "matched_holdout_ids":match, "reused_capture_groups":overlap,
            "hold_reasons":holds, **extra}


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
