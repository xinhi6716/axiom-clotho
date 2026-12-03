#!/usr/bin/env python3
"""Bound a frozen linear recipe contrast under one coherent nuisance vector.

Model weights are declared in supplied raw feature units. Both recipes share
each named nuisance; their remaining bounded residuals are independent knobs
in the feasible set, not random variables. Scores are not measured outcomes.
No fitting, preprocessing, calibration, feature search or privacy guarantee.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs

MAX_BYTES = 1_000_000
MAX_FEATURES = 48
MAX_NUISANCES = 32
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _fields(obj, keys):
    if type(obj) is not dict or set(obj) != keys:
        raise ValueError("unexpected fields in model receipt")


def _ids(obj, low, high):
    if type(obj) is not dict or not low <= len(obj) <= high:
        raise ValueError("declared field count outside its bounded schema")
    if any(type(k) is not str or ID.fullmatch(k) is None for k in obj):
        raise ValueError("invalid model, feature or nuisance field name")


def _range(raw):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError("an exact closed decimal interval needs two endpoints")
    low, high = map(decimal, raw)
    if low > high:
        raise ValueError("closed interval endpoints are reversed")
    return low, high


def _end(coeff, interval, *, upper):
    if coeff == 0:
        return interval[0]
    return interval[int((coeff > 0) == upper)]


def _single(intercept, w, ranges, fields):
    nominal = intercept
    linear = {i: Fraction() for i in ranges}
    residuals = {}
    _fields(fields, set(w))
    for f in w:
        row = fields[f]
        _fields(row, {"nominal","loadings","residual"})
        nominal += w[f]*decimal(row["nominal"])
        source = row["loadings"]
        _ids(source, 0, len(ranges))
        if source.keys() - ranges.keys():
            raise ValueError("unknown shared nuisance in feature equation")
        for i,val in source.items():
            linear[i] += w[f]*decimal(val)
        residuals[f] = _range(row["residual"])
    return nominal,linear,residuals


def _one_arm_range(data,w,ranges):
    c,load,res = data
    def calc(up):
        return c+sum(load[i]*_end(load[i],ranges[i],upper=up) for i in ranges)+sum(
            w[f]*_end(w[f],res[f],upper=up) for f in w)
    return calc(False),calc(True)


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("receipt must be nonempty bounded bytes")
    pin=sha256(raw_bytes).hexdigest()
    if pin != expected_sha256:
        raise ValueError("exact receipt SHA-256 differs from the external pin")
    r=json.loads(raw_bytes.decode("utf-8"),object_pairs_hook=unique_pairs)
    _fields(r,{"model","nuisances","recipes"})
    m=r["model"]
    _fields(m,{"intercept","coefficients"})
    _ids(m["coefficients"],1,MAX_FEATURES)
    _ids(r["nuisances"],0,MAX_NUISANCES)
    w={f:decimal(m["coefficients"][f]) for f in sorted(m["coefficients"])}
    ranges={i:_range(r["nuisances"][i]) for i in sorted(r["nuisances"])}
    _fields(r["recipes"],{"baseline","candidate"})
    a,b=(_single(decimal(m["intercept"]),w,ranges,r["recipes"][arm])
         for arm in ("baseline","candidate"))
    coupling={i:b[1][i]-a[1][i] for i in ranges}
    alo,ahi=_one_arm_range(a,w,ranges)
    blo,bhi=_one_arm_range(b,w,ranges)

    def witness(up):
        u={i:_end(coupling[i],ranges[i],upper=up) for i in ranges}
        ra={f:_end(-w[f],a[2][f],upper=up) for f in w}
        rb={f:_end(w[f],b[2][f],upper=up) for f in w}
        score_a=a[0]+sum(a[1][i]*u[i] for i in ranges)+sum(w[f]*ra[f] for f in w)
        score_b=b[0]+sum(b[1][i]*u[i] for i in ranges)+sum(w[f]*rb[f] for f in w)
        return score_b-score_a, {
            "shared_nuisances":{i:str(x) for i,x in u.items()},
            "baseline_residuals":{f:str(x) for f,x in ra.items()},
            "candidate_residuals":{f:str(x) for f,x in rb.items()},
            "baseline_score":str(score_a),"candidate_score":str(score_b),
        }
    lo,lowest=witness(False)
    hi,highest=witness(True)
    return {
        "scope":"EXACT_DECLARED_FROZEN_LINEAR_MARGIN_NOT_FIT_OR_PHYSICAL_RANK",
        "sha256":pin,
        "fits_performed":0,
        "baseline_score_range":[str(alo),str(ahi)],
        "candidate_score_range":[str(blo),str(bhi)],
        "independent_arm_relaxation":[str(blo-ahi),str(bhi-alo)],
        "paired_margin":{"minimum":str(lo),"maximum":str(hi)},
        "nuisance_margin_loadings":{i:str(x) for i,x in coupling.items()},
        "ordering":("CANDIDATE_ALWAYS_HIGHER" if lo>0 else "BASELINE_ALWAYS_HIGHER" if hi<0 else
                    "ALL_TIE" if lo==hi==0 else "CANDIDATE_NEVER_LOWER" if lo==0 else
                    "BASELINE_NEVER_LOWER" if hi==0 else "BOTH_STRICT_ORDERS_POSSIBLE"),
        "minimum_witness":lowest,"maximum_witness":highest,
    }


def main(argv=None):
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("receipt",type=Path)
    pa.add_argument("--expected-sha256",required=True)
    args=pa.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            raw=handle.read(MAX_BYTES+1)
        result=audit(raw,args.expected_sha256)
    except (OSError,ValueError,RecursionError) as exc:
        print(f"frozen linear recipe margin unavailable: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
