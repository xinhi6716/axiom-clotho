#!/usr/bin/env python3
"""Exact top-recipe feasibility under one shared calibration offset.

Each declared score is affine in the same scalar offset with its own bounded
residual. Higher is better by contract. The tool performs no fit or physical
validation, and independent residual boxes are a feasible set, not a model of
statistical independence. Pairwise feasibility alone is not simultaneous top.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_frozen_linear_recipe_margin import _fields, _ids, _range, MAX_BYTES
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_frozen_linear_recipe_margin import _fields, _ids, _range, MAX_BYTES
    from audit_weighted_mean_power import decimal, unique_pairs

MAX_RECIPES=256


def _intersection(window, differences, *, strict):
    lo,hi=window
    lc=hc=True
    for c,m in differences:
        if m==0:
            if c<0 or (strict and c==0): return None
            continue
        edge=-c/m
        if m>0:
            if edge>lo:
                lo,lc=edge,not strict
            elif edge==lo and strict:
                lc=False
        else:
            if edge<hi:
                hi,hc=edge,not strict
            elif edge==hi and strict:
                hc=False
        if lo>hi or (lo==hi and not (lc and hc)):
            return None
    point=lo if lc else (lo+hi)/2
    return lo,hi,lc,hc,point


def audit(raw_bytes,expected_sha256):
    if type(raw_bytes) is not bytes or not 0<len(raw_bytes)<=MAX_BYTES:
        raise ValueError("receipt must be nonempty bounded bytes")
    pin=sha256(raw_bytes).hexdigest()
    if pin!=expected_sha256:
        raise ValueError("exact receipt SHA-256 differs from external pin")
    r=json.loads(raw_bytes.decode("utf-8"),object_pairs_hook=unique_pairs)
    _fields(r,{"offset","recipes"})
    window=_range(r["offset"])
    _ids(r["recipes"],2,MAX_RECIPES)
    lines={}
    for name,row in sorted(r["recipes"].items()):
        _fields(row,{"constant","loading","residual"})
        c,m=decimal(row["constant"]),decimal(row["loading"])
        lo,hi=_range(row["residual"])
        lines[name]=(c+lo,c+hi,m)

    def feasible(name,diffs,strict):
        support=_intersection(window,diffs,strict=strict)
        if support is None: return None
        a,b,ac,bc,t=support
        return {"lower":str(a),"upper":str(b),"lower_closed":ac,"upper_closed":bc,
                "witness_offset":str(t),"witness_scores":{
                    j:str((top if j==name else bottom)+m*t) for j,(bottom,top,m) in lines.items()}}
    out={}
    for name,(floor,ceil,slope) in lines.items():
        competitors=[row for j,row in lines.items() if j!=name]
        # One coherent offset and simultaneous residual witnesses: choose this
        # recipe's upper endpoint and all competitors' lower endpoints.
        diffs=[(ceil-l,slope-m) for l,h,m in competitors]
        # Opposite corner per competitor tests universal ordering; affine
        # differences attain their extrema on the two offset endpoints.
        min_worst_margin=min(min(floor-h+(slope-m)*x for x in window) for l,h,m in competitors)
        out[name] = {"possible_top":feasible(name,diffs,False),
                     "possible_unique_top":feasible(name,diffs,True),
                     "always_top":min_worst_margin>=0,"always_unique_top":min_worst_margin>0,
                     "worst_margin_against_any_competitor":str(min_worst_margin)}
    return {"scope":"ONE_SHARED_AFFINE_OFFSET_EXACT_TOP_FEASIBILITY_NOT_MODEL_FIT",
            "sha256":pin,"fits_performed":0,"offset":[str(x) for x in window],"recipes":out}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    a=p.parse_args(argv)
    try:
        with a.receipt.open("rb") as stream: raw=stream.read(MAX_BYTES+1)
        ans=audit(raw,a.expected_sha256)
    except (OSError,ValueError,RecursionError) as exc:
        print(f"frozen recipe top support unavailable: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(ans,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
