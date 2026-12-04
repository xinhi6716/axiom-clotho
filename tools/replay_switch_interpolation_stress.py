#!/usr/bin/env python3
"""Exact synthetic one-horizon stress replay of distribution interpolation.

Supplied anchor probabilities and pooled comparator are predeclared; this
does not fit them or select settings from the scenarios. Each synthetic wafer
has one process value and counts for a common reporting horizon. Report exact
per-wafer and chip-equal Bernoulli likelihood ratio and Brier; no score for an
unsupported whole roster and no extrapolation or silent fallback.
"""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields

MAX_BYTES=100000
MAX_WAFERS=32
MAX_CHIPS=256
ID=re.compile(r"[A-Za-z0-9_.:-]{1,48}\Z")


def _point(obj):
    if not isinstance(obj,list) or len(obj)!=2:
        raise ValueError("anchors require [process_value,early_probability]")
    x,p=map(number,obj)
    if not 0<=p<=1:
        raise ValueError("anchor probability outside [0,1]")
    return x,p


def _score(e,n,p,pool):
    # A likelihood ratio of zero is valid and represents infinite extra
    # log loss; preserve it instead of a post-hoc probability floor.
    ratio=(p/pool)**e*((1-p)/(1-pool))**(n-e)
    candidate=e*(1-p)**2+(n-e)*p**2
    baseline=e*(1-pool)**2+(n-e)*pool**2
    budget(ratio,candidate,baseline)
    return ratio,candidate,baseline


def _summary(size,ratio,ca,ba):
    return {"chip_count":size,"likelihood_ratio_interpolated_over_pooled":str(ratio),
            "brier_interpolated":str(ca/size),"brier_pooled":str(ba/size),
            "interpolated_minus_pooled_brier":str((ca-ba)/size)}


def audit(raw,expected_sha256):
    if type(raw) is not bytes or not 0<len(raw)<=MAX_BYTES:
        raise ValueError("expected bounded synthetic receipt")
    pin=sha256(raw).hexdigest()
    if pin!=expected_sha256:
        raise ValueError("synthetic receipt differs from external SHA-256")
    s=json.loads(raw.decode('utf-8'),object_pairs_hook=unique_fields)
    if not isinstance(s,dict) or s.keys()!={"anchors","pooled_probability","scenarios"}:
        raise ValueError("expected anchors, pooled_probability and scenarios")
    anchors=s["anchors"]
    if not isinstance(anchors,list) or len(anchors)!=2:
        raise ValueError("expected exactly two predeclared anchors")
    (l,a),(r,b)=map(_point,anchors)
    pool=number(s["pooled_probability"])
    if not l<r or not 0<pool<1:
        raise ValueError("require increasing anchors and interior pooled reference")
    cases=s["scenarios"]
    if not isinstance(cases,dict) or not 1<=len(cases)<=16:
        raise ValueError("expected bounded predeclared case map")
    output={}
    for case,rows in sorted(cases.items()):
        if not ID.fullmatch(case) or not isinstance(rows,dict) or not 1<=len(rows)<=MAX_WAFERS:
            raise ValueError("invalid case or wafer roster")
        enrolled=supported=0
        lr=Q(1)
        c_loss=b_loss=Q(0)
        wafers={}
        for w,row in sorted(rows.items()):
            if not ID.fullmatch(w) or not isinstance(row,dict) or row.keys()!={"process_value","early","total"}:
                raise ValueError("invalid declared wafer or counts")
            x=number(row["process_value"])
            e,n=row["early"],row["total"]
            if type(e) is not int or type(n) is not int or not 0<=e<=n<=MAX_CHIPS or n==0:
                raise ValueError("invalid synthetic counts")
            enrolled+=n
            if enrolled>MAX_CHIPS:
                raise ValueError("synthetic chip budget exceeded")
            if not l<=x<=r:
                wafers[w]={"status":"HOLD_OFF_GRID","process_value":str(x),"chip_count":n}
                continue
            p=((r-x)*a+(x-l)*b)/(r-l)
            ratio,ca,ba=_score(e,n,p,pool)
            supported+=n
            lr*=ratio
            c_loss+=ca
            b_loss+=ba
            budget(lr,c_loss,b_loss)
            wafers[w]={"status":"SCORED","process_value":str(x),"interpolated_probability":str(p),
                       **_summary(n,ratio,ca,ba)}
        summary=_summary(supported,lr,c_loss,b_loss) if supported else None
        output[case]={"scope":"COMPLETE" if enrolled==supported else "HOLD_OFF_GRID",
                      "enrolled_chip_count":enrolled,"supported_chip_count":supported,
                      "wafers":wafers,"whole_roster":summary if enrolled==supported else None,
                      "supported_only":summary}
    return {"scope":"SYNTHETIC_FIXED_ONE_HORIZON_INTERPOLATION_NO_SELECTION",
            "receipt_sha256":pin,"scenarios":output}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    a=p.parse_args(argv)
    try:
        with a.receipt.open("rb") as h:
            out=audit(h.read(MAX_BYTES+1),a.expected_sha256)
    except (OSError,ValueError,RecursionError) as e:
        p.exit(2,f"switch interpolation stress unavailable: {e}\n")
    print(json.dumps(out,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
