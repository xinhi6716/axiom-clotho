#!/usr/bin/env python3
"""Check one independently calibrated resistance against held passive tap drops.

Use a shared resistance, not a separate best resistance for every current.
Inputs declare topology, the same physical force/sense footprint, certified
held current/differential voltage intervals, and the passive linear model.
The receipt does not authenticate a calibration or measure an internal node.
Nonempty compatibility is not proof of linearity, fixture identity, or effect.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

MAX_BYTES = 192_000
MAX_POINTS = 512
N = re.compile(r"[+-]?[0-9]+(?:/[0-9]+|\.[0-9]+)?")
IDENTITY = re.compile(r"[A-Za-z0-9_.:-]{1,80}")


def _keys(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError("unexpected or incomplete passive closure fields")


def _id(x):
    if type(x) is not str or not IDENTITY.fullmatch(x):
        raise ValueError("invalid scope identity")
    return x


def _num(x):
    if type(x) is int and abs(x) <= 10**48:
        return Fraction(x)
    if type(x) is str and len(x) <= 64 and N.fullmatch(x):
        return Fraction(x)
    raise ValueError("expected a bounded exact rational")


def _range(xs):
    if type(xs) is not list or len(xs)!=2:
        raise ValueError("expected an inclusive rational interval")
    a,b=map(_num,xs)
    if a>b:
        raise ValueError("inverted interval")
    return a,b


def _encode(interval):
    return [str(x) for x in interval]


def audit(doc):
    scope_keys=("path_id","fixture_epoch_id","force_sense_map_id")
    _keys(doc,(*scope_keys,"calibration","held_points"))
    scope={k:_id(doc[k]) for k in scope_keys}
    cal=doc["calibration"]
    _keys(cal,(*scope_keys,"calibration_id","passive_linear_same_path",
               "independent_of_held_points","resistance_ohm"))
    def check_scope(x):
        if any(_id(x[k])!=v for k,v in scope.items()):
            raise ValueError("fixture epoch or force/sense scope mismatch")
    check_scope(cal)
    cid=_id(cal["calibration_id"])
    if cal["passive_linear_same_path"] is not True or cal["independent_of_held_points"] is not True:
        raise ValueError("require independently scoped passive calibration")
    a,b=_range(cal["resistance_ohm"])
    if a<0:
        raise ValueError("passive resistance interval must be nonnegative")
    points=doc["held_points"]
    if type(points) is not list or not 2<=len(points)<=MAX_POINTS:
        raise ValueError("expect two or more bounded held points")
    lo,hi=a,b
    lo_w=hi_w=("CALIBRATION",cid)
    seen=set()
    rows=[]
    for p in points:
        _keys(p,(*scope_keys,"held_point_id","held_out","current_a","tap_drop_v"))
        check_scope(p)
        if p["held_out"] is not True:
            raise ValueError("each point must be held and separately scoped")
        pid=_id(p["held_point_id"])
        if pid in seen:
            raise ValueError("duplicate held point identity")
        seen.add(pid)
        current=_num(p["current_a"])
        if current==0:
            raise ValueError("zero current is not an informative resistance anchor")
        v0,v1=_range(p["tap_drop_v"])
        low,high=sorted((v0/current,v1/current))
        rows.append(dict(held_point_id=pid,resistance_ohm=_encode((low,high)),
                         individually_compatible_with_calibration=max(low,a)<=min(high,b)))
        if low>lo:
            lo,lo_w=low,("HELD_POINT",pid)
        if high<hi:
            hi,hi_w=high,("HELD_POINT",pid)
    return dict(scope=scope,calibration_id=cid,declared_resistance_ohm=_encode((a,b)),
                held_points=rows,
                status="COMPATIBLE_NOT_VALIDATED" if lo<=hi else "NO_COMMON_CALIBRATED_RESISTANCE",
                shared_resistance_ohm=_encode((lo,hi)) if lo<=hi else None,
                separately_compatible=all(p["individually_compatible_with_calibration"] for p in rows),
                extremal_constraint_witnesses={
                    k:dict(kind=w[0],id=w[1],resistance_ohm=str(x))
                    for k,w,x in (("lower",lo_w,lo),("upper",hi_w,hi))})


def _unique(rows):
    obj={}
    for k,v in rows:
        if k in obj:
            raise ValueError("duplicate JSON key")
        obj[k]=v
    return obj


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            data=f.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:
            raise ValueError("receipt exceeds size limit")
        report=audit(json.loads(data,object_pairs_hook=_unique))
    except (OSError,ValueError,ZeroDivisionError,OverflowError,RecursionError) as e:
        parser.exit(2,f"passive closure receipt rejected: {e}\n")
    print(json.dumps(report,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
