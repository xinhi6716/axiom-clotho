#!/usr/bin/env python3
"""Predict a repeat's operational first-attainment distribution without refit.

The voltage lattice, observation window, threshold, anchors and weights are
frozen prior to evaluation. Fits use interval compatibility on paired
acquisition labels, not a calibrated within-bracket location or physical
switch. Exported state is a numeric CDF-family artifact, not a privacy proof.
"""
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path

if __package__:
    from .compose_iv_physics_residual import _num
    from .iv_common_onset_bins import validate_common_edges
    from .iv_onset_interval_em import fit_interval_pmf
    from .iv_onset_nested_repeat_weights import (_ordinal, fit_repeat_weights, validate_repeat_rows,
                                                 validate_repeat_weight_settings)
    from .prepare_branch_curve_grid import shape, unique_fields
    from .predict_native_ridge_curve_grid import pinned
    from .prepare_portable_ridge_queries import write_new_output
else:
    from compose_iv_physics_residual import _num
    from iv_common_onset_bins import validate_common_edges
    from iv_onset_interval_em import fit_interval_pmf
    from iv_onset_nested_repeat_weights import (_ordinal, fit_repeat_weights, validate_repeat_rows,
                                                validate_repeat_weight_settings)
    from prepare_branch_curve_grid import shape, unique_fields
    from predict_native_ridge_curve_grid import pinned
    from prepare_portable_ridge_queries import write_new_output

SCHEMA="clotho.iv_repeat_onset_histogram.v1"
CONDITION=("geometry_bandwidth","ordinal_bandwidth")
SETTINGS=("threshold_a","feature_anchors","ordinal_anchors",*CONDITION,"pseudocount")


def _settings(raw):
    shape(raw,SETTINGS)
    q,p = _num(raw["threshold_a"]),_num(raw["pseudocount"])
    if q<=0 or not 1e-12<=p<=1e6:
        raise ValueError("invalid onset threshold or smoothing pseudo-mass")
    weights=validate_repeat_weight_settings({k:raw[k] for k in CONDITION})
    a={}
    for name,cond,normal in zip(("feature_anchors","ordinal_anchors"),CONDITION,(_num,_ordinal),strict=True):
        values=raw[name]
        if type(values) is not list or not 1<=len(values)<=12:
            raise ValueError("expected bounded lists of fixed repeat anchors")
        x=[normal(v) for v in values]
        if any(i>=j for i,j in zip(x,x[1:])) or (weights[cond] is None and len(x)!=1):
            raise ValueError("repeat anchors must be strictly ordered; disabled axis needs one anchor")
        a[name]=x
    return dict(threshold_a=q,pseudocount=p,**a,**weights)


def _supports(rows,n):
    validate_repeat_rows(rows)
    supports=[]
    for r in rows:
        x=r["possible_bins"]
        if x is not None:
            if (len(x)>n or any(type(v) is not int or not 0<=v<n for v in x) or
                    any(a>=b for a,b in zip(x,x[1:]))):
                raise ValueError("invalid common-bin repeat support")
        supports.append(None if x is None or len(x)==n else x)
    return supports


def fit_repeat_onset_workflow(edges,rows,settings):
    """Fit every predeclared anchor, or leave the entire artifact unissued."""
    e=validate_common_edges(edges)
    c=_settings(settings)
    n=len(e)+1
    ss=_supports(rows,n)
    order=sorted(range(len(rows)),key=lambda i:(rows[i]["group_id"],rows[i]["device_id"],rows[i]["repeat_id"]))
    s=[ss[i] for i in order]
    rr=[dict(rows[i],possible_bins=ss[i]) for i in order]
    x,j=c["feature_anchors"],c["ordinal_anchors"]
    if len(x)*len(j)*(len(s)+sum(len(z) for z in s if z))>300_000:
        raise ValueError("ordered training work budget exceeded")
    out=dict(schema_version=SCHEMA,edges=e,settings=c,histograms=None)
    matrix=[]
    for f in x:
        plane=[]
        for o in j:
            weights=fit_repeat_weights(rr,f,o,{k:c[k] for k in CONDITION})
            if weights is None:
                return out
            fit=fit_interval_pmf(s,weights,n,c["pseudocount"])
            if fit is None or not fit["converged"]:
                return out
            plane.append(fit["probabilities"])
        matrix.append(plane)
    return dict(out,histograms=matrix)


def _pmf(p,n):
    if type(p) is not list or len(p)!=n:
        raise ValueError("fitted histogram has wrong bin count")
    s=[_num(x) for x in p]
    if any(not 0.0<x<=1.0 for x in s) or abs(math.fsum(s)-1)>1e-12:
        raise ValueError("fitted repeat histogram has nonpositive or invalid probability")
    return s


def _mix_at(anchors,u):
    k=bisect_left(anchors,u)
    if k==0:
        return [(0,1.0)]
    if k==len(anchors):
        return [(k-1,1.0)]
    if u==anchors[k]:
        return [(k,1.0)]
    t=float((Fraction(u)-Fraction(anchors[k-1]))/(Fraction(anchors[k])-Fraction(anchors[k-1])))
    return [(k-1,1.0-t),(k,t)]


def predict_repeat_onset_workflow(model, feature, ordinal):
    """Forecast using a sealed histogram artifact and prospective preread inputs."""
    shape(model,("schema_version","edges","histograms","settings"))
    if model["schema_version"]!=SCHEMA:
        raise ValueError("unsupported fitted repeat-onset artifact")
    e,c=validate_common_edges(model["edges"]),_settings(model["settings"])
    f,o=_num(feature),_ordinal(ordinal)
    x,j=c["feature_anchors"],c["ordinal_anchors"]
    m=model["histograms"]
    flags=dict(feature_outside_anchor_span=c["geometry_bandwidth"] is not None and not x[0]<=f<=x[-1],
               ordinal_outside_anchor_span=c["ordinal_bandwidth"] is not None and not j[0]<=o<=j[-1])
    base=dict(edges=e,threshold_a=c["threshold_a"],**flags)
    if m is None:
        return dict(base,state="HOLD_UNINFORMATIVE_OR_UNCONVERGED",probabilities=None)
    if type(m) is not list or len(m)!=len(x) or any(type(p) is not list or len(p)!=len(j) for p in m):
        raise ValueError("repeat model anchor dimensions disagree")
    clean=[[_pmf(z,len(e)+1) for z in p] for p in m]
    mix=[(i,k,u*v) for i,u in _mix_at(x,f) for k,v in _mix_at(j,o)]
    y=[math.fsum(clean[i][k][b]*w for i,k,w in mix) for b in range(len(e)+1)]
    s=math.fsum(y)
    p=[t/s for t in y]
    return dict(base,state="PREDICTED",probabilities=p)


def _decode(b):
    if type(b) is not bytes or not 0<len(b)<=8_000_000:
        raise ValueError("invalid repeat workflow JSON size")
    def bad_value(_):
        raise ValueError("nonfinite repeat input")
    return json.loads(b,object_pairs_hook=unique_fields,parse_constant=bad_value)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    for mode,fields in (("fit",("plan","training")),("predict",("model","query"))):
        sub=modes.add_parser(mode)
        for k in fields:
            sub.add_argument("--"+k,type=Path,required=True)
            sub.add_argument("--"+k+"-sha256",required=True)
        sub.add_argument("--out",type=Path,required=True)
    a=p.parse_args(argv)
    def read(k):
        return _decode(pinned(getattr(a,k),getattr(a,k+"_sha256")))
    try:
        if a.mode=="fit":
            d,t=read("plan"),read("training")
            shape(d,("edges","settings"))
            shape(t,("rows",))
            out=fit_repeat_onset_workflow(d["edges"],t["rows"],d["settings"])
        else:
            m,q=read("model"),read("query")
            shape(q,("feature","ordinal"))
            out=predict_repeat_onset_workflow(m,q["feature"],q["ordinal"])
        raw=(json.dumps(out,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
        if len(raw)>8_000_000:
            raise ValueError("repeat forecast output exceeds byte budget")
        write_new_output(a.out,raw)
        print(sha256(raw).hexdigest())
    except (ValueError,OSError,ArithmeticError,RecursionError) as err:
        p.exit(2,f"repeat workflow rejected: {err}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
