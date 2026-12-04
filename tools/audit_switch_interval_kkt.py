#!/usr/bin/env python3
"""Exact candidate optimality certificate for finite interval likelihood.

For a frozen simplex candidate q and observed event probability P_i>0, the
concavity of log bounds any improvement by the largest vertex directional
derivative, max_j sum_i(w_i A_ij/P_i) - sum_i w_i. All reported bounds use
exact rational arithmetic in natural-log objective units; the likelihood
itself is not exponentiated. This describes only the supplied finite support,
weights, and interval reporting mechanism; it cannot certify train lineage.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields

MAX_BYTES=1_000_000
MAX_BINS=256
MAX_ROWS=4096


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded receipt bytes")
    d=sha256(raw).hexdigest()
    if d != expected_sha256:
        raise ValueError("receipt differs from external SHA-256")
    x=json.loads(raw.decode("utf-8"),object_pairs_hook=unique_fields)
    if type(x) is not dict or x.keys()!={"candidate_pmf","intervals","tolerance"}:
        raise ValueError("expected candidate_pmf, intervals, tolerance")
    p=x["candidate_pmf"]
    if not isinstance(p,list) or not 1 <= len(p) <= MAX_BINS:
        raise ValueError("candidate PMF must have 1..256 bins")
    q=list(map(number,p))
    if min(q)<0 or sum(q)!=1:
        raise ValueError("candidate PMF must be nonnegative with exact sum one")
    tol=number(x["tolerance"])
    if tol<0:
        raise ValueError("tolerance must be nonnegative")
    records=x["intervals"]
    if not isinstance(records,list) or not 1 <= len(records) <= MAX_ROWS:
        raise ValueError("expected 1..4096 weighted intervals")
    n=len(q)
    prefix=[Fraction()]
    for v in q:
        prefix.append(prefix[-1]+v)
        budget(prefix[-1])
    W=Fraction()
    changes=[Fraction() for _ in range(n+1)]
    masses=[]
    zero=[]
    for index,row in enumerate(records):
        if type(row) is not dict or row.keys()!={"earliest_index","latest_index","weight"}:
            raise ValueError("invalid weighted interval fields")
        a,b,w=row["earliest_index"],row["latest_index"],number(row["weight"])
        if type(a) is not int or type(b) is not int or not 0<=a<=b<n or w<=0:
            raise ValueError("invalid interval indices or nonpositive weight")
        P=prefix[b+1]-prefix[a]
        W+=w
        masses.append(str(P))
        if P==0:
            zero.append(index)
        else:
            g=w/P
            changes[a]+=g
            changes[b+1]-=g
        budget(W,P,changes[a],changes[b+1])
    result={"scope":"RATIONAL_FINITE_GRID_LOG_LIKELIHOOD_OBJECTIVE_CERTIFICATE",
            "receipt_sha256":d,"tolerance":str(tol),"total_weight":str(W),
            "observed_event_masses":masses,"zero_mass_interval_indices":zero,
            "direction_witness_bin":None,"gradient_max_excess":None}
    if zero:
        return {**result,"status":"HOLD_ZERO_OBSERVED_MASS"}
    g=Fraction()
    grads=[]
    for diff in changes[:-1]:
        g+=diff
        budget(g)
        grads.append(g)
    best=max(grads)
    gap=best-W
    budget(gap)
    # q-weighted gradient equals W under positive observed probabilities.
    if gap<0:
        raise RuntimeError("invalid internal gradient certificate")
    status=("EXACT_MAXIMUM" if gap==0 else "CERTIFIED_WITHIN_TOLERANCE" if gap<=tol
            else "GAP_ABOVE_TOLERANCE")
    return {**result,"status":status,"gradient_max_excess":str(gap),
            "direction_witness_bin":None if gap==0 else grads.index(best)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    a=p.parse_args(argv)
    try:
        with a.receipt.open("rb") as h:
            r=audit(h.read(MAX_BYTES+1),a.expected_sha256)
    except (ValueError,OSError,RecursionError) as exc:
        p.exit(2,f"switch interval KKT certificate unavailable: {exc}\n")
    print(json.dumps(r,sort_keys=True))
    return int(r["status"] not in {"EXACT_MAXIMUM","CERTIFIED_WITHIN_TOLERANCE"})


if __name__=="__main__":
    raise SystemExit(main())
