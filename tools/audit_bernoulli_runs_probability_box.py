#!/usr/bin/env python3
"""Sensitivity of an exact conditional runs null to bounded slot risks.

The model is independent Bernoulli trials at fixed, externally specified p_i.
The supplied product box comprises independent choices of the *parameters*,
not a confidence region generated here, and not dependence between trials.
The unnormalized lower tail and the mass of the conditioning event are
multi-affine in p. Where the conditioning mass is strictly positive at
all corners, the conditional p at any point is a convex combination of
corner ratios weighted by the corner conditioning masses and interpolation
weights; hence both exact extrema are attained at corners. We do not drop
an impossible or indeterminate corner to release a purported bound. A
finite bound pertains only to the declared probability box; it cannot
validate the nuisance model or establish a physical memory mechanism.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
    from . import audit_frozen_bernoulli_binary_runs as frozen
else:
    from audit_paired_current_dwell import number, unique_fields
    import audit_frozen_bernoulli_binary_runs as frozen

MAX_BYTES=90_000
MAX_SLOTS=24
MAX_UNCERTAIN=6
DIGEST=re.compile(r"[a-f0-9]{64}\Z")


def _doc(raw, sha):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded nonempty receipt")
    if type(sha) is not str or not DIGEST.fullmatch(sha) or sha256(raw).hexdigest()!=sha:
        raise ValueError("external receipt digest mismatch")
    return json.loads(raw.decode(),object_pairs_hook=unique_fields)


def audit(raw_plan, plan_sha, raw_labels, labels_sha):
    plan,events=_doc(raw_plan,plan_sha),_doc(raw_labels,labels_sha)
    if type(plan) is not dict or plan.keys()!={"alpha","probability_intervals"}:
        raise ValueError("expected alpha and probability_intervals")
    if type(events) is not dict or events.keys()!={"labels"}:
        raise ValueError("expected frozen ordered label receipt")
    boxes,labels=plan["probability_intervals"],events["labels"]
    if (type(boxes) is not list or type(labels) is not list or
            not 2<=len(boxes)==len(labels)<=MAX_SLOTS or
            any(type(y) is not int or y not in (0,1) for y in labels)):
        raise ValueError("invalid aligned probability and binary label rosters")
    alpha=number(plan["alpha"])
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly within (0,1)")
    endpoints=[]
    for row in boxes:
        if type(row) is not list or len(row)!=2:
            raise ValueError("each probability interval is [low,high]")
        a,b=map(number,row)
        if not 0<=a<=b<=1:
            raise ValueError("reversed or nonprobability bounds")
        vals=tuple(map(str,(a,) if a==b else (a,b)))
        if any(len(x)>48 for x in vals):
            raise ValueError("canonical corner encoding exceeds portable limit")
        endpoints.append(vals)
    width=sum(len(x)==2 for x in endpoints)
    if width>MAX_UNCERTAIN:
        raise ValueError("too many uncertain slots for an exact enumerated box")
    values=[]
    for vertex in product(*endpoints):
        res=frozen.audit({"probabilities":list(vertex),"labels":labels})
        if res["status"]!="EXACT":
            return {"status":"HOLD","reason":"INDETERMINATE_BOX_CORNER",
                    "corner":list(vertex),"corner_status":res["status"],
                    "corner_reference":res}
        values.append((Fraction(res["p_lower"]),vertex,Fraction(res["conditioning_probability"])))
    low,high=min(values),max(values)
    min_mass=min(v[2] for v in values)
    if min_mass<=0:
        raise ValueError("conditioning event must have positive mass throughout the box")
    verdict=("REJECT_ALL_DECLARED_NULLS" if high[0]<=alpha else
             "REJECT_NONE_AT_DECLARED_ALPHA" if low[0]>alpha else
             "SENSITIVE_TO_DECLARED_PROBABILITIES")
    return {"status":"BOUNDED",
            "scope":"FROZEN_INDEPENDENT_BERNOULLI_PARAMETER_BOX_LOWER_RUNS_ONLY",
            "plan_sha256":plan_sha,"labels_sha256":labels_sha,"vertex_count":len(values),
            "alpha":str(alpha),"p_lower_range":[str(low[0]),str(high[0])],
            "extremal_corners":[list(low[1]),list(high[1])],
            "min_conditioning_probability":str(min_mass),"decision":verdict}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("labels",type=Path)
    p.add_argument("--expected-plan-sha256",required=True)
    p.add_argument("--expected-labels-sha256",required=True)
    a=p.parse_args(argv)
    try:
        with a.plan.open("rb") as plan,a.labels.open("rb") as labels:
            out=audit(plan.read(MAX_BYTES+1),a.expected_plan_sha256,
                      labels.read(MAX_BYTES+1),a.expected_labels_sha256)
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError,RecursionError) as exc:
        out={"status":"HOLD","reason":str(exc)}
    print(json.dumps(out,sort_keys=True))
    return 0 if out["status"]=="BOUNDED" else 2


if __name__=="__main__":
    raise SystemExit(main())
