#!/usr/bin/env python3
"""Exact lower runs tail given the observed count under frozen Bernoulli risks.

Probabilities are ordered, fixed external inputs, not fitted by this tool.
Validity requires independent labels under the specified null model, including
the correctness of the supplied probabilities. SHA pins identify bytes, not
when or how the plan was chosen. This is not an assignment/randomization
test, and departures do not identify physical memory or causal dependence.
CLI: independently pinned JSON plan {probabilities} and receipt {labels}.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields

MAX_ROWS = 128
MAX_BYTES = 8192
MAX_DENOMINATOR_BITS = 6400
SHA = re.compile(r"[a-f0-9]{64}\Z")


def audit(payload):
    if type(payload) is not dict or payload.keys() != {"probabilities", "labels"}:
        raise ValueError("expected a frozen probability roster and binary labels")
    probs, labels = payload["probabilities"], payload["labels"]
    if type(labels) is not list or type(probs) is not list or not 1 <= len(labels) == len(probs) <= MAX_ROWS:
        raise ValueError("probabilities and labels require the same bounded ordered length")
    if any(type(y) is not int or y not in (0,1) for y in labels):
        raise ValueError("labels must be integer 0/1")
    probabilities = [number(p) for p in probs]
    if any(not 0 <= p <= 1 for p in probabilities):
        raise ValueError("probabilities outside [0,1]")
    total_ones = sum(labels)
    observed_runs = 1+sum(a != b for a,b in zip(labels, labels[1:]))
    # All assignment weights share the product denominator. Integer DP
    # avoids a rational gcd at every transition. Positive counts are
    # separately propagated without probability weights.
    denominator = 1
    for p in probabilities:
        denominator *= p.denominator
    if denominator.bit_length() > MAX_DENOMINATOR_BITS:
        raise ValueError("probability denominator exceeds exact arithmetic budget")
    states = {(0,-1,0):(1,1)}
    observed_supported = True
    for index,(p,y) in enumerate(zip(probabilities,labels)):
        weights = p.denominator-p.numerator,p.numerator
        observed_supported &= bool(weights[y])
        remaining = len(labels)-index-1
        nxt = defaultdict(lambda:(0,0))
        for (ones,last,runs),(weight,count) in states.items():
            for b,w in enumerate(weights):
                if not w or not ones+b <= total_ones <= ones+b+remaining:
                    continue
                key = (ones+b,b,runs+(last != b))
                old_w, old_n = nxt[key]
                nxt[key] = (old_w+weight*w,old_n+count)
        states = nxt
    grouped = defaultdict(int)
    assignments = 0
    for (_,_,runs),(weight,count) in states.items():
        grouped[runs] += weight
        assignments += count
    mass = sum(grouped.values())
    exact = mass > 0 and observed_supported and len(grouped) > 1
    return {"scope":"FIXED_COUNT_FROZEN_INDEPENDENT_BERNOULLI_MODEL_ONLY",
            "status":"EXACT" if exact else "NO_POWER" if mass and observed_supported else "HOLD",
            "reason":None if exact else "OBSERVED_PATH_OUTSIDE_NULL_SUPPORT" if mass and not observed_supported
                     else "CONDITIONAL_COUNT_OUTSIDE_NULL_SUPPORT" if not mass
                     else "CONDITIONAL_RUN_STATISTIC_CONSTANT",
            "observed_runs":observed_runs,"conditioned_ones":total_ones,
            "conditioning_probability":str(Fraction(mass,denominator)),
            "positive_assignment_count":str(assignments),
            "p_lower":str(Fraction(sum(w for r,w in grouped.items() if r<=observed_runs),mass)) if exact else None,
            "conditional_run_distribution":{
                str(r):str(Fraction(grouped[r],mass)) for r in sorted(grouped)}}


def _open(path, expected, key):
    with path.open("rb") as f:
        raw=f.read(MAX_BYTES+1)
    if not 0 < len(raw) <= MAX_BYTES or not SHA.fullmatch(expected) or sha256(raw).hexdigest()!=expected:
        raise ValueError(f"{key} receipt too large or SHA-256 mismatch")
    data=json.loads(raw,object_pairs_hook=unique_fields)
    if type(data) is not dict or data.keys()!={key}:
        raise ValueError(f"unexpected {key} receipt fields")
    return data


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-plan-sha256",required=True)
    p.add_argument("--expected-receipt-sha256",required=True)
    a=p.parse_args(argv)
    try:
        result=audit(_open(a.plan,a.expected_plan_sha256,"probabilities") |
                     _open(a.receipt,a.expected_receipt_sha256,"labels"))
        result.update(plan_sha256=a.expected_plan_sha256,receipt_sha256=a.expected_receipt_sha256)
    except (OSError,ValueError,RecursionError) as e:
        result={"status":"HOLD","p_lower":None,"reason":str(e)}
    print(json.dumps(result,sort_keys=True))
    return 2 if result["status"]=="HOLD" else 0


if __name__=="__main__":
    raise SystemExit(main())
