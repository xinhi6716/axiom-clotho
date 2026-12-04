#!/usr/bin/env python3
"""Synthetic one-horizon replay of train-vs-held stratum reversal.

Compare fixed training frequencies shrunk to the pooled frequency at every
predeclared weight. Each wafer/recipe contains an early count and total. The
means weight chips equally; each wafer output can expose a sign reversal.
This is a deterministic stress test of transfer, not data-ingestion, model
selection, physical effect estimation, or permission to pool real holdouts.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields

MAX_BYTES=100000
MAX_CHIPS=256
MAX_SHRINK=24
LABEL=re.compile(r"[A-Za-z0-9_.:-]{1,48}\Z")


def _design(rows):
    if not isinstance(rows,dict) or not 1<=len(rows)<=32:
        raise ValueError("expected bounded wafer map")
    result={}
    total=0
    for wafer,group in sorted(rows.items()):
        if not LABEL.fullmatch(wafer) or not isinstance(group,dict) or not 1<=len(group)<=16:
            raise ValueError("invalid wafer or recipe roster")
        result[wafer]={}
        for recipe,data in sorted(group.items()):
            if not LABEL.fullmatch(recipe) or not isinstance(data,list) or len(data)!=2:
                raise ValueError("expected a recipe and [early,total]")
            e,n=data
            if type(e) is not int or type(n) is not int or not 0<=e<=n<=MAX_CHIPS or n==0:
                raise ValueError("invalid early/total counts")
            total+=n
            if total>MAX_CHIPS:
                raise ValueError("synthetic chip count exceeds bound")
            result[wafer][recipe]=(e,n)
    return result


def audit(raw_bytes,expected_sha256):
    if type(raw_bytes) is not bytes or not 0<len(raw_bytes)<=MAX_BYTES:
        raise ValueError("expected bounded synthetic receipt")
    pin=sha256(raw_bytes).hexdigest()
    if pin!=expected_sha256:
        raise ValueError("receipt differs from external SHA-256")
    data=json.loads(raw_bytes.decode('utf-8'),object_pairs_hook=unique_fields)
    if not isinstance(data,dict) or data.keys()!={"train","held","shrinkage_to_pool"}:
        raise ValueError("expected train, held and shrinkage_to_pool")
    train,held=(_design(data[k]) for k in ("train","held"))
    if train.keys()&held.keys():
        raise ValueError("use disjoint synthetic wafer rosters")
    weights=data["shrinkage_to_pool"]
    if not isinstance(weights,list) or not 1<=len(weights)<=MAX_SHRINK:
        raise ValueError("expected a bounded predeclared shrinkage grid")
    weights=list(map(number,weights))
    if weights[0]<0 or weights[-1]>1 or any(a>=b for a,b in zip(weights,weights[1:])):
        raise ValueError("shrinkage grid must be strictly increasing on [0,1]")
    counts=defaultdict(lambda:[0,0])
    for group in train.values():
        for recipe,(e,n) in group.items():
            counts[recipe][0]+=e
            counts[recipe][1]+=n
    pool=Fraction(sum(e for e,n in counts.values()),sum(n for e,n in counts.values()))
    if not 0<pool<1:
        raise ValueError("synthetic pooled reference must have both outcomes")
    base={k:Fraction(e,n) for k,(e,n) in sorted(counts.items())}

    def scope(roster, probs):
        total=Fraction(1)
        wafers={}
        fallback=0
        for wafer,group in roster.items():
            ratio=Fraction(1)
            size=0
            for recipe,(early,n) in group.items():
                fallback+=n if recipe not in probs else 0
                q=probs.get(recipe,pool)
                ratio*=(q/pool)**early*((1-q)/(1-pool))**(n-early)
                budget(ratio)
                size+=n
            total*=ratio
            budget(total)
            wafers[wafer]={"chips":size,"likelihood_ratio_stratified_over_pooled":str(ratio)}
        label="STRATIFIED" if total>1 else "POOLED" if total<1 else "TIE"
        return {"wafers":wafers,"pooled_fallback_chips":fallback,"winner":label,
                "likelihood_ratio_stratified_over_pooled":str(total)}

    cases=[]
    for w in weights:
        p={k:(1-w)*v+w*pool for k,v in base.items()}
        a,b=scope(train,p),scope(held,p)
        cases.append({"shrinkage_to_pool":str(w),"stratum_probability":{k:str(v) for k,v in p.items()},
                      "train":a,"held":b,
                      "strict_train_to_held_reversal":({a["winner"],b["winner"]}=={"STRATIFIED","POOLED"})})
    return {"scope":"SYNTHETIC_TRAIN_TO_HELD_ONE_HORIZON_NO_WEIGHT_SELECTION",
            "receipt_sha256":pin,"train_pooled_probability":str(pool),"cases":cases}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    a=p.parse_args(argv)
    try:
        with a.receipt.open("rb") as h:
            r=audit(h.read(MAX_BYTES+1),a.expected_sha256)
    except (ValueError,OSError,RecursionError) as e:
        p.exit(2,f"synthetic recipe shift replay unavailable: {e}\n")
    print(json.dumps(r,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
