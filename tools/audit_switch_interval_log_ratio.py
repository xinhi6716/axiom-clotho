#!/usr/bin/env python3
"""Compare frozen switch-time CDFs by the reported interval event likelihood.

Bins 0..n are first switch by each successive horizon and not by horizon n-1.
One shared, externally justified reporting protocol must make the likelihood
of the observed bracket proportional to its event probability. Informative
censoring, clock loss and model-specific reporting are not justified by
this tool. No mass clipping, fitting, evaluation selection or readiness claim.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

if __package__:
    from . import audit_paired_current_dwell as exact
else:
    import audit_paired_current_dwell as exact

MAX_HORIZONS = 128
MAX_CHIPS = 128
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _mass(values, lo, hi, n):
    if not isinstance(values, list) or len(values) != n:
        raise ValueError("CDF must match the complete frozen horizon grid")
    cdf = [Fraction(), *map(exact.number, values), Fraction(1)]
    if any(a>b for a,b in zip(cdf, cdf[1:])):
        raise ValueError("CDF must be nondecreasing in [0,1]")
    return cdf[hi+1] - cdf[lo]


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= exact.MAX_BYTES:
        raise ValueError("expected bounded receipt bytes")
    pin=sha256(raw).hexdigest()
    if pin != expected_sha256:
        raise ValueError("receipt differs from external SHA-256")
    doc=json.loads(raw.decode("utf-8"),object_pairs_hook=exact.unique_fields)
    if not isinstance(doc,dict) or doc.keys() != {"horizons","chips"}:
        raise ValueError("expected exactly horizons and chips")
    hs=doc["horizons"]
    if not isinstance(hs,list) or not 1 <= len(hs) <= MAX_HORIZONS:
        raise ValueError("expected 1..128 frozen horizons")
    h=list(map(exact.number,hs))
    if h[0]<0 or any(a>=b for a,b in zip(h,h[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    chips=doc["chips"]
    if not isinstance(chips,dict) or not 1 <= len(chips) <= MAX_CHIPS:
        raise ValueError("expected 1..128 frozen chips; no omission allowed")
    rows=[]
    ratio=Fraction(1)
    count_a=count_b=count_both=0
    n=len(h)
    for k,row in sorted(chips.items()):
        if not ID.fullmatch(k) or not isinstance(row,dict) or row.keys() != {
            "cdf_a","cdf_b","earliest_index","latest_index"}:
            raise ValueError("invalid chip ID or row fields")
        lo,hi=row["earliest_index"],row["latest_index"]
        if type(lo) is not int or type(hi) is not int or not 0<=lo<=hi<=n:
            raise ValueError("invalid bracket; the final bin is beyond the last horizon")
        ma,mb=(_mass(row["cdf_"+a],lo,hi,n) for a in ("a","b"))
        if ma and mb:
            r=ma/mb
            ratio *= r
            exact.budget(ratio)
            score=str(r)
        elif ma:
            score="+INF"
            count_b+=1
        elif mb:
            score="0"
            count_a+=1
        else:
            score="UNDEFINED"
            count_both+=1
        rows.append({"chip_id":k,"probability_a":str(ma),"probability_b":str(mb),
                     "earliest_index":lo,"latest_index":hi,"a_over_b":score})
    reason=None
    if count_both:
        symbol,reason="UNDEFINED","HOLD_BOTH_ZERO_INTERVAL_PROBABILITY"
    elif count_a and count_b:
        symbol,reason="UNDEFINED","HOLD_OPPOSITE_INFINITIES"
    elif count_a:
        symbol="0"
    elif count_b:
        symbol="+INF"
    else:
        symbol=str(ratio)
    winner=(None if reason else "A" if count_b or ratio>1 and not count_a else
            "B" if count_a or ratio<1 else "TIE")
    return {"scope":"FROZEN_INTERVAL_EVENT_LOG_LIKELIHOOD_CONDITIONAL_ON_COMMON_COARSENING",
            "receipt_sha256":pin,"status":reason or "COMPARABLE",
            "whole_roster_chip_count":len(rows),"winner":winner,
            "mean_b_minus_a_log_loss":{"log_argument_product_a_over_b":symbol,
                                      "divide_log_by":len(rows)},
            "chips":rows}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    argv=p.parse_args(argv)
    try:
        with argv.receipt.open("rb") as h:
            result=audit(h.read(exact.MAX_BYTES+1),argv.expected_sha256)
    except (ValueError,OSError,RecursionError) as error:
        p.exit(2,f"switch interval log ratio unavailable: {error}\n")
    print(json.dumps(result,sort_keys=True))
    return int(result["status"]!="COMPARABLE")


if __name__=="__main__":
    raise SystemExit(main())
