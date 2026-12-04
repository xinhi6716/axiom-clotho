#!/usr/bin/env python3
"""Robust early-read forecast separation under one shared binary detector.

With latent early probability p and nondifferential sensitivity s/specificity
c, observed positive probability is s*p+(1-c)*(1-p). Both hypothetical model
predictions use the same s,c. Calibrated rectangle means only the externally
declared feasible set, not an empirical confidence region. No read disturb,
trial power, calibration fit, or evidence of actual detector validity.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields

MAX_BYTES=65536


def _p(x):
    q=number(x)
    if not 0<=q<=1:
        raise ValueError("probabilities must be within [0,1]")
    return q


def _box(xs):
    if not isinstance(xs,list) or len(xs)!=2:
        raise ValueError("expected an ordered probability interval")
    lo,hi=map(_p,xs)
    if lo>hi:
        raise ValueError("calibration interval reversed")
    return lo,hi


def audit(raw,expected_sha256):
    if type(raw) is not bytes or not 0<len(raw)<=MAX_BYTES:
        raise ValueError("expected a bounded probe design receipt")
    pin=sha256(raw).hexdigest()
    if pin!=expected_sha256:
        raise ValueError("probe design differs from external SHA-256")
    d=json.loads(raw.decode("utf-8"),object_pairs_hook=unique_fields)
    if type(d) is not dict or d.keys()!={"latent_early_probability_a","latent_early_probability_b",
                                       "shared_sensitivity","shared_specificity","minimum_tv"}:
        raise ValueError("invalid early detector design fields")
    a,b=(_p(d["latent_early_probability_"+arm]) for arm in "ab")
    t=_p(d["minimum_tv"])
    if t<=0:
        raise ValueError("minimum TV threshold must be positive")
    slo,shi=_box(d["shared_sensitivity"])
    clo,chi=_box(d["shared_specificity"])
    # The difference is affine on the box and reaches both ends at a
    # diagonal corner. The support is continuous; use a coherent witness
    # on s+c=1 if absolute distance is minimized at zero between corners.
    diagonal=[((b-a)*(s+c-1),s,c) for s,c in ((slo,clo),(shi,chi))]
    low,high=sorted(diagonal)
    endpoints=sorted(diagonal,key=lambda v:(abs(v[0]),v[1],v[2]))
    mn,mx=endpoints
    if low[0]<0<high[0]:
        s=max(slo,1-chi)
        mn=(0,s,1-s)

    def witness(rec):
        gap,s,c=rec
        pa=s*a+(1-c)*(1-a)
        pb=s*b+(1-c)*(1-b)
        return {"sensitivity":str(s),"specificity":str(c),"observed_positive_a":str(pa),
                "observed_positive_b":str(pb),"tv":str(abs(gap))}
    lower,upper=abs(mn[0]),abs(mx[0])
    status=("CERTIFIED_THRESHOLD" if lower>=t else "IMPOSSIBLE_THRESHOLD" if upper<t
            else "CALIBRATION_DEPENDENT")
    return {"scope":"SYNTHETIC_SHARED_NONDIFFERENTIAL_BINARY_CHANNEL_CONDITIONAL",
            "receipt_sha256":pin,"minimum_tv":str(t),"status":status,
            "observed_positive_b_minus_a":[str(low[0]),str(high[0])],
            "total_variation_bounds":[str(lower),str(upper)],
            "minimum_witness":witness(mn),"maximum_witness":witness(mx)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    p.add_argument("--expected-sha256",required=True)
    a=p.parse_args(argv)
    try:
        with a.receipt.open("rb") as h:
            out=audit(h.read(MAX_BYTES+1),a.expected_sha256)
    except (ValueError,OSError,RecursionError) as e:
        p.exit(2,f"switch detector separation unavailable: {e}\n")
    print(json.dumps(out,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
