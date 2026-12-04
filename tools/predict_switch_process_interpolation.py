#!/usr/bin/env python3
"""Predict first-switch PMFs from frozen, ordered numeric process anchors.

The policy and covariate-only roster are sealed separately. Between adjacent
anchors, interpolate the entire PMF with one common convex weight, unless
their spacing exceeds the allowed maximum. Exact anchors stay available
independently of this gap rule. Unavailable anchors prevent bridging.
Outside support or with missing covariates,
use the frozen pooled PMF or abstain. No observations, fitting, projection
onto a monotone process effect, or claim of physical transfer.
"""
import argparse
from bisect import bisect_left
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from . import audit_paired_current_dwell as exact
else:
    import audit_paired_current_dwell as exact

MAX_HORIZONS = 128
MAX_ANCHORS = 128
MAX_CHIPS = 1024
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
UNIT = re.compile(r"[A-Za-z0-9_./:-]{1,32}\Z")
IDENTIFIER = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _receipt(raw, expected, fields, label):
    if type(raw) is not bytes or not 0 < len(raw) <= exact.MAX_BYTES:
        raise ValueError(f"expected bounded {label} bytes")
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{label} SHA-256 mismatch")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=exact.unique_fields)
    if type(data) is not dict or data.keys() != fields:
        raise ValueError(f"unexpected {label} fields")
    return data


def _pmf(values, bins):
    if type(values) is not list or len(values) != bins:
        raise ValueError("one probability per horizon and the beyond-horizon bin is required")
    def portable_number(x):
        if isinstance(x,str) and len(x) <= 64 and exact.EXACT.fullmatch(x):
            return Fraction(x)
        return exact.number(x)
    p = tuple(map(portable_number, values))
    if min(p) < 0 or sum(p) != 1:
        raise ValueError("PMF must be nonnegative with an exact sum of 1")
    return p


def audit(artifact_raw, covariates_raw, *, expected_artifact_sha256, expected_covariates_sha256):
    policy = _receipt(artifact_raw, expected_artifact_sha256,
                      {"horizons", "anchors", "max_anchor_gap", "fallback", "pooled_pmf",
                       "process_unit", "training_roster_canonical_sha256"},
                      "interpolation artifact")
    data = _receipt(covariates_raw, expected_covariates_sha256, {"chips", "process_unit"}, "covariate roster")
    unit = policy["process_unit"]
    if type(unit) is not str or UNIT.fullmatch(unit) is None or data["process_unit"] != unit:
        raise ValueError("artifact and covariates must share a declared process unit")
    training_seal = policy["training_roster_canonical_sha256"]
    if type(training_seal) is not str or DIGEST.fullmatch(training_seal) is None:
        raise ValueError("expected a canonical training-roster SHA-256")
    h = policy["horizons"]
    if type(h) is not list or not 1 <= len(h) <= MAX_HORIZONS:
        raise ValueError("expected a bounded nonempty horizon grid")
    h = tuple(map(exact.number, h))
    if h[0] < 0 or any(b <= a for a, b in zip(h,h[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    anchors = policy["anchors"]
    if type(anchors) is not list or not 1 <= len(anchors) <= MAX_ANCHORS:
        raise ValueError("expected a bounded nonempty ordered anchor list")
    xs, ps = [], []
    for a in anchors:
        if type(a) is not dict or a.keys() != {"process_value", "pmf"}:
            raise ValueError("expected process_value and pmf for each anchor")
        x = exact.number(a["process_value"])
        if xs and x <= xs[-1]:
            raise ValueError("process anchors must be strictly increasing")
        xs.append(x)
        ps.append(None if a["pmf"] is None else _pmf(a["pmf"],len(h)+1))
    gap = policy["max_anchor_gap"]
    if gap is not None:
        gap = exact.number(gap)
        if gap <= 0:
            raise ValueError("maximum anchor gap must be positive")
    fallback = policy["fallback"]
    if fallback not in ("POOL","ABSTAIN"):
        raise ValueError("fallback must be POOL or ABSTAIN")
    pool = _pmf(policy["pooled_pmf"],len(h)+1)
    values = data["chips"]
    if type(values) is not dict or not 1 <= len(values) <= MAX_CHIPS:
        raise ValueError("expected a bounded nonempty chip covariate roster")
    recipes = {}
    counts = dict.fromkeys(("exact_anchor", "interpolated", "pooled_fallback", "abstained"),0)
    for chip, raw in sorted(values.items()):
        if IDENTIFIER.fullmatch(chip) is None:
            raise ValueError("invalid chip ID")
        x = None if raw is None else exact.number(raw)
        k = bisect_left(xs,x) if x is not None else -1
        lo = hi = fraction = reason = None
        anchor_hit = x is not None and k < len(xs) and x == xs[k]
        if anchor_hit and ps[k] is not None:
            lo = hi = x
            fraction = Fraction()
            route, pmf = "exact_anchor", ps[k]
        elif (not anchor_hit and x is not None and 0 < k < len(xs)
              and ps[k-1] is not None and ps[k] is not None
              and (gap is None or xs[k]-xs[k-1] <= gap)):
            lo,hi = xs[k-1],xs[k]
            fraction = (x-lo)/(hi-lo)
            route = "interpolated"
            pmf = tuple((1-fraction)*p+fraction*q for p,q in zip(ps[k-1],ps[k]))
        else:
            if x is None:
                reason = "MISSING_PROCESS_VALUE"
            elif anchor_hit:
                reason = "UNSUPPORTED_EXACT_ANCHOR"
            elif k in (0,len(xs)):
                reason = "OUTSIDE_ANCHOR_RANGE"
            elif ps[k-1] is None or ps[k] is None:
                reason = "UNSUPPORTED_ADJACENT_ANCHOR"
            else:
                reason = "ANCHOR_GAP_TOO_WIDE"
            route, pmf = ("pooled_fallback",pool) if fallback == "POOL" else ("abstained",None)
        counts[route] += 1
        if pmf is not None:
            exact.budget(*pmf)
        recipes[chip] = {"route":route, "reason":reason, "process_value":None if x is None else str(x),
                         "anchor_pair":None if lo is None else [str(lo),str(hi)],
                         "upper_weight":None if fraction is None else str(fraction),
                         "pmf":None if pmf is None else list(map(str,pmf))}
    return {"scope":"FROZEN_PROCESS_COVARIATE_CONVEX_INTERPOLATION_NO_EXTRAPOLATION",
            "artifact_sha256":expected_artifact_sha256, "covariates_sha256":expected_covariates_sha256,
            "training_roster_canonical_sha256":training_seal, "process_unit":unit,
            "pooled_pmf":list(map(str,pool)),
            "horizons":list(map(str,h)), "fits_performed":0, "coverage":counts, "chips":recipes}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("artifact","covariates"):
        p.add_argument(k,type=Path)
        p.add_argument(f"--expected-{k}-sha256",required=True)
    args = p.parse_args(argv)
    try:
        with args.artifact.open("rb") as a, args.covariates.open("rb") as d:
            r = audit(a.read(exact.MAX_BYTES+1),d.read(exact.MAX_BYTES+1),
                      expected_artifact_sha256=args.expected_artifact_sha256,
                      expected_covariates_sha256=args.expected_covariates_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        p.exit(2,f"process interpolation unavailable: {exc}\n")
    print(json.dumps(r,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
