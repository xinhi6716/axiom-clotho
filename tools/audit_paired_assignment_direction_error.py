#!/usr/bin/env python3
"""Replay direction errors under a fixed synthetic paired additive effect.

The baseline gap in each pair is its untreated left-minus-right endpoint.
Exactly one unit per pair is assigned treatment, independently and fairly.
Each assignment produces treated-minus-control contrasts shift ± baseline gap.
The reference for that assignment flips its own observed contrasts under
the sharp zero-effect null. Separate inclusive tail tests each use the
declared alpha; this is not a joint level-alpha two-sided test or measured
power. Assumes no interference and a constant hypothetical additive shift.
"""
import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MAX_BYTES = 16384
MAX_PAIRS = 12
MAX_MAGNITUDE = 1000000


def signed_sums(values):
    scores = [0]
    for v in values:
        scores = [u+x for u in scores for x in (-v,v)]
    return scores


def both_tail_counts(observed):
    half = len(observed)//2
    left = signed_sums(observed[:half])
    right = sorted(signed_sums(observed[half:]))
    stat = sum(observed)
    upper = sum(len(right)-bisect_left(right,stat-u) for u in left)
    lower = sum(bisect_right(right,stat-u) for u in left)
    return upper, lower


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("expected bounded design receipt bytes")
    pin = sha256(raw_bytes).hexdigest()
    if pin != expected_sha256:
        raise ValueError("design receipt SHA-256 mismatch")
    data = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(data, dict) or data.keys() != {"untreated_pair_gaps", "hypothetical_shift", "alpha_per_tail"}:
        raise ValueError("expected untreated_pair_gaps, hypothetical_shift, alpha_per_tail")
    gaps, shift = data["untreated_pair_gaps"], data["hypothetical_shift"]
    if (not isinstance(gaps, list) or not 1 <= len(gaps) <= MAX_PAIRS
            or any(type(x) is not int or abs(x)>MAX_MAGNITUDE for x in gaps)):
        raise ValueError("expected 1 to 12 bounded integer pair gaps")
    if type(shift) is not int or not 0 < abs(shift) <= MAX_MAGNITUDE:
        raise ValueError("expected a bounded nonzero integer shift")
    source = data["alpha_per_tail"]
    if not isinstance(source, str) or len(source)>32 or not re.fullmatch(r"[0-9]+/[1-9][0-9]*",source):
        raise ValueError("alpha per tail must be an exact rational string")
    alpha = Fraction(source)
    if not 0 < alpha < Fraction(1,2):
        raise ValueError("alpha per tail must be strictly between zero and one-half")
    total = 1 << len(gaps)
    labels = ("positive_tail", "negative_tail", "both_tails", "neither_tail",
              "correct_direction_only", "wrong_direction_only")
    counts = dict.fromkeys(labels,0)
    for signs in product((-1,1),repeat=len(gaps)):
        obs = [shift+s*g for s,g in zip(signs,gaps)]
        up, down = both_tail_counts(obs)
        pos, neg = (Fraction(x,total)<=alpha for x in (up,down))
        counts["positive_tail"] += pos
        counts["negative_tail"] += neg
        counts["both_tails"] += pos and neg
        counts["neither_tail"] += not (pos or neg)
        if pos != neg:
            counts["correct_direction_only" if pos == (shift>0) else "wrong_direction_only"] += 1
    return {"scope": "FIXED_SYNTHETIC_PAIRED_ADDITIVE_SHIFT_NOT_MEASURED_POWER",
            "design_sha256": pin, "hypothetical_shift": shift,
            "alpha_per_tail": str(alpha), "paired_assignments": total,
            "rejection": {label: {"assignments": count, "rate": str(Fraction(count,total))}
                          for label,count in counts.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as handle:
            result = audit(handle.read(MAX_BYTES+1), args.expected_sha256)
    except (ValueError,OSError,RecursionError) as exc:
        parser.exit(2,f"paired assignment direction audit unavailable: {exc}\n")
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
