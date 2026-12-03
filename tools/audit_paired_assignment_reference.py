#!/usr/bin/env python3
"""Exact design replay: paired-wafer versus independently paired-chip flips.

Input cells are fixed pre-assignment synthetic signed null contrasts. A fair
wafer-pair flip multiplies every site in that pair by one common sign. In a
distinct hypothetical design, fair chip-pair flips act independently. Equal
sites per row make the fixed statistic the total contrast up to a scale.
Reference mismatch is a design diagnostic, not a test of observed outcomes.
"""
import argparse
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MAX_BYTES = 65536
MAX_CELLS = 128
MAX_ABSOLUTE_SUM = 10000


def distribution(weights):
    counts = Counter({0: 1})
    for w in weights:
        if not w:
            counts = Counter({x: c * 2 for x, c in counts.items()})
        else:
            next_counts = Counter()
            for x, n in counts.items():
                next_counts[x+w] += n
                next_counts[x-w] += n
            counts = next_counts
    return counts


def upper_tail(counts):
    scores = sorted(counts)
    cumulative = [0] * (len(scores)+1)
    for k in range(len(scores)-1, -1, -1):
        cumulative[k] = cumulative[k+1]+counts[scores[k]]

    def tail(t):
        return cumulative[bisect_left(scores, t)]

    return cumulative[0], tail


def audit(raw_bytes, expected_sha256):
    if type(raw_bytes) is not bytes or not 0 < len(raw_bytes) <= MAX_BYTES:
        raise ValueError("expected bounded design receipt bytes")
    pin = sha256(raw_bytes).hexdigest()
    if pin != expected_sha256:
        raise ValueError("design receipt SHA-256 mismatch")
    doc = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(doc, dict) or doc.keys() != {"paired_site_contrasts", "alpha"}:
        raise ValueError("expected paired_site_contrasts and alpha")
    alpha = doc["alpha"]
    if not isinstance(alpha, str) or len(alpha) > 32 or not re.fullmatch(r"[0-9]+/[1-9][0-9]*", alpha):
        raise ValueError("alpha must be an exact rational string")
    alpha = Fraction(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    rows = doc["paired_site_contrasts"]
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], list) or not rows[0]:
        raise ValueError("expected a nonempty rectangular matched-site roster")
    width = len(rows[0])
    if len(rows)*width > MAX_CELLS or any(not isinstance(r, list) or len(r) != width for r in rows):
        raise ValueError("expected equal site counts and a bounded matched-site roster")
    sites = [v for r in rows for v in r]
    if any(type(v) is not int for v in sites) or sum(map(abs, sites)) > MAX_ABSOLUTE_SUM:
        raise ValueError("site contrasts must be bounded integers")
    weights = {"wafer_pair": [sum(r) for r in rows], "chip_pair": sites}
    counts = {k: distribution(w) for k, w in weights.items()}
    references = {k: upper_tail(c) for k, c in counts.items()}
    result = {}
    for truth, truth_counts in counts.items():
        total = sum(truth_counts.values())
        result[truth] = {}
        for ref, (ref_total, tail) in references.items():
            rejected = sum(count for t, count in truth_counts.items()
                           if tail(t)*alpha.denominator <= alpha.numerator*ref_total)
            result[truth][ref] = {"reject_assignments": rejected, "total_assignments": total,
                                  "rate": str(Fraction(rejected, total))}
    return {
        "scope": "FIXED_SYNTHETIC_SHARP_NULL_TWO_DISTINCT_FAIR_ASSIGNMENT_DESIGNS",
        "sha256": pin, "alpha": str(alpha),
        "wafer_pairs": len(rows), "chip_pairs_per_wafer_pair": width,
        "all_positive_assignment_score_numerator": sum(sites),
        "all_positive_assignment": {
            ref: str(Fraction(tail(sum(sites)), total)) for ref, (total, tail) in references.items()},
        "null_rejection": result,
        "reference_support_size": {k: len(c) for k, c in counts.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as h:
            r = audit(h.read(MAX_BYTES+1), args.expected_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"paired design replay unavailable: {exc}\n")
    print(json.dumps(r, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
