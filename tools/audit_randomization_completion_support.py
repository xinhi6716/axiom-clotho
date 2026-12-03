#!/usr/bin/env python3
"""Exact planning granularity for an independently fair paired-swap design.

Given only frozen nonnegative integer block magnitudes, compute the support
of the signed aggregate and inclusive one-sided upper-tail p-values. This
does not accept observed signs, verify the randomization ledger, or estimate
power under an alternative. Zero-magnitude pairs contribute assignments but
do not increase the attainable significance resolution.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

MAX_BYTES = 16_384
MAX_BLOCKS = 64
MAX_TOTAL_MAGNITUDE = 20_000
ASSIGNMENT_UNITS = {"MATCHED_WAFER_PAIR", "MATCHED_CHIP_PAIR"}
ASSIGNMENT = "INDEPENDENT_FAIR_SWAPS_DECLARED"
ALPHA = re.compile(r"(?:[01](?:\.[0-9]{1,12})?|[0-9]{1,12}/[1-9][0-9]{0,11})\Z")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate receipt key")
        result[key] = value
    return result


def audit(raw, *, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded nonempty receipt bytes")
    pin = sha256(raw).hexdigest()
    if pin != expected_sha256:
        raise ValueError("receipt differs from external SHA-256")
    receipt = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if type(receipt) is not dict or receipt.keys() != {
            "assignment_unit", "assignment", "magnitudes", "alpha"}:
        raise ValueError("unexpected receipt fields")
    unit = receipt["assignment_unit"]
    if type(unit) is not str or unit not in ASSIGNMENT_UNITS:
        raise ValueError("unknown paired assignment unit")
    if receipt["assignment"] != ASSIGNMENT:
        raise ValueError("independent fair paired swaps must be declared externally")
    alpha = receipt["alpha"]
    if type(alpha) is not str or not ALPHA.fullmatch(alpha):
        raise ValueError("alpha must be an exact string")
    alpha = Fraction(alpha)
    if not 0 < alpha < 1:
        raise ValueError("require 0 < alpha < 1")
    mags = receipt["magnitudes"]
    if (type(mags) is not list or not 1 <= len(mags) <= MAX_BLOCKS
            or any(type(m) is not int or not 0 <= m <= MAX_TOTAL_MAGNITUDE for m in mags)
            or sum(mags) > MAX_TOTAL_MAGNITUDE):
        raise ValueError("require 1 to 64 nonnegative integer magnitudes with sum <= 20000")

    zero = mags.count(0)
    # Counts by subset sum: if chosen positive weights sum to s then T=2s-total.
    # Each block contributes two equally weighted assignments, including ties.
    counts = [1 << zero]
    for m in sorted(m for m in mags if m):
        updated = counts + [0] * m
        for s, frequency in enumerate(counts):
            updated[s+m] += frequency
        counts = updated
    total, assignments = len(counts)-1, 1 << len(mags)
    tail = reject = 0
    support = []
    for s in range(total, -1, -1):
        count = counts[s]
        if count == 0:
            continue
        tail += count
        p = Fraction(tail, assignments)
        allowable = p <= alpha
        reject += count if allowable else 0
        support.append({"signed_aggregate": 2*s-total, "assignments": count,
                        "assignments_at_or_above": tail, "inclusive_p": str(p),
                        "reject_at_alpha": allowable})
    return {
        "scope": "FIXED_MAGNITUDE_PAIRED_SWAP_REFERENCE_NOT_POWER_OR_ASSIGNMENT_VERIFICATION",
        "receipt_sha256": pin, "assignment_unit": unit, "alpha": str(alpha),
        "pair_count": len(mags), "nonzero_pair_count": len(mags)-zero,
        "zero_pair_count": zero, "reference_assignments": assignments,
        "minimum_attainable_p": support[0]["inclusive_p"],
        "rejection_attainable": reject > 0, "reference_rejection_count": reject,
        "reference_rejection_fraction": str(Fraction(reject, assignments)),
        "support_descending": support,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as file:
            result = audit(file.read(MAX_BYTES+1), expected_sha256=args.expected_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        print(f"randomization completion support unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
