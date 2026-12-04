#!/usr/bin/env python3
"""Exact CDF ambiguity from interval-incidence-equivalent switch bins.

This holds fixed the mass of each group of bins indistinguishable by all
declared interval events. Other equal-likelihood distributions can exist
outside this fiber. This is not a fit, causal inference, a recovery of hidden
switch times, or a claim that the declared observation process is ignorable.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields

MAX_BINS = 256
MAX_INTERVALS = 1024
MAX_BYTES = 256_000


def audit(raw, expected_sha256):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded receipt bytes")
    pin = sha256(raw).hexdigest()
    if pin != expected_sha256:
        raise ValueError("receipt SHA-256 mismatch")
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(obj, dict) or obj.keys() != {"observed_intervals", "reference_pmf"}:
        raise ValueError("expected observed_intervals and reference_pmf")
    ref = obj["reference_pmf"]
    if not isinstance(ref, list) or not 1 <= len(ref) <= MAX_BINS:
        raise ValueError("expected 1..256 ordered switch bins")
    mass = list(map(number, ref))
    total = sum(mass)
    budget(total)
    if min(mass) < 0 or total != 1:
        raise ValueError("reference PMF must be nonnegative and sum to one exactly")
    intervals = obj["observed_intervals"]
    if not isinstance(intervals, list) or not 1 <= len(intervals) <= MAX_INTERVALS:
        raise ValueError("expected 1..1024 interval events")
    checked = []
    for pair in intervals:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(v) is not int for v in pair)
                or not 0 <= pair[0] <= pair[1] < len(mass)):
            raise ValueError("invalid inclusive interval on the switch grid")
        checked.append(tuple(pair))
    if len(set(checked)) != len(checked):
        raise ValueError("duplicate interval event in the observation design")
    # The complete original interval-list order identifies incidences.
    groups, cells = {}, []
    for bin_index in range(len(mass)):
        sig = tuple(j for j, (l, r) in enumerate(checked) if l <= bin_index <= r)
        if sig not in groups:
            groups[sig] = (len(groups), [])
        k, indices = groups[sig]
        indices.append(bin_index)
        if cells and cells[-1]["group"] == k:
            cells[-1]["last_bin"] = bin_index
        else:
            cells.append({"first_bin": bin_index, "last_bin": bin_index, "group": k})
    upper = [Fraction()] * len(mass)
    lower = upper.copy()
    grouped_output = []
    for sig, (k, ids) in groups.items():
        z = sum(mass[j] for j in ids)
        budget(z)
        upper[ids[0]] = lower[ids[-1]] = z
        grouped_output.append({
            "group": k, "bins": ids, "observed_interval_indices": list(sig),
            "mass": str(z), "has_positive_mass_ambiguity": z > 0 and len(ids) > 1,
        })
    cdf_l, cdf_u = list(accumulate(lower)), list(accumulate(upper))
    observed = [sum(mass[l:r+1]) for l, r in checked]
    budget(*cdf_l, *cdf_u, *observed)
    return {
        "scope": "EXACT_CDF_ENVELOPE_WITHIN_FIXED_INCIDENCE_EQUIVALENCE_GROUP_MASSES",
        "receipt_sha256": pin,
        "contiguous_incidence_cells": cells,
        "groups": grouped_output,
        "reference_interval_masses": list(map(str, observed)),
        "nonunique_within_declared_fiber": lower != upper,
        "cdf_lower": list(map(str, cdf_l)), "cdf_upper": list(map(str, cdf_u)),
        "simultaneously_attaining_pmf_lower": list(map(str, lower)),
        "simultaneously_attaining_pmf_upper": list(map(str, upper)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            result = audit(f.read(MAX_BYTES+1), args.expected_sha256)
    except (ValueError, OSError, RecursionError) as e:
        p.exit(2, f"switch interval equivalence audit unavailable: {e}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
