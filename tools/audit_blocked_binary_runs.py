#!/usr/bin/env python3
"""Exact lower-tail binary persistence diagnostic under fixed block counts.

Labels within each predeclared block are in verified physical acquisition
order. The test statistic sums transitions between adjacent observations
within blocks; no block boundary contributes. The reference is uniform over
the product of fixed-count within-block permutations. This requires joint
exchangeability under those permutations; conditionally independent and
constant Bernoulli probabilities within each block suffice. A time trend
within a block, outcome-selected boundaries, or unsupported across-block
dependence can invalidate the procedure. This is not a cause or physical
state test. The CLI seals the block roster and ordered receipt separately,
but neither digest verifies chronology, completeness, or exchangeability.
"""

import argparse
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields


ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
MAX_BLOCKS = 256
MAX_LABELS = 2048
MAX_BYTES = 1_000_000
SCOPE = "CONDITIONAL_WITHIN_BLOCK_EXCHANGEABILITY_NOT_ESTABLISHED"


@lru_cache(maxsize=64)
def _law(zeros, ones):
    """Count sequences by transition total via compositions of positive runs."""
    if not zeros or not ones:
        return ((0, 1),)
    # With equal numbers of zero- and one-runs, either starting label is valid.
    # With one more run of a label, that label must start and end the block.
    a = [comb(zeros-1, k) for k in range(min(zeros-1, ones)+1)]
    b = [comb(ones-1, k) for k in range(min(ones-1, zeros)+1)]
    sizes = {}
    for k in range(min(zeros, ones)):
        sizes[2*k+1] = 2*a[k]*b[k]
        even = (a[k+1]*b[k] if k+1<len(a) else 0) + (a[k]*b[k+1] if k+1<len(b) else 0)
        if even:
            sizes[2*k+2] = even
    return tuple(sorted(sizes.items()))


def _id(x):
    return type(x) is str and ID.fullmatch(x) is not None


def audit(payload):
    if type(payload) is not dict or payload.keys() != {"block_ids", "blocks"}:
        raise ValueError("expected frozen block IDs and ordered blocks")
    planned, blocks = payload["block_ids"], payload["blocks"]
    if (type(planned) is not list or not 1<=len(planned)<=MAX_BLOCKS
            or not all(map(_id, planned)) or len(set(planned))!=len(planned)
            or type(blocks) is not list or len(blocks)!=len(planned)):
        raise ValueError("missing, excessive or duplicate declared block IDs")
    roster = {}
    total = 0
    for b in blocks:
        if (type(b) is not dict or b.keys() != {"block_id","labels"}
                or not _id(b["block_id"]) or b["block_id"] in roster
                or type(b["labels"]) is not list or not b["labels"]):
            raise ValueError("invalid ordered block")
        labels = b["labels"]
        total += len(labels)
        if total>MAX_LABELS or not all(type(x) is int and x in (0,1) for x in labels):
            raise ValueError("label budget exceeded or a value is not exact binary 0/1")
        roster[b["block_id"]] = labels
    if set(planned)!=roster.keys():
        raise ValueError("observed blocks do not equal the frozen roster")

    law = {0:1}
    assignment_count = 1
    observed = 0
    summaries = []
    for ident in planned:
        data = roster[ident]
        n = len(data)
        ones = sum(data)
        transitions = sum(a!=b for a,b in zip(data,data[1:]))
        observed += transitions
        ways = comb(n, ones)
        assignment_count *= ways
        folded = {}
        for i, x in law.items():
            for j, y in _law(n-ones, ones):
                folded[i+j] = folded.get(i+j,0)+x*y
        law = folded
        summaries.append({"block_id":ident,"n":n,"ones":ones,"zeros":n-ones,
                          "transitions":transitions,"conditional_assignments":str(ways)})
    if sum(law.values()) != assignment_count or observed not in law:
        raise ArithmeticError("conditional distribution failed integer checks")
    tail = sum(c for t,c in law.items() if t<=observed)
    no_power = len(law)==1
    return {"status":"NO_POWER" if no_power else "EXACT", "scope":SCOPE,
            "n_labels":total,"n_blocks":len(planned),
            "observed_within_block_transitions":observed,
            "conditional_assignment_count":str(assignment_count),
            "lower_tail_count":str(tail),
            "p_lower":None if no_power else str(Fraction(tail,assignment_count)),
            "per_block":summaries,
            "reference_distribution":{str(t):str(c) for t,c in sorted(law.items())}}


def _open(path, pin):
    if DIGEST.fullmatch(pin) is None:
        raise ValueError("expected lowercase SHA-256")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES+1)
    if not 0<len(raw)<=MAX_BYTES or sha256(raw).hexdigest()!=pin:
        raise ValueError("receipt exceeds budget or its frozen pin differs")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--expected-receipt-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        plan = _open(args.plan,args.expected_plan_sha256)
        receipt = _open(args.receipt,args.expected_receipt_sha256)
        if (type(plan) is not dict or plan.keys() != {"block_ids"}
                or type(receipt) is not dict or receipt.keys() != {"blocks"}):
            raise ValueError("expected block_ids plan and separate blocks receipt")
        result = audit({**plan, **receipt})
        result.update(plan_sha256=args.expected_plan_sha256,
                      receipt_sha256=args.expected_receipt_sha256)
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        result = {"status":"HOLD", "reason":str(exc)}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] != "HOLD" else 2


if __name__ == "__main__":
    raise SystemExit(main())
