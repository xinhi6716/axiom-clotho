#!/usr/bin/env python3
"""Compare one equal-cost archival verification query by exact decision support.

The receipt specifies exhaustive pre-query worlds on one frozen scope, and
an independently qualified exact answer for each declared archival query in
each world. This is a decision audit, not a physical measurement request.
Unavailable original records must not be queried or replaced by retries.
The sign objective is minimax sign-class count, then count of ambiguous answer
branches, then worst numerical width. The other objective minimizes worst
numerical width. Neither counts worlds or branches as probabilities.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

try:
    from .audit_late_stratum_success_contrast import _fields, _identity, _unique_fields
except ImportError:
    from audit_late_stratum_success_contrast import _fields, _identity, _unique_fields


MAX_BYTES = 2_000_000
MAX_WORLDS = 4096
MAX_QUERIES = 16
MAX_ANSWER_BRANCHES = 512
RATIONAL = re.compile(r"-?[0-9]{1,24}(?:/[1-9][0-9]{0,23})?")
SIGN = {-1:"B_GREATER",0:"TIE",1:"A_GREATER"}


def _contrast(value):
    if type(value) is not str or RATIONAL.fullmatch(value) is None:
        raise ValueError("expected a bounded exact contrast string")
    q = Fraction(value)
    if not -1 <= q <= 1 or str(q) != value:
        raise ValueError("contrast must be canonical and in [-1,1]")
    return q


def _support(rows):
    lo, hi = min(v for _,v in rows), max(v for _,v in rows)
    examples = {}
    for key,v in rows:
        sign = (v > 0)-(v < 0)
        examples.setdefault(sign,dict(world_id=key,contrast=str(v)))
    signs = sorted(examples)
    return dict(contrast_bounds=[str(lo),str(hi)], width=str(hi-lo),
                signs=[SIGN[x] for x in signs],
                direction=SIGN[signs[0]] if len(signs)==1 and signs[0] else None,
                sign_witnesses={SIGN[x]:examples[x] for x in signs})


def audit(data):
    _fields(data, ("scope_id","world_model_source_id","exhaustive","equal_query_cost",
                   "worlds","queries"))
    scope = _identity(data["scope_id"])
    model = _identity(data["world_model_source_id"])
    if data["exhaustive"] is not True or data["equal_query_cost"] is not True:
        raise ValueError("require exhaustive same-scope worlds and equal query cost")
    queries = data["queries"]
    if type(queries) is not list or len(queries) > MAX_QUERIES:
        raise ValueError("expected bounded archival query list")
    eligible = {}
    unavailable = set()
    for q in queries:
        _fields(q, ("query_id","scope_id","source_id","independently_certified",
                    "archival_lookup_available"))
        key,src = _identity(q["query_id"]), _identity(q["source_id"])
        if key in eligible or key in unavailable:
            raise ValueError("duplicate query identity")
        if _identity(q["scope_id"]) != scope or src == model or q["independently_certified"] is not True:
            raise ValueError("query must declare a separate qualified archival source on same scope")
        if type(q["archival_lookup_available"]) is not bool:
            raise ValueError("archival availability must be a boolean")
        if q["archival_lookup_available"]:
            eligible[key] = {}
        else:
            unavailable.add(key)
    worlds = data["worlds"]
    if type(worlds) is not list or not 1 <= len(worlds) <= MAX_WORLDS:
        raise ValueError("expected nonempty bounded world list")
    outcomes = {}
    branch_count = 0
    for row in worlds:
        _fields(row, ("world_id","contrast","answers"))
        key = _identity(row["world_id"])
        if key in outcomes:
            raise ValueError("duplicate world identity")
        c = _contrast(row["contrast"])
        outcomes[key] = c
        # No synthetic answer for a physically unavailable original lookup.
        _fields(row["answers"], eligible)
        for query,ans in row["answers"].items():
            ans = _identity(ans)
            branch = eligible[query]
            if ans not in branch:
                branch_count += 1
                if branch_count > MAX_ANSWER_BRANCHES:
                    raise ValueError("archival answer branches exceed report budget")
                branch[ans] = []
            branch[ans].append((key,c))
    base = _support(sorted(outcomes.items()))
    reports, width_order, sign_order = {}, {}, {}
    for q, partition in sorted(eligible.items()):
        branches = {value:_support(sorted(rows)) for value,rows in sorted(partition.items())}
        worst_width = max(Fraction(r["width"]) for r in branches.values())
        worst_sign_count = max(len(r["signs"]) for r in branches.values())
        undecided_count = sum(r["direction"] is None for r in branches.values())
        reports[q] = dict(worst_width=str(worst_width), worst_sign_count=worst_sign_count,
                          undecided_branches=undecided_count,
                          all_answers_strict=undecided_count==0, branches=branches)
        width_order[q] = (worst_width,q)
        sign_order[q] = (worst_sign_count,undecided_count,worst_width,q)
    return dict(scope_id=scope,baseline=base,unavailable_queries=sorted(unavailable),
                query_audits=reports,
                width_choice=min(width_order,key=width_order.get) if reports else None,
                sign_choice=min(sign_order,key=sign_order.get) if reports else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("input exceeds receipt byte limit")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))
    except (OSError,ValueError,RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(out,indent=2,ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
