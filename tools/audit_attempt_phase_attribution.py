#!/usr/bin/env python3
"""Partition one declared attempt's wall time by its recorded concurrent phases.

This is not a device interface or an idle-time/power estimate. The complement
is unclassified; it may contain unlogged activity. Per-kind union durations
can overlap. Only the active-kind partitions are mutually exclusive.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

if __package__:
    from .audit_weighted_mean_power import decimal, unique_pairs
else:
    from audit_weighted_mean_power import decimal, unique_pairs

KINDS = frozenset({"initialization","write","read","verify","reset","settle","transfer"})
OUTCOMES = frozenset({"success","timeout","failed","aborted","unknown"})


def audit(receipt, *, window=None):
    """Optionally attribute a positive subwindow of a fully validated receipt.

    Counts and raw durations refer to positive intersections with the selected
    window; the original attempt's classification is retained even if the
    slice does not contain its termination.
    """
    keys = {"clock","attempt_window_s","terminal_outcome","phase_records"}
    if not isinstance(receipt,dict) or set(receipt)!=keys:
        raise ValueError("invalid attempt receipt fields")
    if receipt["clock"] != "DECLARED_COMMON_MONOTONIC_SECONDS":
        raise ValueError("one explicitly declared common monotonic clock required")
    outcome = receipt["terminal_outcome"]
    if not isinstance(outcome,str) or outcome not in OUTCOMES:
        raise ValueError("invalid terminal outcome")
    bounds = receipt["attempt_window_s"]
    if not isinstance(bounds,list) or len(bounds)!=2:
        raise ValueError("expected exact [start,end] attempt bounds")
    start,end = map(decimal,bounds)
    if start>=end:
        raise ValueError("attempt window must have positive duration")
    attempt_start,attempt_end = start,end
    if window is not None:
        if not isinstance(window,(list,tuple)) or len(window)!=2:
            raise ValueError("expected exact [start,end] analysis bounds")
        start,end = map(decimal,window)
        if not attempt_start<=start<end<=attempt_end:
            raise ValueError("analysis window must be positive and inside declared attempt")
    raw = receipt["phase_records"]
    if not isinstance(raw,list) or len(raw)>10_000:
        raise ValueError("phase_records must be a bounded list")
    events = defaultdict(Counter,{start:Counter(),end:Counter()})
    ids=set()
    count=Counter()
    raw_work=Fraction(0)
    for row in raw:
        if not isinstance(row,list) or len(row)!=4:
            raise ValueError("expected [record_id,phase,start_s,end_s]")
        tag,kind,lo,hi=row
        if not isinstance(tag,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",tag) or tag in ids:
            raise ValueError("invalid or duplicate phase record ID")
        if not isinstance(kind,str) or kind not in KINDS:
            raise ValueError("unknown phase kind")
        ids.add(tag)
        lo,hi=decimal(lo),decimal(hi)
        if not attempt_start<=lo<hi<=attempt_end:
            raise ValueError("phase interval lies outside declared attempt or has zero duration")
        lo,hi=max(lo,start),min(hi,end)
        if lo>=hi:
            continue
        count[kind]+=1
        raw_work+=hi-lo
        events[lo][kind]+=1
        events[hi][kind]-=1
    active=Counter()
    union_by_kind=defaultdict(Fraction)
    partition=defaultdict(Fraction)
    record_overlap=Fraction(0)
    previous=start
    for point in sorted(events):
        elapsed=point-previous
        if elapsed:
            kinds=tuple(sorted(k for k,n in active.items() if n))
            partition[kinds]+=elapsed
            for k in kinds:
                union_by_kind[k]+=elapsed
            if sum(active.values())>1:
                record_overlap+=elapsed
        active.update(events[point])
        previous=point
    unclassified=partition.get((),Fraction(0))
    between_kinds=sum(x for k,x in partition.items() if len(k)>1)
    result = {
        "scope":"DECLARED_SINGLE_ATTEMPT_CLOCK_NOT_SYSTEM_ENERGY",
        "terminal_outcome":outcome,
        "elapsed_s":str(end-start),
        "raw_sum_of_phase_record_durations_s":str(raw_work),
        "any_recorded_phase_s":str(end-start-unclassified),
        "unclassified_s":str(unclassified),
        "multiple_phase_kinds_s":str(between_kinds),
        "multiple_phase_records_s":str(record_overlap),
        "record_count_by_phase":dict(sorted(count.items())),
        "wall_union_by_phase_s":{k:str(v) for k,v in sorted(union_by_kind.items())},
        "exclusive_wall_partitions":[{"active_phases":k,"elapsed_s":str(v)}
                                     for k,v in sorted(partition.items())],
    }
    if window is not None:
        result.update({
            "scope":"DECLARED_ATTEMPT_SUBWINDOW_CLOCK_NOT_SYSTEM_ENERGY",
            "source_attempt_window_s":[str(attempt_start),str(attempt_end)],
            "analysis_window_s":[str(start),str(end)],
            "terminal_outcome_scope":"SOURCE_ATTEMPT_NOT_SUBWINDOW",
        })
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt",type=Path)
    parser.add_argument("--window",nargs=2,metavar=("START_S","END_S"),
                        help="exact decimal subwindow on the receipt's clock")
    args=parser.parse_args()
    try:
        with args.receipt.open("rb") as f:
            raw=f.read(2_800_001)
        if len(raw)>2_800_000:
            raise ValueError("oversized attempt receipt")
        result=audit(json.loads(raw,object_pairs_hook=unique_pairs),window=args.window)
    except (OSError,ValueError,RecursionError) as exc:
        print(f"invalid attempt receipt: {exc}",file=sys.stderr)
        return 2
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
