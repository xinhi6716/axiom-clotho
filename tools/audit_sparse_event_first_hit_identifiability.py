#!/usr/bin/env python3
"""Identify possible first positive sampled states under two explicit hypotheses.

The unrestricted transient hypothesis permits any binary completion of the
roster. The single latched step permits only 0*1*. Results concern the frozen
sample ordinals, not continuous time, detection accuracy, or device kinetics.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

MAX_SAMPLES = 4096


def inclusive_runs(indices, times):
    groups = []
    for i in indices:
        if groups and groups[-1][1] + 1 == i:
            groups[-1][1] = i
        else:
            groups.append([i, i])
    return [{"first_index": lo, "last_index": hi,
             "first_sample_time_s": None if times is None else str(times[lo]),
             "last_sample_time_s": None if times is None else str(times[hi])}
            for lo, hi in groups]


def report(indices, times, no_hit, contradiction=False):
    return {"first_hit_sample_runs": inclusive_runs(indices, times),
            "no_hit_in_sample_roster_possible": no_hit,
            "compatible": not contradiction}


def audit(plan, receipt):
    _keys(plan, ("series_id", "clock_status", "samples"))
    _keys(receipt, ("series_id", "rows"))
    series = _id(plan["series_id"])
    if _id(receipt["series_id"]) != series:
        raise ValueError("receipt and planned sample series differ")
    clock = plan["clock_status"]
    if clock not in ("VERIFIED", "UNRESOLVED"):
        raise ValueError("clock_status must be VERIFIED or UNRESOLVED")
    samples = plan["samples"]
    if type(samples) is not list or not 1 <= len(samples) <= MAX_SAMPLES:
        raise ValueError("expected a nonempty bounded sample roster")
    positions, stamps = {}, []
    for sample in samples:
        _keys(sample, ("sample_id", "elapsed_s"))
        key = _id(sample["sample_id"])
        if key in positions:
            raise ValueError("duplicate planned sample")
        positions[key] = len(positions)
        value = sample["elapsed_s"]
        if clock == "VERIFIED":
            t = _num(value)
            if t < 0 or (stamps and t <= stamps[-1]):
                raise ValueError("verified sample times must strictly increase in roster order")
            stamps.append(t)
        elif value is not None:
            # An unverified clock may carry numerical tags, but do not sort by
            # them or export them as evidence of elapsed time.
            _num(value)

    rows = receipt["rows"]
    if type(rows) is not list or len(rows) > len(positions):
        raise ValueError("unexpected receipt roster")
    flags = {}
    for row in rows:
        _keys(row, ("sample_id", "flag"))
        sid = _id(row["sample_id"])
        if sid not in positions or positions[sid] in flags:
            raise ValueError("unknown or duplicate observed sample")
        flag = row["flag"]
        if flag is not None and type(flag) is not bool:
            raise ValueError("sample flag must be boolean or null")
        flags[positions[sid]] = flag

    n = len(positions)
    first_positive = min((i for i, f in flags.items() if f is True), default=n)
    last_negative = max((i for i, f in flags.items() if f is False), default=-1)
    times = stamps if clock == "VERIFIED" else None
    free = [i for i in range(first_positive) if flags.get(i) is None]
    if first_positive < n:
        free.append(first_positive)
    contradiction = first_positive < last_negative
    step = range(last_negative + 1, min(n - 1, first_positive) + 1) if not contradiction else ()
    return {
        "scope": "FIRST_POSITIVE_AT_FROZEN_SAMPLES_NOT_CONTINUOUS_TIME",
        "series_id": series,
        "clock_status": clock,
        "ordinal_base": 0,
        "planned_samples": n,
        "observed_flags": sum(f is not None for f in flags.values()),
        "missing_samples": n - sum(f is not None for f in flags.values()),
        "first_observed_positive_index": None if first_positive == n else first_positive,
        "last_observed_negative_index": None if last_negative < 0 else last_negative,
        "transient_unrestricted": report(free, times, first_positive == n),
        "single_latched_step": report(step, times, first_positive == n and not contradiction, contradiction),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        p.add_argument(name, type=Path)
        p.add_argument(f"--expected-{name}-sha256", required=True)
    a = p.parse_args(argv)
    try:
        result = audit(_pinned(a.plan, a.expected_plan_sha256),
                       _pinned(a.receipt, a.expected_receipt_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        p.exit(2, f"sparse first-hit audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.expected_plan_sha256,
                      "receipt_sha256": a.expected_receipt_sha256}, sort_keys=True))


if __name__ == "__main__":
    main()
