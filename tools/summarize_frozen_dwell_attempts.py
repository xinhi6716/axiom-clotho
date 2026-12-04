#!/usr/bin/env python3
"""Summarize detector flags by a common endpoint on a frozen attempt roster.

Plan = {administrative_end_s, arms: {short:{protocol_id,reads},long:{...}},
        roster: [{attempt_id,device_id,arm},...]}. Each arm's reads has the
same schema as decode_observed_latched_event_censor. Receipt = {attempts:
[{attempt_id,protocol_id,rows},...]}, with boolean/null decoder rows.
A missing attempt or unresolved/contradictory decoder result remains in the
denominator. The intervals are sharp descriptive missing-label bounds for
the assigned roster, not latent-event or confidence intervals. Device-level
summaries do not assert independent attempts or unique physical genealogy.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .decode_observed_latched_event_censor import decode
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from decode_observed_latched_event_censor import decode
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

ARMS = ("short", "long")
MAX_ATTEMPTS = 8192
MAX_READ_OPPORTUNITIES = 200_000


def _summary(states):
    n = len(states)
    events = states.count("EVENT")
    non_events = states.count("NO_EVENT")
    unresolved = n - events - non_events
    return {"planned_n": n, "events": events, "non_events": non_events,
            "unresolved": unresolved,
            "observed_positive": [str(Fraction(events, n)), str(Fraction(n - non_events, n))]}


def summarize(plan, receipt):
    _keys(plan, ("administrative_end_s", "arms", "roster"))
    _keys(receipt, ("attempts",))
    _keys(plan["arms"], ARMS)
    horizon = _num(plan["administrative_end_s"])
    if horizon <= 0:
        raise ValueError("administrative horizon must be positive")
    protocols, decoder_plans = {}, {}
    for arm in ARMS:
        p = plan["arms"][arm]
        _keys(p, ("protocol_id", "reads"))
        protocols[arm] = _id(p["protocol_id"])
        decoder_plans[arm] = {"arm": arm, "reads": p["reads"],
                              "administrative_end_s": str(horizon)}
        decode(decoder_plans[arm], {"arm": arm, "rows": []})

    enrolled = plan["roster"]
    if type(enrolled) is not list or not 1 <= len(enrolled) <= MAX_ATTEMPTS:
        raise ValueError("expected bounded nonempty attempt roster")
    roster = {}
    arm_sizes = dict.fromkeys(ARMS, 0)
    for p in enrolled:
        _keys(p, ("attempt_id", "device_id", "arm"))
        aid, did, arm = (_id(p[k]) for k in ("attempt_id", "device_id", "arm"))
        if aid in roster or arm not in ARMS:
            raise ValueError("duplicate attempt or unknown arm")
        roster[aid] = (did, arm)
        arm_sizes[arm] += 1
    if not all(arm_sizes.values()):
        raise ValueError("both arms require registered attempts")
    if sum(arm_sizes[a] * len(decoder_plans[a]["reads"]) for a in ARMS) > MAX_READ_OPPORTUNITIES:
        raise ValueError("planned total read-opportunity budget exceeded")

    rows = receipt["attempts"]
    if type(rows) is not list or len(rows) > len(roster):
        raise ValueError("unexpected attempt receipt roster")
    by_id = {}
    for row in rows:
        _keys(row, ("attempt_id", "protocol_id", "rows"))
        aid = _id(row["attempt_id"])
        if aid not in roster or aid in by_id:
            raise ValueError("unknown or duplicate attempt receipt")
        if _id(row["protocol_id"]) != protocols[roster[aid][1]]:
            raise ValueError("attempt receipt protocol differs from its frozen arm")
        by_id[aid] = row["rows"]

    attempts = []
    states = {a: [] for a in ARMS}
    devices = {a: defaultdict(list) for a in ARMS}
    for aid, (did, arm) in roster.items():
        label, state, lower, upper = "UNKNOWN", "OMITTED_ATTEMPT", None, None
        if aid in by_id:
            r = decode(decoder_plans[arm], {"arm": arm, "rows": by_id[aid]})
            state = r["state"]
            if state in ("LEFT", "INTERVAL"):
                label = "EVENT"
            elif state == "RIGHT_ADMINISTRATIVE":
                label = "NO_EVENT"
            lower = r["observed_lower_exclusive_s"]
            upper = r["observed_upper_inclusive_s"]
        states[arm].append(label)
        devices[arm][did].append(label)
        attempts.append({"attempt_id": aid, "device_id": did, "arm": arm,
                         "state": state, "label": label,
                         "observed_lower_exclusive_s": lower, "observed_upper_inclusive_s": upper})

    arms = {arm: {"protocol_id": protocols[arm], **_summary(states[arm]),
                  "devices": {did: _summary(v) for did, v in sorted(devices[arm].items())}}
            for arm in ARMS}
    return {"scope": "ALL_ASSIGNED_ATTEMPT_DETECTED_EVENT_MISSING_LABEL_BOUNDS",
            "administrative_end_s": str(horizon),
            "status": "INCOMPLETE" if any(a["unresolved"] for a in arms.values()) else "COMPLETE",
            "arms": arms, "attempts": attempts}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("plan", "receipt"):
        p.add_argument(label, type=Path)
        p.add_argument(f"--expected-{label}-sha256", required=True)
    args = p.parse_args(argv)
    try:
        out = summarize(_pinned(args.plan, args.expected_plan_sha256),
                        _pinned(args.receipt, args.expected_receipt_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        p.exit(2, f"{p.prog}: {exc}\n")
    print(json.dumps(dict(out, plan_sha256=args.expected_plan_sha256,
                          receipt_sha256=args.expected_receipt_sha256), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
