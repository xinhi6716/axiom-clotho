#!/usr/bin/env python3
"""Exact first-alert probabilities for a prefix and a longer nested schedule.

Each declared marginal is the probability of a false alert at that look
conditional on an event-free trace under a single common protocol. The two
schedules use the same prefix looks (e.g. two offline scorings of one trace).
An added real electrical read or changed waveform can alter those marginals;
these bounds do not establish detector calibration or independence.
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from math import prod
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import number, unique_fields
    from audit_trace_split_digests import read_bounded

MAX_LOOKS = 32
MAX_BYTES = 8192


def _interval(raw):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError("each look needs a two-endpoint probability interval")
    lo, hi = map(number, raw)
    if not 0 <= lo <= hi <= 1:
        raise ValueError("expected ordered probabilities in [0,1]")
    return lo, hi


def _survival(looks, index):
    return prod((1 - bounds[index] for bounds in looks), start=F(1))


def _free_union(looks):
    return max(lo for lo, _ in looks), min(F(1), sum(hi for _, hi in looks))


def _bounds(prefix, full, extra):
    return {"prefix_false_flag": list(map(str, prefix)),
            "full_false_flag": list(map(str, full)),
            "additional_false_flag": list(map(str, extra))}


def audit(payload):
    if type(payload) is not dict or payload.keys() != {"false_alert_by_look", "prefix_looks"}:
        raise ValueError("unexpected look design fields")
    raw, split = payload["false_alert_by_look"], payload["prefix_looks"]
    if type(raw) is not list or type(split) is not int or not 1 <= split < len(raw) <= MAX_LOOKS:
        raise ValueError("expected nonempty prefix and tail within the look budget")
    looks = [_interval(row) for row in raw]
    before, added = looks[:split], looks[split:]

    # Independence is a conditional scenario, never inferred from the roster.
    smin, smax = _survival(before, 1), _survival(before, 0)
    tmin, tmax = _survival(added, 1), _survival(added, 0)
    independent = _bounds((1 - smax, 1 - smin),
                          (1 - smax*tmax, 1 - smin*tmin),
                          (smin*(1 - tmax), smax*(1 - tmin)))

    # The union can range from nesting at lower marginals to covering as
    # widely as possible at upper marginals. Prefix and tail unions can then
    # be positioned with maximal overlap or maximal separation, respectively.
    plo, phi = _free_union(before)
    tlo, thi = _free_union(added)
    arbitrary = _bounds((plo, phi), _free_union(looks),
                        (max(F(0), tlo-phi), min(thi, 1-plo)))
    return {"scope": "EVENT_FREE_COMMON_PREFIX_FIRST_ALERT_MARGINAL_SENSITIVITY_ONLY",
            "prefix_looks": split, "full_looks": len(looks),
            "independent": independent, "arbitrary_dependence": arbitrary}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--expected-spec-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        raw = read_bounded(args.spec)
        if len(raw) > MAX_BYTES:
            raise ValueError("look design exceeds byte budget")
        digest = sha256(raw).hexdigest()
        if digest != args.expected_spec_sha256:
            raise ValueError("look design SHA-256 mismatch")
        report = audit(json.loads(raw, object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as e:
        ap.exit(2, f"{ap.prog}: {e}\n")
    report["spec_sha256"] = digest
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
