#!/usr/bin/env python3
"""Compare first persistent strict |I| episodes on recorded interpolants.

Qualifying connected above-threshold episodes have span >= a positive protocol
duration. An excluded threshold-touch point splits episodes; exactly equal
span qualifies even if an endpoint is open, and endpoint membership is
reported. A left-prevalent episode's true duration is unknown even if its
clipped span is short. Results concern recorded interpolants, not analog
dwell or independent alignment. The optional detection-plan pin binds the
threshold, analysis window, and original gap caps as well as the duration.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
import sys

if __package__:
    from . import audit_paired_current_dwell as dwell
    from .audit_paired_current_disagreement_episodes import atoms
else:
    import audit_paired_current_dwell as dwell
    from audit_paired_current_disagreement_episodes import atoms


POLICY = "clotho.current-persistence.v1:strict-abs;connected-span>=duration"


def _minimum(value):
    duration = dwell.number(value)
    if duration <= 0:
        raise ValueError("minimum persistence must be positive")
    return duration


def policy_sha256(minimum_persistence_s):
    """Fingerprint of duration and fixed episode semantics; not a data pin."""
    return sha256(f"{POLICY}\n{_minimum(minimum_persistence_s)}\n".encode("ascii")).hexdigest()

def detection_plan_sha256(paired, minimum_persistence_s):
    """Pin semantic detection parameters, not the recorded signal itself."""
    if (not isinstance(paired, dict)
            or paired.keys() != {"time_basis", "window_s", "threshold_a", "arm_a", "arm_b"}
            or paired["time_basis"] != dwell.BASIS):
        raise ValueError("detection plan requires the declared common-clock receipt")
    window = paired["window_s"]
    if not isinstance(window, list) or len(window) != 2:
        raise ValueError("detection plan requires two window boundaries")
    lo, hi = map(dwell.number, window)
    threshold = dwell.number(paired["threshold_a"])
    if lo >= hi or threshold < 0:
        raise ValueError("invalid detection plan window or threshold")
    caps = []
    for name in ("arm_a", "arm_b"):
        arm = paired[name]
        if not isinstance(arm, dict) or arm.keys() != {"samples", "max_adjacent_gap_s"}:
            raise ValueError("detection plan requires both original gap caps")
        cap = dwell.number(arm["max_adjacent_gap_s"])
        if cap <= 0:
            raise ValueError("detection plan gap caps must be positive")
        caps.append(cap)
    fields = ("clotho.current-persistence.plan.v1", POLICY, dwell.BASIS,
              str(_minimum(minimum_persistence_s)), str(lo), str(hi),
              str(threshold), *(str(cap) for cap in caps))
    return sha256(("\n".join(fields) + "\n").encode("ascii")).hexdigest()


def _episodes(trace, lo, hi, threshold):
    cuts = [lo, *(t for t in trace[0] if lo < t < hi), hi]
    episode = None
    for left, right in zip(cuts, cuts[1:]):
        kind, values = dwell.span(trace, left, right)
        if kind != "admitted":
            raise ValueError("persistent onset requires complete original-gap coverage")
        # Strict disagreement against zero is precisely single-arm exceedance.
        for p, q, ip, iq in atoms(values, (0, 0), threshold, left, right):
            if episode is None:
                episode = (p, q, ip, iq)
                continue
            x, y, ix, iy = episode
            if p == y and (ip or iy):
                episode = (x, q, ix or (p == x and ip), iq)
            else:
                yield episode
                episode = (p, q, ip, iq)
    if episode is not None:
        yield episode


def first_persistent_episode(trace, lo, hi, threshold, minimum):
    skipped = 0
    for a, b, ia, ib in _episodes(trace, lo, hi, threshold):
        span = b - a
        dwell.budget(span)
        witness = {"start_s": str(a), "end_s": str(b), "span_s": str(span),
                   "start_included": ia, "end_included": ib}
        if a == lo and ia:
            return {"status": "LEFT_CENSORED_FIRST_EPISODE", "onset_s": None,
                    "qualification_boundary_s": None, "qualification_boundary_included": None,
                    "observed_span_meets_minimum": span >= minimum, "episode": witness,
                    "short_completed_episodes": skipped}
        if span >= minimum:
            qualification = a + minimum
            dwell.budget(qualification)
            return {"status": "START_BOUNDARY" if a == lo else "INTERIOR_ONSET",
                    "onset_s": str(a), "qualification_boundary_s": str(qualification),
                    "qualification_boundary_included": qualification < b or ib,
                    "observed_span_meets_minimum": True, "episode": witness,
                    "short_completed_episodes": skipped}
        if b == hi and ib:
            return {"status": "RIGHT_CENSORED_PENDING", "onset_s": None,
                    "qualification_boundary_s": None, "qualification_boundary_included": None,
                    "observed_span_meets_minimum": False, "episode": witness,
                    "short_completed_episodes": skipped}
        skipped += 1
    return {"status": "NO_QUALIFYING_EPISODE_IN_WINDOW", "onset_s": None,
            "qualification_boundary_s": None, "qualification_boundary_included": None,
            "observed_span_meets_minimum": False, "episode": None,
            "short_completed_episodes": skipped}


def audit(receipt, *, expected_policy_sha256, expected_detection_plan_sha256=None):
    if not isinstance(receipt, dict) or receipt.keys() != {"paired_receipt", "minimum_persistence_s"}:
        raise ValueError("expected paired_receipt and minimum_persistence_s")
    pin = policy_sha256(receipt["minimum_persistence_s"])
    if not isinstance(expected_policy_sha256, str) or pin != expected_policy_sha256:
        raise ValueError("persistence policy differs from external pin")
    paired = receipt["paired_receipt"]
    plan_pin = None
    if expected_detection_plan_sha256 is not None:
        plan_pin = detection_plan_sha256(paired, receipt["minimum_persistence_s"])
        if plan_pin != expected_detection_plan_sha256:
            raise ValueError("detection plan differs from external pin")
    coverage = dwell.audit(paired)
    minimum = _minimum(receipt["minimum_persistence_s"])
    out = {"scope": "PAIRED_RECORDED_PERSISTENT_CURRENT_ONSETS_NOT_ANALOG_LATENCY",
           "policy_sha256": pin, "pin_scope": "PERSISTENCE_POLICY_ONLY_NOT_PAIRED_DATA",
           "minimum_persistence_s": str(minimum),
           "window_s": coverage["window_s"], "threshold_a": coverage["threshold_a"],
           "arm_a_coverage_s": coverage["arm_a_coverage_s"],
           "arm_b_coverage_s": coverage["arm_b_coverage_s"],
           "common_admitted_s": coverage["common_admitted_s"],
           "complete_window": coverage["complete_window"],
           "complete_window_persistent_onset": None}
    if plan_pin is not None:
        out["detection_plan_sha256"] = plan_pin
        out["detection_plan_pin_scope"] = "POLICY_THRESHOLD_WINDOW_GAP_CAPS_NOT_PAIRED_DATA"
    if not out["complete_window"]:
        return out
    lo, hi = map(dwell.number, paired["window_s"])
    threshold = dwell.number(paired["threshold_a"])
    a, b = (first_persistent_episode(dwell.arm(paired[key]), lo, hi, threshold, minimum)
            for key in ("arm_a", "arm_b"))
    delay = order = None
    if a["status"] == b["status"] == "INTERIOR_ONSET":
        delta = Fraction(b["onset_s"]) - Fraction(a["onset_s"])
        dwell.budget(delta)
        delay = str(delta)
        order = "A_FIRST" if delta > 0 else "B_FIRST" if delta < 0 else "TIED"
    out["complete_window_persistent_onset"] = {
        "arm_a": a, "arm_b": b, "b_minus_a_onset_s": delay, "interior_onset_order": order}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-policy-sha256", required=True)
    parser.add_argument("--expected-detection-plan-sha256",
                        help="independently frozen policy, threshold, window and per-arm gap caps")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(dwell.MAX_BYTES + 1)
        if len(raw) > dwell.MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        receipt = json.loads(raw.decode("utf-8"), object_pairs_hook=dwell.unique_fields)
        out = audit(receipt, expected_policy_sha256=args.expected_policy_sha256,
                    expected_detection_plan_sha256=args.expected_detection_plan_sha256)
    except (ValueError, RecursionError) as exc:
        print(f"paired persistent current onset unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return int(not out["complete_window"])


if __name__ == "__main__":
    raise SystemExit(main())
