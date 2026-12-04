#!/usr/bin/env python3
"""Bound I-minus-V timing conditional on a shared hardware trigger epoch.

The same bounded origin is added once to each recorded relative tag. Independent
per-channel residual intervals then give the sharp signed skew envelope. The
frozen declaration is not a hardware calibration or proof that clocks agree.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_held_trigger_affine_clock import interval
    from .predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number
else:
    from audit_held_trigger_affine_clock import interval
    from predict_curve_from_saved_ridge import IDENT, exact, fields, items, match, pinned, query_number


def ident(value):
    if not match(value, IDENT):
        raise ValueError("invalid event or trigger identifier")
    return value


def encoded(bounds):
    return list(map(str, bounds))


def audit(plan, evidence):
    fields(plan, {"events"})
    fields(evidence, {"rows"})
    expected = {}
    for row in items(plan["events"], 1, 4096):
        fields(row, {"event_id", "trigger_id", "epoch_s", "voltage_residual_s",
                     "current_residual_s", "max_abs_skew_s"})
        key = ident(row["event_id"])
        if key in expected:
            raise ValueError("duplicate planned timing event")
        budget = query_number(row["max_abs_skew_s"])
        if budget < 0:
            raise ValueError("negative skew budget")
        expected[key] = (ident(row["trigger_id"]), interval(row["epoch_s"]),
                         interval(row["voltage_residual_s"]),
                         interval(row["current_residual_s"]), budget)
    recorded = {}
    for row in items(evidence["rows"], 0, len(expected)):
        fields(row, {"event_id", "voltage", "current"})
        key = ident(row["event_id"])
        if key not in expected or key in recorded:
            raise ValueError("unexpected or duplicate timing evidence")
        channels = []
        for kind in ("voltage", "current"):
            entry = row[kind]
            if entry is None:
                channels.append(None)
            else:
                fields(entry, {"trigger_id", "tag_s"})
                channels.append((ident(entry["trigger_id"]), query_number(entry["tag_s"])))
        recorded[key] = channels

    outputs = []
    for key in sorted(expected):
        trig, (e0, e1), (v0, v1), (i0, i1), budget = expected[key]
        v, i = recorded.get(key, (None, None))
        report = {"event_id": key, "trigger_id": trig, "max_abs_skew_s": str(budget),
                  "voltage_absolute_s": None, "current_absolute_s": None,
                  "skew_s": None, "independent_epoch_comparator_s": None}
        if v is None or i is None:
            status = "HOLD_MISSING_CHANNEL"
        elif v[0] != trig or i[0] != trig:
            status = "HOLD_TRIGGER_MISMATCH"
        else:
            vrel = exact(v[1] + v0), exact(v[1] + v1)
            irel = exact(i[1] + i0), exact(i[1] + i1)
            vab = exact(e0 + vrel[0]), exact(e1 + vrel[1])
            iab = exact(e0 + irel[0]), exact(e1 + irel[1])
            lo, hi = exact(irel[0] - vrel[1]), exact(irel[1] - vrel[0])
            report.update(voltage_absolute_s=encoded(vab), current_absolute_s=encoded(iab),
                          skew_s=encoded((lo, hi)), independent_epoch_comparator_s=encoded(
                              (exact(iab[0] - vab[1]), exact(iab[1] - vab[0]))))
            status = ("WITHIN_BOUND" if -budget <= lo <= hi <= budget else
                      "OUTSIDE_BOUND" if hi < -budget or lo > budget else
                      "HOLD_PARTIAL_OVERLAP")
        outputs.append({**report, "status": status})
    return {"scope": "DECLARED_SHARED_TRIGGER_RELATIVE_TIMING_NOT_CALIBRATION",
            "status": "PASS" if all(r["status"] == "WITHIN_BOUND" for r in outputs) else "HOLD",
            "events": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("plan", "evidence"):
        parser.add_argument(kind, type=Path)
        parser.add_argument(f"--expected-{kind}-sha256", required=True)
    a = parser.parse_args()
    try:
        result = audit(pinned(a.plan, a.expected_plan_sha256),
                       pinned(a.evidence, a.expected_evidence_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"shared-trigger timing audit unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": a.expected_plan_sha256,
                      "evidence_sha256": a.expected_evidence_sha256}, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
