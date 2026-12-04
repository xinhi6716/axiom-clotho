#!/usr/bin/env python3
"""Join frozen attempt and detector-box reports before conditional inversion.

Receipts match on exact declared protocol IDs, a common administrative horizon,
and a separately accepted transfer record. Matching names and hashes does not
demonstrate independent observations or that a detector transports. External
sampling margins are accepted as declared, not established by this tool.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re

if __package__:
    from .audit_dwell_detector_identification import evaluate, probability_box
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from audit_dwell_detector_identification import evaluate, probability_box
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

ARMS = ("short", "long")
SCOPE = ("acquisition_protocol_id", "detector_revision_id", "reference_protocol_id")
OBS = "ALL_ASSIGNED_ATTEMPT_DETECTED_EVENT_MISSING_LABEL_BOUNDS"
BOX = "ZERO_ERROR_CONDITIONAL_DETECTOR_BOXES_NOT_TRANSFER_PROOF"
DIGEST = re.compile(r"[0-9a-f]{64}")
STATE = {"LEFT": "EVENT", "INTERVAL": "EVENT", "RIGHT_ADMINISTRATIVE": "NO_EVENT",
         "OMITTED_ATTEMPT": "UNKNOWN", "CONTRADICTION": "UNKNOWN", "UNRESOLVED": "UNKNOWN"}


def run(plan, observed, calibration):
    _keys(plan, ("scope_by_arm", "administrative_end_s", "transfer", "observed_radius"))
    _keys(plan["scope_by_arm"], ARMS)
    horizon = _num(plan["administrative_end_s"])
    if horizon <= 0:
        raise ValueError("administrative horizon must be positive")
    transfer = plan["transfer"]
    _keys(transfer, ("status", "evidence_sha256"))
    pin = transfer["evidence_sha256"]
    if pin is not None and (type(pin) is not str or not DIGEST.fullmatch(pin)):
        raise ValueError("invalid transfer evidence SHA-256")
    if transfer["status"] not in ("ACCEPTED", "UNRESOLVED"):
        raise ValueError("unrecognized transfer decision")

    scopes = {}
    for a in ARMS:
        scope = plan["scope_by_arm"][a]
        _keys(scope, SCOPE)
        scopes[a] = tuple(_id(scope[k]) for k in SCOPE)
    margins = plan["observed_radius"]
    if margins is not None:
        _keys(margins, ARMS)
        margins = {a: _num(margins[a]) for a in ARMS}
        if not all(0 <= r <= 1 for r in margins.values()):
            raise ValueError("observed margins must be in [0,1]")

    if type(observed) is not dict or observed.get("scope") != OBS:
        raise ValueError("wrong observed receipt scope")
    if type(calibration) is not dict or calibration.get("scope") != BOX:
        raise ValueError("wrong calibration receipt scope")
    if observed.get("status") not in ("COMPLETE", "INCOMPLETE"):
        raise ValueError("invalid observed receipt status")
    if calibration.get("status") not in ("PASS", "HOLD"):
        raise ValueError("invalid calibration receipt status")
    out = {"scope": "DECLARED_TRANSFER_AND_FROZEN_DWELL_RECEIPTS_CONDITIONAL_ONLY",
           "status": "HOLD", "reason": None, "identification": None,
           "transfer_evidence_sha256": pin,
           "sampling_margin_source": "EXTERNAL_DECLARATION" if margins is not None else "NONE"}

    if _num(observed["administrative_end_s"]) != horizon:
        out["reason"] = "ADMINISTRATIVE_HORIZON_MISMATCH"
        return out
    attempts = observed["attempts"]
    if type(attempts) is not list or not 1 <= len(attempts) <= 20000:
        raise ValueError("invalid attempt roster")
    seen = set()
    counts = Counter()
    for row in attempts:
        if type(row) is not dict or not {"attempt_id","arm","device_id","state","label"} <= row.keys():
            raise ValueError("malformed attempt receipt")
        attempt, a = _id(row["attempt_id"]), _id(row["arm"])
        _id(row["device_id"])
        if (attempt in seen or a not in ARMS or type(row["state"]) is not str or
                row["state"] not in STATE or row["label"] != STATE[row["state"]]):
            raise ValueError("unregistered arm, repeated attempt, or conflicting label")
        seen.add(attempt)
        counts[a, row["label"]] += 1
    _keys(observed["arms"], ARMS)
    q, unresolved = {}, 0
    for a in ARMS:
        x = observed["arms"][a]
        if _id(x["protocol_id"]) != scopes[a][0]:
            out["reason"] = "OBSERVED_PROTOCOL_MISMATCH"
            return out
        n, events, non, missing = (x[k] for k in ("planned_n","events","non_events","unresolved"))
        if any(type(c) is not int or c < 0 for c in (n,events,non,missing)) or n <= 0:
            raise ValueError("invalid observed attempt counts")
        if n != events + non + missing or (events,non,missing) != tuple(
            counts[a, name] for name in ("EVENT","NO_EVENT","UNKNOWN")
        ):
            raise ValueError("observed counts do not match attempt roster")
        lo, hi = Fraction(events,n), Fraction(events+missing,n)
        if probability_box(x["observed_positive"]) != (lo, hi):
            raise ValueError("observed risk bounds do not match attempt counts")
        r = 0 if margins is None else margins[a]
        q[a] = [str(max(0,lo-r)),str(min(1,hi+r))]
        unresolved += missing
    if (observed["status"] == "COMPLETE") != (unresolved == 0):
        raise ValueError("observed completeness contradicts attempt counts")
    if transfer["status"] != "ACCEPTED" or pin is None:
        out["reason"] = "NO_ACCEPTED_TRANSFER_EVIDENCE"
        return out
    if calibration["status"] != "PASS":
        out["reason"] = "CALIBRATION_NOT_QUALIFIED"
        return out

    _keys(calibration["detector_boxes"], ARMS)
    spec = {}
    for a in ARMS:
        box = calibration["detector_boxes"][a]
        _keys(box, (*SCOPE, "false_positive", "false_negative"))
        if tuple(_id(box[k]) for k in SCOPE) != scopes[a]:
            out["reason"] = "CALIBRATION_SCOPE_MISMATCH"
            return out
        spec[a] = {"observed_positive": q[a], "false_positive": box["false_positive"],
                   "false_negative": box["false_negative"]}
    result = evaluate(spec)
    out.update(status=result["status"], identification=result,
               reason=None if result["status"]=="PASS" else "DETECTOR_SETS_INFEASIBLE")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "observed", "calibration"):
        ap.add_argument(k, type=Path)
        ap.add_argument(f"--expected-{k}-sha256", required=True)
    args = ap.parse_args(argv)
    keys = ("plan", "observed", "calibration")
    try:
        hashes = {k: getattr(args, "expected_"+k+"_sha256") for k in keys}
        out = run(*(_pinned(getattr(args,k),hashes[k]) for k in keys))
    except (ValueError, OSError, RecursionError, KeyError, TypeError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    out["input_sha256"] = hashes
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"]=="PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
