#!/usr/bin/env python3
"""Read back full-roster detector calibration counts on declared protocols.

A design freezes acquisition, candidate detector, independent reference
protocol, trace identity and intended reference stratum before outcomes.
Only rows confirming that stratum and producing a detector label count as
resolved. Bounds allow every unresolved item to be either correct or wrong,
conditional on its registered stratum. They concern this trace roster only,
not future population error, independent physical lineage or transport.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import SHA, _id, _pinned
else:
    from evaluate_curve_population_contrast import SHA, _id, _pinned

PROTOCOL_FIELDS = ("acquisition_protocol_id", "detector_revision_id", "reference_protocol_id")
PLAN_FIELDS = {"trace_id", "arm", "expected_event"}
ROW_FIELDS = {"trace_id", "arm", "trace_sha256", "reference_event", "detected_event",
              *PROTOCOL_FIELDS}
MAX_TRACES = 10_000
MAX_ARMS = 64


def _fields(obj, keys, name):
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError(f"unexpected {name} fields")


def _bool_or_null(value):
    if value is not None and type(value) is not bool:
        raise ValueError("reference and detector labels must be boolean or null")


def audit(plan, receipt):
    _fields(plan, ("arms", "roster"), "calibration plan")
    _fields(receipt, ("rows",), "calibration receipt")
    arms = plan["arms"]
    if type(arms) is not dict or not 1 <= len(arms) <= MAX_ARMS:
        raise ValueError("expected bounded nonempty arm mapping")

    arm_aliases, scopes = set(), set()
    for arm, protocol in arms.items():
        folded = _id(arm).casefold()
        if folded in arm_aliases:
            raise ValueError("nonunique arm identity")
        arm_aliases.add(folded)
        _fields(protocol, PROTOCOL_FIELDS, "arm protocol")
        ids = tuple(_id(protocol[name]).casefold() for name in PROTOCOL_FIELDS)
        if ids in scopes:
            raise ValueError("arms cannot alias the same calibration scope")
        scopes.add(ids)
        if ids[1] == ids[2]:
            raise ValueError("reference and detector cannot declare the same identifier")

    roster = plan["roster"]
    if type(roster) is not list or not 1 <= len(roster) <= MAX_TRACES:
        raise ValueError("expected nonempty bounded calibration roster")
    index, trace_aliases = {}, set()
    for row in roster:
        _fields(row, PLAN_FIELDS, "planned trace row")
        trace, arm = map(_id, (row["trace_id"], row["arm"]))
        label = row["expected_event"]
        if trace.casefold() in trace_aliases:
            raise ValueError("duplicate or aliased trace identity")
        if arm not in arms or type(label) is not bool:
            raise ValueError("every planned trace requires an arm and known stratum")
        trace_aliases.add(trace.casefold())
        index[trace] = (arm, label)

    cells = {(a, e): {"planned_n": 0, "known_correct": 0, "known_errors": 0,
                      "unresolved": 0, "unresolved_traces": {}}
             for a in arms for e in (False, True)}
    for arm, label in index.values():
        cells[arm, label]["planned_n"] += 1
    if any(not c["planned_n"] for c in cells.values()):
        raise ValueError("each calibration arm requires both planned reference strata")

    rows = receipt["rows"]
    if type(rows) is not list or len(rows) > len(roster):
        raise ValueError("invalid receipt roster size")
    resolved_rows, digests = {}, set()
    for row in rows:
        _fields(row, ROW_FIELDS, "acquired trace row")
        trace, arm = map(_id, (row["trace_id"], row["arm"]))
        acquired, detected = row["reference_event"], row["detected_event"]
        _bool_or_null(acquired)
        _bool_or_null(detected)
        if trace not in index or trace in resolved_rows:
            raise ValueError("unplanned or duplicated acquired trace")
        planned_arm, planned_label = index[trace]
        if arm != planned_arm or any(
                _id(row[key]) != arms[planned_arm][key] for key in PROTOCOL_FIELDS):
            raise ValueError("trace calibration scope differs from freeze")
        digest = row["trace_sha256"]
        if type(digest) is not str or not SHA.fullmatch(digest) or digest in digests:
            raise ValueError("invalid or reused trace bytes")
        digests.add(digest)
        if acquired is not None and acquired != planned_label:
            raise ValueError("reference contradicts registered trace stratum")
        resolved_rows[trace] = (acquired, detected)

    def missing_reason(labels):
        if labels is None:
            return "TRACE_NOT_RETURNED"
        acquired, detected = labels
        if acquired is None and detected is None:
            return "REFERENCE_AND_DETECTOR_UNRESOLVED"
        if acquired is None:
            return "REFERENCE_UNRESOLVED"
        if detected is None:
            return "DETECTOR_UNRESOLVED"
        return None

    for trace, (arm, label) in sorted(index.items()):
        cell = cells[arm, label]
        pair = resolved_rows.get(trace)
        reason = missing_reason(pair)
        if reason:
            cell["unresolved"] += 1
            cell["unresolved_traces"][trace] = reason
        else:
            cell["known_correct" if pair[0] == pair[1] else "known_errors"] += 1

    for cell in cells.values():
        n, e, unknown = cell["planned_n"], cell["known_errors"], cell["unresolved"]
        cell["error_fraction_bounds"] = [str(Fraction(e, n)), str(Fraction(e + unknown, n))]
    n_unresolved = sum(c["unresolved"] for c in cells.values())
    return {
        "scope": "FINITE_DECLARED_TRACE_ROSTER_CONDITIONAL_ON_REGISTERED_STRATA_ONLY",
        "status": "INCOMPLETE" if n_unresolved else "COMPLETE",
        "planned_traces": len(roster),
        "unresolved_traces": n_unresolved,
        "arms": {a: {**arms[a], "false_positive": cells[a, False], "false_negative": cells[a, True]}
                 for a in sorted(arms)},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(_pinned(args.plan, args.expected_plan_sha256),
                       _pinned(args.receipt, args.expected_receipt_sha256))
        report.update(plan_sha256=args.expected_plan_sha256, receipt_sha256=args.expected_receipt_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
