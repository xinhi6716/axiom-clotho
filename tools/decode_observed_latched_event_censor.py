#!/usr/bin/env python3
"""Decode first-event censoring from a frozen roster of latched binary reads.

At each read, the actual sample time is unknown within its declared closed
aperture. A true flag implies that the event has already happened, and a
false flag implies that it has not yet happened. These are external
assumptions: timestamps, latching, and detection accuracy are not validated
by this decoder. Elapsed time starts at zero. An event after the declared
administrative horizon cannot become a within-window event label merely
because a later read is positive. A frozen optional acquisition binding
requires the same program episode, capture source and original acquisition
for each read. Matching identifiers does not authenticate the receipt.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

MAX_READS = 4096


def decode(plan, receipt):
    """Keep all planned reads and bound the event using only observed flags."""
    bound = type(plan) is dict and "acquisition_binding" in plan
    binding_key = ("acquisition_binding",) if bound else ()
    _keys(plan, ("arm", "administrative_end_s", "reads", *binding_key))
    _keys(receipt, ("arm", "rows", *binding_key))
    binding = None
    if bound:
        fields = ("program_episode_id", "capture_source_id")
        for source in (plan, receipt):
            _keys(source["acquisition_binding"], fields)
            for name in fields:
                _id(source["acquisition_binding"][name])
        binding = plan["acquisition_binding"]
        if receipt["acquisition_binding"] != binding:
            raise ValueError("receipt acquisition binding differs from frozen program episode or source")
    arm = _id(plan["arm"])
    if _id(receipt["arm"]) != arm:
        raise ValueError("receipt must match the planned arm")
    horizon = _num(plan["administrative_end_s"])
    if horizon <= 0:
        raise ValueError("administrative horizon must be positive")
    readings = plan["reads"]
    if type(readings) is not list or not 1 <= len(readings) <= MAX_READS:
        raise ValueError("expected a nonempty bounded read roster")
    apertures = {}
    acquisition_key = ("acquisition_id",) if bound else ()
    acquisitions, acquisition_ids = {}, set()
    previous_end = None
    for read in readings:
        _keys(read, ("read_id", "aperture_s", *acquisition_key))
        rid = _id(read["read_id"])
        aperture = read["aperture_s"]
        if type(aperture) is not list or len(aperture) != 2:
            raise ValueError("aperture must contain two exact endpoints")
        lo, hi = map(_num, aperture)
        if (rid in apertures or not 0 <= lo <= hi
                or (previous_end is not None and previous_end >= lo)):
            raise ValueError("read IDs must be unique and apertures strictly ordered and disjoint")
        if bound:
            aid = _id(read["acquisition_id"])
            if aid in acquisition_ids:
                raise ValueError("planned acquisition IDs must be unique")
            acquisitions[rid] = aid
            acquisition_ids.add(aid)
        apertures[rid] = (lo, hi)
        previous_end = hi

    rows = receipt["rows"]
    if type(rows) is not list or len(rows) > len(apertures):
        raise ValueError("unexpected read receipt roster")
    flags = {}
    for row in rows:
        _keys(row, ("read_id", "flag", *acquisition_key))
        rid = _id(row["read_id"])
        flag = row["flag"]
        if rid not in apertures or rid in flags:
            raise ValueError("unknown or duplicate read receipt ID")
        if bound and _id(row["acquisition_id"]) != acquisitions[rid]:
            raise ValueError("read receipt does not match frozen acquisition ID")
        if flag is not None and type(flag) is not bool:
            raise ValueError("read flag must be boolean or null")
        flags[rid] = flag

    first_positive = last_negative = None
    contradiction = None
    evidence = []
    for rid, (lo, hi) in apertures.items():
        flag = flags.get(rid)
        evidence.append({"read_id": rid, "aperture_s": [str(lo), str(hi)],
                         "flag": flag, "receipt_present": rid in flags})
        if bound:
            evidence[-1]["acquisition_id"] = acquisitions[rid]
        if flag is True and first_positive is None:
            first_positive = rid
        elif flag is False:
            if first_positive is not None and contradiction is None:
                contradiction = rid
            last_negative = rid

    result = {
        "scope": "LATCHED_BINARY_EVENT_DECLARED_ELAPSED_APERTURE",
        "arm": arm, "administrative_end_s": str(horizon),
        "status": "HOLD", "state": "UNRESOLVED", "reason": None,
        "lower_exclusive_s": None, "upper_inclusive_s": None,
        "observed_lower_exclusive_s": None, "observed_upper_inclusive_s": None,
        "first_positive_read": first_positive, "last_negative_read": last_negative,
        "first_reversing_read": contradiction, "reads": evidence,
    }
    if bound:
        result["acquisition_binding"] = dict(binding)
    if contradiction is not None:
        result.update(state="CONTRADICTION", reason="POSITIVE_FOLLOWED_BY_NEGATIVE")
        return result

    lower = apertures[last_negative][0] if last_negative is not None else None
    upper = apertures[first_positive][1] if first_positive is not None else None
    if lower is not None:
        result["observed_lower_exclusive_s"] = str(lower)
    if upper is not None:
        result["observed_upper_inclusive_s"] = str(upper)
    if lower is not None and lower >= horizon:
        # Keep the prespecified administrative endpoint as the primary
        # censoring time, even when a later read proves survival through it.
        result.update(status="PASS", state="RIGHT_ADMINISTRATIVE", lower_exclusive_s=str(horizon))
    elif upper is not None and upper <= horizon:
        result.update(status="PASS", state="LEFT" if lower is None else "INTERVAL",
                      upper_inclusive_s=str(upper),
                      lower_exclusive_s=str(lower) if lower is not None else None)
    else:
        result["reason"] = "ADMINISTRATIVE_ENDPOINT_NOT_RESOLVED"
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "receipt"):
        ap.add_argument(name, type=Path)
        ap.add_argument(f"--expected-{name}-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        out = decode(_pinned(args.plan, args.expected_plan_sha256),
                     _pinned(args.receipt, args.expected_receipt_sha256))
    except (ValueError, OSError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    out.update(plan_sha256=args.expected_plan_sha256, receipt_sha256=args.expected_receipt_sha256)
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
