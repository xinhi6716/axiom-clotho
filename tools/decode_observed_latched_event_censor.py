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
for each read. If the binding also freezes an elapsed origin, each non-null
flag needs its own captured aperture wholly inside the planned aperture on
that origin. A plan may additionally require a designated observed clear
latch at exactly elapsed zero. With that requirement, a missing or already
positive baseline cannot establish the start of a new latched episode.
When other timing receipts are quarantined, a separate qualified-subset
diagnostic preserves compatible observed bounds without upgrading HOLD or
assigning a primary censoring label. A qualified reversal leaves no such
bound; an unqualified mandatory origin blocks even the subset diagnostic.
The feasible event-time categories separately distinguish strictly before,
exactly at, and strictly after the horizon, and a never-occurring event.
They describe compatible worlds, not probabilities or eventual-event
predictions; no finite observed upper bound cannot rule out no event ever.
Optional one-read removal sensitivity retains the required clear-origin read
and reports which horizon categories could be added by omitting one other
qualified acquisition. It does not repair contradictory or unqualified
evidence, change the primary censoring result, or designate a bad read.
Optional secondary horizons partition the very same feasible event time
into ordered joint category patterns with exact finite support intervals,
keeping a never-event possibility separate from an unbounded finite tail.
They never multiply marginal choices
into possibilities requiring separate events. A rejected primary evidence
chain cannot furnish this diagnostic. When both opt-ins are supplied, the
combined sensitivity returns full joint patterns compatible with the intact
evidence or one eligible omission, with an actual read ID and a replayable latent event for each added
pattern. It never combines categories from different omissions. An administratively unresolved
label stays unresolved. These checks do not validate clock calibration,
latch reset, or authenticity.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .evaluate_curve_population_contrast import _id, _keys, _num, _pinned
else:
    from evaluate_curve_population_contrast import _id, _keys, _num, _pinned

MAX_READS = 4096
MAX_SECONDARY_HORIZONS = 32
HORIZON_CATEGORIES = ("BEFORE_END", "AT_END", "AFTER_END", "NO_EVENT_EVER")


def _horizon_event_possibilities(horizon, lower, upper):
    """Partition nonnegative event times and a never-event sentinel."""
    # Consistent qualified flags imply a nonempty interval; any known lower
    # endpoint is excluded while the upper endpoint, if supplied, is closed.
    could_precede = lower is None or lower < horizon
    could_follow = upper is None or upper > horizon
    could_equal = could_precede and (upper is None or upper >= horizon)
    return [label for label, possible in (
        ("BEFORE_END", could_precede),
        ("AT_END", could_equal),
        ("AFTER_END", could_follow),
        ("NO_EVENT_EVER", upper is None),
    ) if possible]


def _joint_horizon_diagnostic(horizons, status, lower=None, upper=None):
    patterns = finite = no_event = None
    if status == "JOINT_SUPPORT":
        patterns, finite = [], []
        no_event = upper is None

        def add(pattern, start, stop, start_closed, stop_closed):
            # Intersect the horizon atom with the qualified evidence
            # interval. A tie inherits the stricter of the two boundaries.
            if lower is not None and lower >= start:
                start, start_closed = lower, False
            if upper is not None and (stop is None or upper < stop):
                stop, stop_closed = upper, True
            if stop is not None and (start > stop or
                    (start == stop and not (start_closed and stop_closed))):
                return
            patterns.append(pattern)
            finite.append({"pattern": pattern, "lower_s": str(start),
                           "lower_inclusive": start_closed,
                           "upper_s": None if stop is None else str(stop),
                           "upper_inclusive": stop_closed})

        count = len(horizons)
        for i, t in enumerate(horizons):
            prefix = ["AFTER_END"]*i
            add(prefix + ["BEFORE_END"]*(count-i),
                0 if i == 0 else horizons[i-1], t, i == 0, False)
            add(prefix + ["AT_END"] + ["BEFORE_END"]*(count-i-1),
                t, t, True, True)
        add(["AFTER_END"]*count, horizons[-1], None, False, False)
        if no_event:
            patterns.append(["NO_EVENT_EVER"]*count)
    return {"status": status, "horizons_s": [str(t) for t in horizons],
            "feasible_patterns": patterns, "finite_event_atoms": finite,
            "no_event_possible": no_event}


def _removal_hold(status):
    return {"status": status, "eligible_read_count": None,
            "horizon_event_possibilities": None, "new_category_read_witnesses": {}}


def _read_deletion_candidates(apertures, flags, captured, baseline):
    positives = [rid for rid in apertures if flags.get(rid) is True]
    negatives = [rid for rid in apertures if flags.get(rid) is False]
    count = len(positives) + len(negatives) - 1  # required clear baseline

    # Strictly disjoint ordered windows make only the earliest positive
    # and latest negative influential. Deleting any other read leaves
    # exactly the original interval. The clear origin is never deleted.
    latest = negatives[-1]
    earliest = positives[0] if positives else None
    nominal_lower = captured[latest][0]
    nominal_upper = captured[earliest][1] if earliest is not None else None
    candidates = {}
    if earliest is not None:
        candidates[earliest] = (nominal_lower,
                                captured[positives[1]][1] if len(positives) > 1 else None)
    if latest != baseline:
        candidates[latest] = (captured[negatives[-2]][0], nominal_upper)
    return count, [(rid, candidates[rid]) for rid in apertures if rid in candidates]


def _one_read_sensitivity(horizon, count, candidates, nominal):
    if count == 0:
        return {**_removal_hold("HOLD_NO_ELIGIBLE_READ"), "eligible_read_count": 0}
    witnesses = {}
    for rid, bounds in candidates:
        for label in _horizon_event_possibilities(horizon, *bounds):
            if label not in nominal:
                witnesses.setdefault(label, rid)
    return {"status": "WIDENED" if witnesses else "STABLE",
            "eligible_read_count": count,
            "horizon_event_possibilities": [
                label for label in HORIZON_CATEGORIES if label in nominal or label in witnesses],
            "new_category_read_witnesses": witnesses}


def _latent_event_witness(horizons, pattern, bounds):
    """Choose an exact time in a feasible atom, or the distinct never sentinel."""
    lower, upper = bounds
    after = pattern.count("AFTER_END")
    if pattern[0] == "NO_EVENT_EVER":
        return {"event_kind": "NO_EVENT_EVER", "event_time_s": None}
    if after < len(horizons) and pattern[after] == "AT_END":
        t = horizons[after]
    else:
        if after:
            previous = horizons[after-1]
            lower = previous if lower is None else max(lower, previous)
        next_horizon = horizons[after] if after < len(horizons) else None
        if lower is None:
            # Elapsed origin is included only if there is no strict lower bound.
            t = 0
        elif upper is not None and (next_horizon is None or upper < next_horizon):
            t = upper  # measured upper endpoint is inclusive
        elif next_horizon is not None:
            t = (lower + next_horizon) / 2
        else:
            t = lower + 1
    return {"event_kind": "FINITE_EVENT", "event_time_s": str(t)}


def _joint_removal(horizons, status, count=None, candidates=(), nominal=()):
    patterns = None
    added = []
    if status == "JOINT_SUPPORT":
        intact = {tuple(p) for p in nominal}
        witnessed = {}
        for rid, bounds in candidates:
            for labels in _joint_horizon_diagnostic(horizons, status, *bounds)["feasible_patterns"]:
                pattern = tuple(labels)
                if pattern not in intact:
                    witnessed.setdefault(pattern, (rid, bounds))
        # With landmarks sorted, lexicographic category rank orders finite
        # event atoms chronologically and places the never sentinel last.
        rank = {label: k for k,label in enumerate(HORIZON_CATEGORIES)}
        ordered = sorted(intact | witnessed.keys(), key=lambda seq: tuple(map(rank.__getitem__,seq)))
        patterns = [list(seq) for seq in ordered]
        added = [{"pattern": list(seq), "omitted_read_id": witnessed[seq][0],
                  **_latent_event_witness(horizons, seq, witnessed[seq][1])}
                 for seq in ordered if seq in witnessed]
        status = "WIDENED" if added else "STABLE"
    return {"status": status, "eligible_read_count": count,
            "horizons_s": [str(t) for t in horizons], "feasible_patterns": patterns,
            "newly_feasible_pattern_witnesses": added}


def decode(plan, receipt):
    """Keep all planned reads and bound the event using only observed flags."""
    bound = type(plan) is dict and "acquisition_binding" in plan
    binding_key = ("acquisition_binding",) if bound else ()
    has_baseline = type(plan) is dict and "required_clear_origin_read_id" in plan
    baseline_key = ("required_clear_origin_read_id",) if has_baseline else ()
    sensitivity = type(plan) is dict and "audit_one_qualified_read_removal" in plan
    sensitivity_key = ("audit_one_qualified_read_removal",) if sensitivity else ()
    has_secondary = type(plan) is dict and "secondary_horizons_s" in plan
    secondary_key = ("secondary_horizons_s",) if has_secondary else ()
    _keys(plan, ("arm", "administrative_end_s", "reads", *binding_key, *baseline_key,
                 *sensitivity_key, *secondary_key))
    if sensitivity and (plan["audit_one_qualified_read_removal"] is not True or not has_baseline):
        raise ValueError("one-read removal audit requires true and a required clear origin")
    _keys(receipt, ("arm", "rows", *binding_key))
    binding = None
    timed = False
    if bound:
        candidate = plan["acquisition_binding"]
        timed = type(candidate) is dict and "elapsed_origin_id" in candidate
        fields = ("program_episode_id", "capture_source_id")
        if timed:
            fields += ("elapsed_origin_id",)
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
    horizons = None
    if has_secondary:
        other = plan["secondary_horizons_s"]
        if type(other) is not list or not 1 <= len(other) <= MAX_SECONDARY_HORIZONS:
            raise ValueError("expected a nonempty bounded list of secondary horizons")
        secondary = list(map(_num, other))
        if (secondary[0] <= 0 or horizon in secondary
                or any(a >= b for a, b in zip(secondary, secondary[1:]))):
            raise ValueError("secondary horizons must be positive, strictly ordered and distinct from the primary")
        horizons = sorted([horizon, *secondary])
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

    baseline = _id(plan["required_clear_origin_read_id"]) if has_baseline else None
    if has_baseline and (not timed or apertures.get(baseline) != (0, 0)):
        raise ValueError("required clear origin read needs a frozen timed read at elapsed zero")

    rows = receipt["rows"]
    if type(rows) is not list or len(rows) > len(apertures):
        raise ValueError("unexpected read receipt roster")
    flags = {}
    captured = {}
    timing_reasons = {}
    timing_key = ("elapsed_origin_id", "captured_aperture_s") if timed else ()
    for row in rows:
        _keys(row, ("read_id", "flag", *acquisition_key, *timing_key))
        rid = _id(row["read_id"])
        flag = row["flag"]
        if rid not in apertures or rid in flags:
            raise ValueError("unknown or duplicate read receipt ID")
        if bound and _id(row["acquisition_id"]) != acquisitions[rid]:
            raise ValueError("read receipt does not match frozen acquisition ID")
        if flag is not None and type(flag) is not bool:
            raise ValueError("read flag must be boolean or null")
        if timed:
            origin = _id(row["elapsed_origin_id"])
            window = row["captured_aperture_s"]
            if window is not None:
                if type(window) is not list or len(window) != 2:
                    raise ValueError("captured aperture must contain two exact endpoints")
                low, high = map(_num, window)
                if not 0 <= low <= high:
                    raise ValueError("captured aperture endpoints must be nonnegative and ordered")
                captured[rid] = (low, high)
            if origin != binding["elapsed_origin_id"]:
                timing_reasons[rid] = "ELAPSED_ORIGIN_MISMATCH"
            elif window is None and flag is not None:
                timing_reasons[rid] = "CAPTURED_APERTURE_MISSING"
            elif window is not None and not apertures[rid][0] <= low <= high <= apertures[rid][1]:
                timing_reasons[rid] = "CAPTURED_APERTURE_OUTSIDE_FROZEN_READ"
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
        if timed:
            evidence[-1]["captured_aperture_s"] = (
                list(map(str, captured[rid])) if rid in captured else None)
            evidence[-1]["timing_issue"] = timing_reasons.get(rid)
        if rid in timing_reasons:
            continue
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
        "horizon_event_possibilities": None,
        "first_positive_read": first_positive, "last_negative_read": last_negative,
        "first_reversing_read": contradiction, "reads": evidence,
    }
    if bound:
        result["acquisition_binding"] = dict(binding)
    if has_baseline:
        result["required_clear_origin_read_id"] = baseline
        if baseline in timing_reasons or flags.get(baseline) is not False:
            if baseline in timing_reasons:
                result["reason"] = "CLEAR_ORIGIN_TIMING_NOT_ESTABLISHED"
            elif flags.get(baseline) is True:
                result["reason"] = "ALREADY_LATCHED_AT_ORIGIN"
            else:
                result["reason"] = "CLEAR_ORIGIN_NOT_OBSERVED"
            if sensitivity:
                result["one_qualified_read_removal_diagnostic"] = _removal_hold(
                    "HOLD_UNQUALIFIED_BASELINE")
            if has_secondary:
                result["joint_horizon_event_diagnostic"] = _joint_horizon_diagnostic(
                    horizons, "HOLD_UNQUALIFIED_BASELINE")
                if sensitivity:
                    result["joint_horizon_one_qualified_read_removal_diagnostic"] = _joint_removal(
                        horizons, "HOLD_UNQUALIFIED_BASELINE")
            return result
    if timing_reasons:
        result["reason"] = "FROZEN_ELAPSED_TIMING_NOT_ESTABLISHED"
        # All names used here were selected above *after* filtering by timing
        # and the mandatory-origin gate. Do not expose a bracket if those
        # same qualified reads already contradict a monotone latch.
        subset = {
            "status": ("CONTRADICTION" if contradiction is not None else
                       "OBSERVED_BOUNDS" if last_negative or first_positive else
                       "NO_QUALIFIED_OBSERVED_FLAGS"),
            "quarantined_read_ids": [rid for rid in apertures if rid in timing_reasons],
            "lower_exclusive_s": None,
            "upper_inclusive_s": None,
            "horizon_event_possibilities": None,
        }
        if contradiction is None:
            lower = captured[last_negative][0] if last_negative is not None else None
            upper = captured[first_positive][1] if first_positive is not None else None
            if lower is not None:
                subset["lower_exclusive_s"] = str(lower)
            if upper is not None:
                subset["upper_inclusive_s"] = str(upper)
            subset["horizon_event_possibilities"] = _horizon_event_possibilities(
                horizon, lower, upper)
        result["qualified_subset_diagnostic"] = subset
        if sensitivity:
            result["one_qualified_read_removal_diagnostic"] = _removal_hold(
                "HOLD_UNQUALIFIED_TIMING")
        if has_secondary:
            result["joint_horizon_event_diagnostic"] = _joint_horizon_diagnostic(
                horizons, "HOLD_UNQUALIFIED_TIMING")
            if sensitivity:
                result["joint_horizon_one_qualified_read_removal_diagnostic"] = _joint_removal(
                    horizons, "HOLD_UNQUALIFIED_TIMING")
        return result
    if contradiction is not None:
        result.update(state="CONTRADICTION", reason="POSITIVE_FOLLOWED_BY_NEGATIVE")
        if sensitivity:
            result["one_qualified_read_removal_diagnostic"] = _removal_hold(
                "HOLD_CONTRADICTION")
        if has_secondary:
            result["joint_horizon_event_diagnostic"] = _joint_horizon_diagnostic(
                horizons, "HOLD_CONTRADICTION")
            if sensitivity:
                result["joint_horizon_one_qualified_read_removal_diagnostic"] = _joint_removal(
                    horizons, "HOLD_CONTRADICTION")
        return result

    used_apertures = captured if timed else apertures
    lower = used_apertures[last_negative][0] if last_negative is not None else None
    upper = used_apertures[first_positive][1] if first_positive is not None else None
    result["horizon_event_possibilities"] = _horizon_event_possibilities(horizon, lower, upper)
    if sensitivity:
        eligible, candidates = _read_deletion_candidates(apertures, flags, captured, baseline)
        result["one_qualified_read_removal_diagnostic"] = _one_read_sensitivity(
            horizon, eligible, candidates, result["horizon_event_possibilities"])
    if has_secondary:
        joint = _joint_horizon_diagnostic(horizons, "JOINT_SUPPORT", lower, upper)
        result["joint_horizon_event_diagnostic"] = joint
        if sensitivity:
            result["joint_horizon_one_qualified_read_removal_diagnostic"] = _joint_removal(
                horizons, "JOINT_SUPPORT" if eligible else "HOLD_NO_ELIGIBLE_READ",
                eligible, candidates, joint["feasible_patterns"])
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
