#!/usr/bin/env python3
"""Offline exact compatibility check for one EasyEXPERT LINEAR timing receipt.

Optional attested_nominal_slots is a one-based, independently supplied
nominal time-grid index per visible point, not the sequential export index
or the instrument sample count. Equality proves receipt agreement only:
this tool does not authenticate the attestation or calibrate the clock.
"""
import argparse
from fractions import Fraction
import json
from math import ceil, floor
from pathlib import Path
import re
import sys


def seconds(value):
    if not isinstance(value, str) or len(value) > 80 or not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value):
        raise ValueError("times must be exact decimal strings in seconds")
    return Fraction(value)


def classic_b1500_setup(settings, hold, interval, visible, completion):
    keys = {"measurement_channels", "configured_samples", "all_high_speed_adc", "uses_spgu"}
    if not isinstance(settings, dict) or set(settings) != keys:
        raise ValueError("invalid classic_b1500_setup fields")
    channels, configured = settings["measurement_channels"], settings["configured_samples"]
    adc, spgu = settings["all_high_speed_adc"], settings["uses_spgu"]
    if (type(channels) is not int or not 1 <= channels <= 100001
            or type(configured) is not int or not 1 <= configured <= 100001
            or type(adc) is not bool or type(spgu) is not bool):
        raise ValueError("invalid classic B1500 settings values")
    fast = interval < Fraction(1, 500)
    cap = 100001 // channels
    issues = []
    if fast:
        min_interval = Fraction(100 + 20 * (channels - 1), 1_000_000)
        if interval < min_interval:
            issues.append("FAST_INTERVAL_BELOW_CHANNEL_MINIMUM")
        if interval % Fraction(1, 100000):
            issues.append("FAST_INTERVAL_OFF_GRID")
        if not adc:
            issues.append("FAST_REQUIRES_HIGH_SPEED_ADC")
        if spgu:
            issues.append("FAST_DISALLOWS_SPGU")
    elif interval > Fraction("65.535") or interval % Fraction("0.001"):
        issues.append("STANDARD_INTERVAL_OUTSIDE_GRID")
    if hold < 0:
        if (not fast or not Fraction("-0.09") <= hold <= Fraction("-0.0001")
                or hold % Fraction("0.0001")):
            issues.append("NEGATIVE_HOLD_OUTSIDE_FAST_GRID")
    elif hold > Fraction("655.35") or hold % Fraction("0.01"):
        issues.append("NONNEGATIVE_HOLD_OUTSIDE_GRID")
    if configured > cap:
        issues.append("CONFIGURED_COUNT_EXCEEDS_CHANNEL_CAP")
    if visible > configured:
        issues.append("VISIBLE_COUNT_EXCEEDS_CONFIGURED")
    if completion is not None and configured != completion["configured_samples"]:
        issues.append("SETUP_AND_COMPLETION_COUNT_DISAGREE")
    return {"status": "SETUP_INCOMPATIBLE" if issues else "DECLARED_SETUP_COMPATIBLE",
            "regime": "FAST" if fast else "STANDARD", "max_samples_per_channel": cap, "issues": issues}


def aperture_bounds(spec, field):
    pair = spec[field]
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError(f"{field} requires two exact bounds")
    lo, hi = map(seconds, pair)
    if lo > hi:
        raise ValueError(f"{field} bounds are reversed")
    return lo, hi


def aperture_spec(spec):
    keys = {"time_basis", "window_s", "start_error_s", "integration_width_s"}
    if not isinstance(spec, dict) or set(spec) != keys or spec["time_basis"] != "CAPTURE_NATIVE":
        raise ValueError("aperture_gate requires the capture-native time basis")

    window, error, width = (aperture_bounds(spec, k)
                            for k in ("window_s", "start_error_s", "integration_width_s"))
    if width[0] <= 0:
        raise ValueError("integration_width_s must be positive")
    return window, error, width


def aperture_class(t, spec):
    (lower, upper), (minus, plus), (width_min, width_max) = spec
    earliest, latest = t + minus, t + plus
    if earliest >= lower and latest + width_max <= upper:
        return "GUARANTEED_FULL"
    if max(earliest, lower) <= min(latest, upper - width_min):
        return "POSSIBLE_NOT_GUARANTEED"
    return "IMPOSSIBLE_FULL"


def new_aperture_counts():
    return {"counts": dict.fromkeys(("GUARANTEED_FULL", "POSSIBLE_NOT_GUARANTEED", "IMPOSSIBLE_FULL"), 0),
            "first_not_guaranteed_index": None}


def record_aperture(report, t, i, spec):
    label = aperture_class(t, spec)
    report["counts"][label] += 1
    if label != "GUARANTEED_FULL" and report["first_not_guaranteed_index"] is None:
        report["first_not_guaranteed_index"] = i


def common_aperture_bounds(rectangles):
    """Exact min/max duration common to all independent uncertainty rectangles."""
    starts_and_widths = list(rectangles)
    # For the same channel, the start cancels; do not extremize it twice.
    pair_min = min(l_i + m_i - u_j if i != j else m_i
                   for i, ((l_i, _), (m_i, _)) in enumerate(starts_and_widths)
                   for j, ((_, u_j), _) in enumerate(starts_and_widths))
    latest_required_start = max(l for (l, _), _ in starts_and_widths)
    earliest_possible_end = min(u + M for (_, u), (_, M) in starts_and_widths)
    # A common segment cannot be longer than any channel's own maximum width.
    best = min(min(M for _, (_, M) in starts_and_widths),
               earliest_possible_end - latest_required_start)
    return max(Fraction(0), pair_min), max(Fraction(0), best)


def channel_aperture_spec(spec, n_points):
    keys = {"time_basis", "window_s", "reference_channel", "reference_start_error_s",
            "required_channels", "channel_evidence"}
    if (not isinstance(spec, dict) or not keys <= spec.keys() <= keys | {"minimum_common_aperture_s"}
            or spec["time_basis"] != "CAPTURE_NATIVE"):
        raise ValueError("channel_aperture_gate requires the capture-native time basis")
    roster = spec["required_channels"]
    ref = spec["reference_channel"]
    if (not isinstance(roster, list) or not 1 <= len(roster) <= 64
            or any(not isinstance(k, str) or not k.strip() or len(k) > 80 for k in roster)
            or len(set(roster)) != len(roster) or ref not in roster):
        raise ValueError("invalid required channel roster or reference channel")
    if n_points * len(roster) > 1_000_000:
        raise ValueError("channel aperture roster is too large")
    evidence = spec["channel_evidence"]
    if not isinstance(evidence, dict) or not evidence.keys() <= set(roster):
        raise ValueError("channel evidence must name only required channels")
    window = aperture_bounds(spec, "window_s")
    a, b = aperture_bounds(spec, "reference_start_error_s")
    by_channel = {}
    summary = {}
    rectangles = {}
    requested = spec.get("minimum_common_aperture_s")
    minimum = None
    if "minimum_common_aperture_s" in spec:
        minimum = seconds(requested)
        if minimum <= 0 or len(roster) < 2:
            raise ValueError("common aperture requires a positive duration and at least two channels")
    for name in roster:
        if name not in evidence:
            summary[name] = {"status": "MISSING_CHANNEL_EVIDENCE"}
            continue
        row = evidence[name]
        if not isinstance(row, dict) or set(row) != {"relative_start_s", "integration_width_s"}:
            raise ValueError("invalid channel evidence fields")
        lo, hi = aperture_bounds(row, "relative_start_s")
        width = aperture_bounds(row, "integration_width_s")
        if width[0] <= 0 or (name == ref and (lo or hi)):
            raise ValueError("reference lag must be zero and channel integration widths positive")
        rectangles[name] = ((lo, hi), width)
        by_channel[name] = (window, (a+lo, b+hi), width)
        summary[name] = new_aperture_counts()
    overlap = None
    if minimum is not None:
        overlap = {"required_s": str(minimum), "minimum_s": None, "maximum_s": None,
                   "status": "MISSING_CHANNEL_EVIDENCE"}
        if len(rectangles) == len(roster):
            lower, upper = common_aperture_bounds(rectangles.values())
            overlap.update(minimum_s=str(lower), maximum_s=str(upper),
                           status="GUARANTEED" if lower >= minimum else
                           "POSSIBLE_NOT_GUARANTEED" if upper >= minimum else "IMPOSSIBLE")
    return ref, by_channel, summary, overlap


def audit(receipt):
    required = {"mode", "hold_s", "interval_s", "integration_delay_s", "points"}
    if not isinstance(receipt, dict) or not required <= receipt.keys() <= required | {"completion", "classic_b1500_setup", "aperture_gate", "channel_aperture_gate", "attested_nominal_slots"}:
        raise ValueError("invalid receipt fields")
    if receipt["mode"] != "LINEAR":
        raise ValueError("only the LINEAR timestamp formula is supported")
    hold, interval = map(seconds, (receipt["hold_s"], receipt["interval_s"]))
    if interval <= 0:
        raise ValueError("interval_s must be positive")
    lag = receipt["integration_delay_s"]
    if not isinstance(lag, list) or len(lag) != 2:
        raise ValueError("integration_delay_s must be a two-element list")
    lag_low, lag_high = map(seconds, lag)
    if not 0 <= lag_low <= lag_high:
        raise ValueError("invalid integration-delay bounds")
    points = receipt["points"]
    if not isinstance(points, list) or not 1 <= len(points) <= 100001:
        raise ValueError("invalid capture extent")
    slots = slot_check = None
    if "attested_nominal_slots" in receipt:
        slots = receipt["attested_nominal_slots"]
        if (not isinstance(slots, list) or len(slots) != len(points)
                or any(type(k) is not int or not 1 <= k <= (1 << 63) - 1 for k in slots)
                or any(a >= b for a, b in zip(slots, slots[1:]))):
            raise ValueError("attested_nominal_slots requires one strictly increasing positive integer per point")
        slot_check = {"status": "ATTESTED_SLOTS_COMPATIBLE", "points": len(slots),
                      "first_mismatch": None}
    completion = None
    if "completion" in receipt:
        c = receipt["completion"]
        if not isinstance(c, dict) or set(c) != {"configured_samples", "attested_acquired_samples", "termination"}:
            raise ValueError("invalid completion fields")
        configured, acquired = c["configured_samples"], c["attested_acquired_samples"]
        termination = c["termination"]
        if (type(configured) is not int or type(acquired) is not int
                or not 1 <= configured <= 100001 or not 1 <= acquired <= 100001
                or termination not in ("SAMPLE_LIMIT", "LINEAR_TIME_LIMIT", "EARLY_OR_UNKNOWN")):
            raise ValueError("invalid completion receipt")
        # Keysight's elapsed measurement-time cap applies strictly below 2 ms.
        # It is not the exported timestamp of the last integration start.
        short_interval = interval < Fraction(1, 500)
        completion = {
            **c,
            "visible_samples": len(points),
            "linear_time_limit_applicable": short_interval,
            "linear_time_limit_s": str(interval * configured) if short_interval else None,
            "issues": [],
        }
        if acquired > configured:
            completion["issues"].append("ACQUIRED_EXCEEDS_CONFIGURED")
        if len(points) != acquired:
            completion["issues"].append("VISIBLE_COUNT_MISMATCH")
        if termination == "SAMPLE_LIMIT" and acquired != configured:
            completion["issues"].append("SAMPLE_LIMIT_COUNT_MISMATCH")
        count_mismatch = bool(completion["issues"])
        if termination == "LINEAR_TIME_LIMIT" and not short_interval:
            completion["issues"].append("LINEAR_TIME_LIMIT_NOT_APPLICABLE")
        completion["status"] = ("COUNT_MISMATCH" if count_mismatch else
                                "TERMINATION_INCOMPATIBLE" if completion["issues"] else
                                "MATCHES_CONFIGURED_COUNT" if acquired == configured else
                                "MATCHES_ATTESTED_SHORT_COUNT")

    setup = (classic_b1500_setup(receipt["classic_b1500_setup"], hold, interval, len(points), completion)
             if "classic_b1500_setup" in receipt else None)

    if "aperture_gate" in receipt and "channel_aperture_gate" in receipt:
        raise ValueError("select either single-reference or multi-channel aperture gate")
    spec = aperture_spec(receipt["aperture_gate"]) if "aperture_gate" in receipt else None
    aperture = ({"time_basis": "CAPTURE_NATIVE", **new_aperture_counts()}
                if spec is not None else None)
    channel_specs = (channel_aperture_spec(receipt["channel_aperture_gate"], len(points))
                     if "channel_aperture_gate" in receipt else None)

    def result(status, **fields):
        if slot_check is not None:
            fields["attested_nominal_slot_check"] = slot_check
            if slot_check["first_mismatch"] is not None:
                status = "INCOMPATIBLE"
        if aperture is not None:
            fields["aperture_gate"] = aperture
            if aperture["first_not_guaranteed_index"] is not None:
                status = "INCOMPATIBLE"
        if channel_specs is not None:
            ref, _, summaries, overlap = channel_specs
            for v in summaries.values():
                if "status" not in v:
                    v["status"] = ("GUARANTEED_FULL" if v["first_not_guaranteed_index"] is None
                                   else "NOT_ALL_GUARANTEED")
            mismatch = setup is not None and (
                receipt["classic_b1500_setup"]["measurement_channels"] != len(summaries))
            issues = ["SETUP_AND_CHANNEL_ROSTER_COUNT_DISAGREE"] if mismatch else []
            fields["channel_aperture_gate"] = {"time_basis": "CAPTURE_NATIVE",
                                               "reference_channel": ref, "channels": summaries,
                                               "issues": issues}
            if overlap is not None:
                fields["channel_aperture_gate"]["common_aperture"] = overlap
                if overlap["status"] != "GUARANTEED":
                    status = "INCOMPATIBLE"
            if issues or any(v["status"] != "GUARANTEED_FULL" for v in summaries.values()):
                status = "INCOMPATIBLE"
        if setup is not None:
            fields["classic_b1500_setup"] = setup
            if setup["issues"]:
                status = "INCOMPATIBLE"
        if completion is not None:
            fields["completion"] = completion
            if completion["issues"]:
                status = "INCOMPATIBLE"
        return {"status": status, **fields}

    gates = []
    previous_time = None
    for i, item in enumerate(points, 1):
        if not isinstance(item, dict) or set(item) != {"index", "time_s"} or type(item["index"]) is not int or item["index"] != i:
            raise ValueError("indices must be contiguous and start at 1")
        t = seconds(item["time_s"])
        if previous_time is not None and t <= previous_time:
            raise ValueError("returned timestamps must be strictly increasing")
        previous_time = t
        if spec is not None:
            record_aperture(aperture, t, i, spec)
        if channel_specs is not None:
            _, specs, summaries, _ = channel_specs
            for name, rule in specs.items():
                record_aperture(summaries[name], t, i, rule)
        excess = t - hold - interval * (i - 1)
        lower = max(0, ceil((excess - lag_high) / interval))
        upper = floor((excess - lag_low) / interval)
        if slots is not None:
            attested = slots[i - 1]
            hidden = attested - i
            if not lower <= hidden <= upper and slot_check["first_mismatch"] is None:
                slot_check.update(
                    status="ATTESTED_SLOT_TIMING_MISMATCH",
                    first_mismatch={"point_index": i, "attested_nominal_slot": attested,
                                    "implied_integration_delay_s": str(
                                        t - hold - interval * (attested - 1))},
                )
            lower, upper = max(lower, hidden), min(upper, hidden)
        gates.append((lower, upper))
    # Tighten both directions under one nondecreasing hidden-slot path.
    mins, maxes = [], []
    low = 0
    for lo, hi in gates:
        low = max(low, lo)
        mins.append(low)
        if low > hi:
            return result("INCOMPATIBLE", first_incompatible_index=len(mins),
                          required_min_slots=low, allowed_max_slots=hi)
    high = gates[-1][1]
    for _, hi in reversed(gates):
        high = min(high, hi)
        maxes.append(high)
    maxes.reverse()
    return result("MODEL_COMPATIBLE", points=len(gates),
                  unique_hidden_slot_path=mins == maxes,
                  hidden_slot_ranges=[[low, high] for low, high in zip(mins, maxes)],
                  hidden_slots_between_first_and_last=[max(0, mins[-1] - maxes[0]),
                                                       maxes[-1] - mins[0] if len(gates) > 1 else 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        with args.receipt.open("rb") as handle:
            raw = handle.read(12_000_001)
        if len(raw) > 12_000_000:
            raise ValueError("oversized receipt")
        result = audit(json.loads(raw))
    except (ValueError, RecursionError, OSError) as error:
        print(f"invalid receipt: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "INCOMPATIBLE")


if __name__ == "__main__":
    raise SystemExit(main())
