#!/usr/bin/env python3
"""Screen one frozen signed RRAM read point against a joint operating specification.

Window is LRS minus HRS passive current, ratio is tested by multiplication
(not by dividing by a possibly zero HRS current), and read power is voltage
magnitude times passive LRS current. Bounds treat the two currents as a
Cartesian box at exactly the supplied terminal voltage. The result is not a
claim about a waveform, read disturb, or a guarantee that any box point is
physically attainable when branch errors are correlated.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from .audit_trace_split_digests import read_bounded
else:
    from audit_paired_current_dwell import unique_fields
    from audit_trace_split_digests import read_bounded

EXACT = re.compile(r"-?[0-9]{1,192}(?:/[1-9][0-9]{0,191}|\.[0-9]{1,48})?")
PIN = re.compile(r"[0-9a-f]{64}")
FIELDS = {"voltage_v", "lrs_interval_a", "hrs_interval_a", "min_window_a",
          "min_ratio", "max_lrs_power_w"}


def number(value):
    if type(value) is int and abs(value).bit_length() <= 128:
        return Fraction(value)
    if type(value) is str and len(value) <= 386 and EXACT.fullmatch(value):
        return Fraction(value)
    raise ValueError("expected bounded exact rational")


def interval(value, polarity):
    if value is None:
        return None
    if type(value) is not list or len(value) != 2:
        raise ValueError("current interval must contain two signed endpoints")
    lo, hi = map(number, value)
    if lo > hi:
        raise ValueError("reversed signed current interval")
    return (lo, hi) if polarity > 0 else (-hi, -lo)


def evaluate(spec):
    if type(spec) is not dict or spec.keys() != FIELDS:
        raise ValueError("unexpected read specification fields")
    v, window, ratio, power = (number(spec[key]) for key in (
        "voltage_v", "min_window_a", "min_ratio", "max_lrs_power_w"))
    if v == 0 or window <= 0 or ratio < 1 or power < 0:
        raise ValueError("invalid voltage or operating requirement")
    lrs = interval(spec["lrs_interval_a"], v)
    hrs = interval(spec["hrs_interval_a"], v)
    result = {
        "scope": "FIXED_TERMINAL_VOLTAGE_CARTESIAN_CURRENT_BOX",
        "status": "HOLD", "reason": None, "voltage_v": str(v),
        "joint_feasible_lrs_range_a": None, "feasible_witness": None,
        "minimum_window_a": None, "minimum_ratio_margin_a": None,
        "maximum_lrs_power_w": None,
    }
    if lrs is None or hrs is None:
        result["reason"] = "MISSING_CURRENT_SUPPORT"
        return result
    l0, l1 = lrs
    h0, h1 = hrs
    if min(l0, h0) < 0:
        result["reason"] = "CURRENT_SUPPORT_NOT_PASSIVE_AT_READ_POLARITY"
        return result
    voltage = abs(v)
    worst_window = l0 - h1
    worst_ratio_margin = l0 - ratio * h1
    worst_power = voltage * l1
    result.update(minimum_window_a=str(worst_window),
                  minimum_ratio_margin_a=str(worst_ratio_margin),
                  maximum_lrs_power_w=str(worst_power))
    # Feasible HRS choices are monotone: the smallest HRS satisfies every
    # read requirement for any feasible LRS. One upper limit acts on LRS.
    feasible_lo = max(l0, h0 + window, ratio * h0)
    feasible_hi = min(l1, power / voltage)
    if feasible_lo > feasible_hi:
        result.update(status="IMPOSSIBLE", reason="NO_SHARED_OPERATING_POINT")
        return result
    result["status"] = ("GUARANTEED" if worst_window >= window and worst_ratio_margin >= 0
                        and worst_power <= power else "POSSIBLE")
    result["joint_feasible_lrs_range_a"] = [str(feasible_lo), str(feasible_hi)]
    result["feasible_witness"] = {"lrs_passive_current_a": str(feasible_lo),
                                  "hrs_passive_current_a": str(h0)}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec")
    ap.add_argument("--expected-spec-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        raw = read_bounded(Path(args.spec))
        if len(raw) > 65536:
            raise ValueError("read specification exceeds byte limit")
        digest = sha256(raw).hexdigest()
        if not PIN.fullmatch(args.expected_spec_sha256) or digest != args.expected_spec_sha256:
            raise ValueError("read specification SHA-256 mismatch")
        report = evaluate(json.loads(raw, object_pairs_hook=unique_fields))
        report["spec_sha256"] = digest
    except (ValueError, OSError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
