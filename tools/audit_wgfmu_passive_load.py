#!/usr/bin/env python3
"""Check one attained WGFMU aperture against a known passive resistor.

Use enclosing intervals for drive-side voltage, return reference voltage,
signed fixture drop (excluding the known load), measured return current,
and strictly positive resistance. Voltage intervals are in volts, current
intervals/allowance in amperes, and resistance in ohms. The current sign
mapping comes from the declared channel convention; do not choose it to fit.
Inputs must refer to the same justified physical aperture and compatible
averaging. This calculation does not align events, infer settling, establish
instrument accuracy, or validate an RRAM device.

The score is V_DUT/R minus the sign-corrected measured return current; V_DUT
is drive voltage minus return voltage minus the signed fixture drop. PASS
requires the entire residual enclosure inside the closed engineering band;
FAIL requires disjointness. The intermediate case remains AMBIGUOUS.
Independent interval arithmetic gives a conservative enclosure even when
underlying quantities covary, but may be wider than physically attainable.
"""
import argparse
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import budget, number, unique_fields
else:
    from audit_paired_current_dwell import budget, number, unique_fields


MAX_BYTES = 16_384
SCOPE = "CONDITIONAL_PASSIVE_LOAD_APERTURE_RESIDUAL_ENCLOSURE"
INTERVAL_FIELDS = ("drive_v", "return_v", "path_drop_v", "resistance_ohm", "return_current_a")


def _interval(raw, field):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError(f"{field} requires [lower, upper]")
    lo, hi = map(number, raw)
    if lo > hi:
        raise ValueError(f"{field} has reversed bounds")
    return lo, hi


def _sub(a, b):
    return a[0] - b[1], a[1] - b[0]


def audit(payload):
    required = set(INTERVAL_FIELDS) | {"return_to_dut_sign", "absolute_allowance_a"}
    if type(payload) is not dict or payload.keys() != required:
        raise ValueError("expected passive-load aperture receipt")
    d, r, drop, res, ret = (_interval(payload[key], key) for key in INTERVAL_FIELDS)
    if res[0] <= 0:
        raise ValueError("resistance bounds must be strictly positive")
    sign = payload["return_to_dut_sign"]
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("return_to_dut_sign must be integer -1 or 1")
    allowance = number(payload["absolute_allowance_a"])
    if allowance < 0:
        raise ValueError("absolute allowance must be nonnegative")
    voltage = _sub(_sub(d, r), drop)
    candidates = [v / ohm for v in voltage for ohm in res]
    predicted = min(candidates), max(candidates)
    actual = ret if sign == 1 else (-ret[1], -ret[0])
    residual = _sub(predicted, actual)
    budget(*voltage, *predicted, *actual, *residual)
    low, high = residual
    if -allowance <= low and high <= allowance:
        status = "PASS"
    elif high < -allowance or low > allowance:
        status = "FAIL"
    else:
        status = "AMBIGUOUS"
    return {
        "scope": SCOPE,
        "status": status,
        "dut_voltage_v": list(map(str, voltage)),
        "predicted_current_a": list(map(str, predicted)),
        "measured_current_a": list(map(str, actual)),
        "residual_a": list(map(str, residual)),
        "absolute_allowance_a": str(allowance),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES:
            raise ValueError("receipt byte length outside allowed range")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (ValueError, OSError, RecursionError) as error:
        print(json.dumps({"status": "HOLD", "reason": str(error)}, sort_keys=True))
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
