#!/usr/bin/env python3
"""Compare explicit equal-weight discrete aperture samples to a PWL boxcar.

Reference knots are already in the declared common time coordinate (seconds)
and trace units. Offsets are measured from the beginning of the half-open
aperture, while the nominal tag is a separate point, not a sample assumption.
The full aperture must lie inside supported reference interpolation. These
are three summaries of the declared PWL path, not a firmware inference,
clock calibration, physical peak, or metrological uncertainty statement.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import arm, budget, number
    from .audit_wgfmu_boxcar_terminal_mean import _fragment
    from .predict_curve_from_saved_ridge import pinned
else:
    from audit_paired_current_dwell import arm, budget, number
    from audit_wgfmu_boxcar_terminal_mean import _fragment
    from predict_curve_from_saved_ridge import pinned

SCOPE = "EXACT_PWL_DISCRETE_EQUAL_WEIGHT_AND_CONTINUOUS_BOXCAR_NOT_FIRMWARE"
UNITS = ("V", "A")


def audit(reference, plan):
    if type(reference) is not dict or set(reference) != {"unit", "samples"}:
        raise ValueError("reference needs unit and [time_s,value] samples")
    if type(plan) is not dict or set(plan) != {
        "aperture_s", "sample_offsets_s", "nominal_tag_s", "max_adjacent_gap_s",
    }:
        raise ValueError("unexpected discrete aperture plan fields")
    if reference["unit"] not in UNITS:
        raise ValueError("reference unit must be V or A")
    aperture = plan["aperture_s"]
    if type(aperture) is not list or len(aperture) != 2:
        raise ValueError("aperture needs two endpoints")
    lo, hi = map(number, aperture)
    if lo >= hi:
        raise ValueError("aperture must have positive width")
    raw = plan["sample_offsets_s"]
    if type(raw) is not list or not 1 <= len(raw) <= 1024:
        raise ValueError("expected 1 to 1024 sample offsets")
    offsets = list(map(number, raw))
    width = hi - lo
    if offsets[0] < 0 or offsets[-1] >= width or any(
        a >= b for a, b in zip(offsets, offsets[1:])
    ):
        raise ValueError("sample offsets must strictly increase inside the half-open aperture")
    tag = number(plan["nominal_tag_s"])
    if not lo <= tag <= hi:
        raise ValueError("nominal tag must lie in the closed aperture")
    full = _fragment(arm({"samples": reference["samples"],
                          "max_adjacent_gap_s": plan["max_adjacent_gap_s"]}), lo, hi)
    base = {"scope": SCOPE, "unit": reference["unit"], "sample_count": len(offsets)}
    if full is None:
        return {**base, "status": "HOLD", "reason": "INCOMPLETE_REFERENCE_APERTURE_SUPPORT"}
    times = [lo + o for o in offsets]
    total = Fraction(0)
    for t in times:
        total += full.value(t)
        budget(total)
    discrete = total / len(times)
    continuous = (full.integral_to(hi) - full.integral_to(lo)) / width
    tag_value = full.value(tag)
    epoch_total = Fraction(0)
    for offset in offsets:
        epoch_total += offset
        budget(epoch_total)
    centroid = lo + epoch_total / len(times)
    d_c, d_t = discrete - continuous, discrete - tag_value
    budget(discrete, continuous, tag_value, centroid, centroid - tag, d_c, d_t)
    return {**base, "status": "COMPARED", "nominal_tag_s": str(tag),
            "discrete_sample_time_mean_s": str(centroid),
            "sample_time_mean_minus_tag_s": str(centroid - tag),
            "discrete_mean": str(discrete), "continuous_mean": str(continuous),
            "nominal_tag_value": str(tag_value),
            "discrete_minus_continuous": str(d_c),
            "discrete_minus_tag_value": str(d_t)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "plan"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    a = parser.parse_args(argv)
    try:
        result = audit(pinned(a.reference, a.expected_reference_sha256),
                       pinned(a.plan, a.expected_plan_sha256))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.exit(2, f"discrete sample aperture audit unavailable: {exc}\n")
    print(json.dumps({**result, "reference_sha256": a.expected_reference_sha256,
                      "plan_sha256": a.expected_plan_sha256}, sort_keys=True))
    return 0 if result["status"] == "COMPARED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
