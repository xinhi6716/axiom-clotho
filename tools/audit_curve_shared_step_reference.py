#!/usr/bin/env python3
"""Bound paired MAE when exactly one common abrupt step has unknown voltage.

A and B are frozen complete PWL predictions on one fixed voltage window.
The reference is a constant before level followed by a constant after level,
with the same uncertain step voltage for both arms. The location bracket,
levels, and window must be supplied from independent evidence. No estimate of
the underlying curve, smooth-reference assumption, or probabilistic coverage
is inferred from the input. Endpoints of the step bracket include limits.
"""
from bisect import bisect_right
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

if __package__:
    from .evaluate_masked_curve_integral import exact, unique_fields
    from .audit_trace_split_digests import read_bounded
    from .audit_wafer_paired_randomization import _enforce_budget
else:
    from evaluate_masked_curve_integral import exact, unique_fields
    from audit_trace_split_digests import read_bounded
    from audit_wafer_paired_randomization import _enforce_budget

LIMIT = 4096
FIELDS = {"voltage_window", "transition_interval", "before_a", "after_a", "candidate", "baseline"}


def bounds(raw, label):
    if type(raw) is not list or len(raw) != 2:
        raise ValueError(f"{label} must have two exact endpoints")
    a, b = map(exact, raw)
    if a > b:
        raise ValueError(f"reversed {label}")
    return a, b


def curve(raw, window):
    if type(raw) is not list or not 2 <= len(raw) <= LIMIT:
        raise ValueError("prediction must be a bounded complete PWL trace")
    if any(type(p) is not list or len(p) != 2 for p in raw):
        raise ValueError("expected exact [voltage,current] pairs")
    x, y = map(tuple, zip(*(tuple(map(exact, p)) for p in raw)))
    if (x[0], x[-1]) != window or any(a >= b for a, b in zip(x, x[1:])):
        raise ValueError("predictions must span the same complete ascending voltage window")
    return x, y


def value(c, u):
    x, y = c
    if u == x[-1]:
        return y[-1]
    i = bisect_right(x, u) - 1
    return _enforce_budget(y[i] + (y[i+1] - y[i]) * (u - x[i]) / (x[i+1] - x[i]))


def evaluate(payload):
    if type(payload) is not dict or payload.keys() != FIELDS:
        raise ValueError("unexpected step-reference specification")
    window = start, end = bounds(payload["voltage_window"], "voltage_window")
    low, high = bounds(payload["transition_interval"], "transition_interval")
    width = _enforce_budget(end - start)
    if not width or not start <= low <= high <= end:
        raise ValueError("step bracket must lie inside a nonzero common voltage window")
    pre, post = exact(payload["before_a"]), exact(payload["after_a"])
    if pre == post:
        raise ValueError("step levels must differ")
    a, b = (curve(payload[k], window) for k in ("candidate", "baseline"))
    cuts = {low, high}
    for x, y in (a, b):
        cuts.update(x)
        for x0, x1, y0, y1 in zip(x, x[1:], y, y[1:]):
            for level in (pre, post):
                if min(y0, y1) < level < max(y0, y1):
                    cuts.add(_enforce_budget(x0 + (x1 - x0) * (level - y0) / (y1 - y0)))
    cuts = sorted(cuts)
    va = [value(a, u) for u in cuts]
    vb = [value(b, u) for u in cuts]

    def integrand(aa, bb, level):
        return _enforce_budget(abs(aa - level) - abs(bb - level))

    # At theta=start the reference is the after level throughout.
    dpost = [integrand(aa, bb, post) for aa, bb in zip(va, vb)]
    deriv = [_enforce_budget(integrand(aa, bb, pre) - p)
             for aa, bb, p in zip(va, vb, dpost)]
    widths = [_enforce_budget(r - l) for l, r in zip(cuts, cuts[1:])]
    total = F(0)
    for p, q, h in zip(dpost, dpost[1:], widths):
        total = _enforce_budget(total + h * (p + q) / 2)
    points = []
    for l, r, dl, dr, h in zip(cuts, cuts[1:], deriv, deriv[1:], widths):
        if low <= l <= high:
            points.append((total, l))
        if low <= l < r <= high and dl * dr < 0:
            u = _enforce_budget(-h * dl / (dr - dl))
            points.append((_enforce_budget(total + u * dl / 2), _enforce_budget(l + u)))
        total = _enforce_budget(total + h * (dl + dr) / 2)
    if high == end:
        points.append((total, end))
    min_integral, min_at = min(points)
    max_integral, max_at = min(points, key=lambda p: (-p[0], p[1]))
    lo, hi = _enforce_budget(min_integral / width), _enforce_budget(max_integral / width)
    state = ("CANDIDATE_ROBUST" if hi < 0 else "BASELINE_ROBUST" if lo > 0 else
             "TIE" if lo == hi == 0 else "UNRESOLVED")
    return {"scope": "FIXED_WINDOW_SINGLE_SHARED_ABRUPT_STEP_SENSITIVITY_ONLY",
            "status": state, "candidate_minus_baseline_mae_bounds_a": [str(lo), str(hi)],
            "minimum_at_v": str(min_at), "maximum_at_v": str(max_at),
            "common_voltage_width_v": str(width)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", type=Path)
    ap.add_argument("--expected-spec-sha256", required=True)
    args = ap.parse_args(argv)
    try:
        from hashlib import sha256
        raw = read_bounded(args.spec)
        digest = sha256(raw).hexdigest()
        if digest != args.expected_spec_sha256:
            raise ValueError("step specification SHA-256 mismatch")
        report = evaluate(json.loads(raw, object_pairs_hook=unique_fields))
        report["spec_sha256"] = digest
    except (ValueError, OSError, RecursionError) as exc:
        ap.exit(2, f"{ap.prog}: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
