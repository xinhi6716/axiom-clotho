"""Regression metrics with explicit row and group weighting."""

from __future__ import annotations

from contextlib import contextmanager
from numbers import Integral
from fractions import Fraction
import math

import numpy as np
import pandas as pd

from .data import validate_groups


@contextmanager
def _checked_arithmetic():
    """Fail closed rather than rank models using corrupted float64 scores."""
    try:
        with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
            yield
    except FloatingPointError as exc:
        raise ValueError(
            "Metric arithmetic overflowed, underflowed, or became invalid in float64. "
            "Rescale targets and predictions to practical units before evaluation."
        ) from exc



def _metric_vector(values):
    """Validate source values before a float64 conversion can erase errors."""
    message = (
        "Metrics require non-empty finite real numeric one-dimensional arrays "
        "without booleans, timedelta or complex values, or precision above float64. Integer "
        "values must be exactly representable in float64; rescale or explicitly "
        "convert inputs after reviewing their precision."
    )
    # np.asarray strips a masked array's mask; never score hidden observations.
    if np.ma.isMaskedArray(values):
        raise ValueError(message)
    try:
        # Preserve each scalar in Python sequences: ordinary NumPy inference
        # can already round a large integer when the sequence also has floats.
        original = np.asarray(values) if isinstance(values, (np.ndarray, pd.Series)) else np.asarray(values, dtype=object)
        if original.ndim != 1 or not len(original):
            raise ValueError(message)
        kind = original.dtype.kind
        if kind == "f":
            if original.dtype.itemsize > 8 or not np.isfinite(original).all():
                raise ValueError(message)
            return original.astype(np.float64, copy=False)
        if kind in "iu":
            converted = original.astype(np.float64)
            # Comparison to a float would itself round integers. Compare Python
            # integers instead, only for values outside the contiguous exact range.
            large = (original > 2**53) | (original < -(2**53))
            if any(int(value) != int(result) for value, result in zip(original[large], converted[large])):
                raise ValueError(message)
            return converted
        if kind != "O":
            raise ValueError(message)
        converted = np.empty(len(original), dtype=np.float64)
        for position, value in enumerate(original):
            # NumPy durations are Integral scalars, but converting them would
            # score their raw unit-dependent tick count rather than a number.
            if isinstance(value, (bool, np.bool_, np.timedelta64)):
                raise ValueError(message)
            if isinstance(value, Integral):
                result = float(value)
                if not np.isfinite(result) or int(result) != int(value):
                    raise ValueError(message)
            elif isinstance(value, (float, np.floating)):
                if isinstance(value, np.floating) and value.dtype.itemsize > 8:
                    raise ValueError(message)
                result = float(value)
                if not np.isfinite(result):
                    raise ValueError(message)
            else:
                raise ValueError(message)
            converted[position] = result
        return converted
    except (TypeError, ValueError, OverflowError):
        # Do not echo potentially private source values through conversion errors.
        raise ValueError(message) from None


def _metric_inputs(y_true, y_pred):
    y, pred = _metric_vector(y_true), _metric_vector(y_pred)
    if pred.shape != y.shape:
        raise ValueError("Metrics require matching, non-empty finite one-dimensional arrays.")
    return y, pred


def regression_metrics(y_true, y_pred) -> dict:
    """Return finite scores, or raise when float64 intermediate arithmetic fails."""
    return _regression_metrics_from_validated(*_metric_inputs(y_true, y_pred))


def _regression_metrics_from_validated(y, pred):
    """Score nonempty matching float64 vectors already checked by the caller."""
    with _checked_arithmetic():
        residual = pred - y
        # Detect genuinely undefined R² without a potentially overflowing mean
        # or a roundoff-created variance for identical floating-point targets.
        constant = bool(np.all(y == y[0]))
        # Center in coordinates relative to a representable observed value.
        # Computing the mean at a large shared offset can round away half an
        # ULP and materially corrupt SST even when all final scores are finite.
        if constant:
            total = 0.0
        else:
            anchored = y - y[0]
            total = float(np.sum((anchored - anchored.mean()) ** 2))
        mae = float(np.mean(np.abs(residual)))
        squared_residual = residual**2
        return {
            "n_rows": len(y),
            "mae": mae,
            "rmse": float(np.sqrt(np.mean(squared_residual))),
            "r2": float(1 - np.sum(squared_residual) / total) if not constant else None,
            "bias": float(np.mean(residual)),
        }


def grouped_metrics(y_true, y_pred, groups) -> tuple[dict, list[dict]]:
    """Score rows using the same exact group-identity contract as evaluation."""
    y, pred = _metric_inputs(y_true, y_pred)
    # Validate before NumPy can promote mixed numeric IDs to a lossy dtype.
    g = validate_groups(groups, len(y))
    per_group = []
    # Request positional arrays directly, avoiding a pandas Index per group.
    # Preserve encounter order and row order within each normalized group.
    for group, positions in pd.Series(np.arange(len(g))).groupby(g, sort=False).indices.items():
        idx = np.asarray(positions, dtype=int)
        score = _regression_metrics_from_validated(y[idx], pred[idx])
        per_group.append({"group": str(group), **score})
    return _add_group_aggregates(_regression_metrics_from_validated(y, pred), per_group), per_group


def _add_group_aggregates(row_metrics, per_group):
    """Add equal-group summaries in the supplied group encounter order."""
    with _checked_arithmetic():
        row_metrics.update({
            "n_groups": len(per_group),
            "group_mae": float(np.mean([row["mae"] for row in per_group])),
            "group_rmse": float(np.mean([row["rmse"] for row in per_group])),
            "worst_group_mae": float(max(row["mae"] for row in per_group)),
        })
    return row_metrics


def paired_absolute_error_difference(prediction_a, prediction_b, target):
    """Exact B-minus-A absolute-error contrast of validated binary64 inputs.

    Callers must validate conversion/precision before calling. This preserves
    differences lost by subtracting rounded errors; it cannot recover decimal
    precision lost when inputs became floats. Keep the result exact to aggregate.
    """
    a, b, y = (Fraction.from_float(float(value))
               for value in (prediction_a, prediction_b, target))
    return abs(b - y) - abs(a - y)


def contrast_float(value):
    """Round one exact contrast for display, rejecting false zero or infinity."""
    try:
        result = float(value)
    except OverflowError:
        raise ValueError("paired contrast outside supported representable range") from None
    if not math.isfinite(result) or (value != 0 and result == 0):
        raise ValueError("paired contrast outside supported representable range")
    return result


def _bounded_paired_sequence(sequence):
    return type(sequence) in (tuple, list) and 1 <= len(sequence) <= 20_000


def _paired_label(value):
    return (type(value) is str and 0 < len(value) <= 256
            and bool(value.strip()) and value == value.strip())


def _validated_paired_float(value):
    if type(value) not in (int, float):
        raise ValueError("Loss inputs and weights must be real finite numbers.")
    try:
        converted = float(value)
    except OverflowError:
        raise ValueError("Loss input or weight is outside binary64 range.") from None
    if not math.isfinite(converted) or (type(value) is int and int(converted) != value):
        raise ValueError("Loss input or weight must be representable as binary64.")
    return converted


def _exact_paired_number(value):
    return Fraction.from_float(_validated_paired_float(value))


# Every finite binary64 value is an integer multiple of this quantum.
_BINARY64_QUANTUM_EXP = 1074
_BINARY64_QUANTUM_DENOMINATOR = 1 << _BINARY64_QUANTUM_EXP


def _paired_binary64_units(value):
    numerator, denominator = _validated_paired_float(value).as_integer_ratio()
    return numerator << (_BINARY64_QUANTUM_EXP + 1 - denominator.bit_length())


def _paired_roster_id(value):
    return _paired_label(value) and not any(0xD800 <= ord(c) <= 0xDFFF for c in value)


def paired_mae_missing_bounds(rows, *, expected_roster, truth_bounds=None,
                              practical_margin=None):
    """Bound the full equal-row B-minus-A MAE on a frozen paired roster.

    Supply (row_id, target_or_none, forecast_a, forecast_b) tuples and an
    independently declared, nonempty roster of unique row IDs. Row and roster
    order are irrelevant; both forecasts are required even if truth is None.
    Numeric inputs follow the finite built-in binary64 contract. Exact means
    and endpoints are returned as Fraction values for those input numbers,
    not as rounded binary64 values. The available-case mean is None when
    no target is observed.

    Optionally supply a dict mapping missing row IDs to (lower, upper)
    closed truth limits in the same target units. None on either side
    denotes an unbounded side. Unlisted missing rows remain unrestricted.
    A bound on an observed row is rejected. A point bound does not count
    as an observation.

    Optionally declare a nonnegative practical margin in target units:
    a win is B-minus-A < -margin, harm is > margin, and the closed
    band between them is a tie. The optional per-category rate bounds
    are sharp individually under the same independent row intervals;
    not every combination of endpoints across categories is attainable.

    The B-minus-A loss difference is monotone or constant in truth, so
    evaluate it at the declared endpoints (or its constant tails). For an
    unrestricted row the range is [−|a−b|, |a−b|]. Averaging row endpoints
    is sharp under the Cartesian product of the supplied intervals; with
    extra cross-row constraints it is only an outer bound. This is not
    imputation, a confidence interval, or physical independence evidence.
    """
    if not _bounded_paired_sequence(rows):
        raise ValueError("Rows must be a nonempty bounded list or tuple.")
    if (type(expected_roster) not in (list, tuple, set, frozenset)
            or not 1 <= len(expected_roster) <= 20_000):
        raise ValueError("Expected roster must be a nonempty bounded collection of row IDs.")

    expected = set()
    for row_id in expected_roster:
        if not _paired_roster_id(row_id):
            raise ValueError("Invalid expected roster row ID.")
        if row_id in expected:
            raise ValueError("Duplicate expected roster row ID.")
        expected.add(row_id)

    bounds = {}
    if truth_bounds is not None:
        if type(truth_bounds) is not dict or len(truth_bounds) > len(expected):
            raise ValueError("Truth bounds must be a bounded dict keyed by roster row ID.")
        for row_id, limits in truth_bounds.items():
            if not _paired_roster_id(row_id) or row_id not in expected:
                raise ValueError("Truth bounds must identify only expected roster rows.")
            if type(limits) is not tuple or len(limits) != 2:
                raise ValueError("Each truth bound must be a (lower, upper) tuple.")
            lower, upper = (None if value is None else _paired_binary64_units(value)
                            for value in limits)
            if lower is not None and upper is not None and lower > upper:
                raise ValueError("Truth bound lower endpoint must not exceed its upper endpoint.")
            bounds[row_id] = lower, upper

    margin = None if practical_margin is None else _paired_binary64_units(practical_margin)
    if margin is not None and margin < 0:
        raise ValueError("Practical margin must be nonnegative.")
    categories = {}
    if margin is not None:
        categories = {key: [0, 0] for key in ("win", "tie", "harm")}

    def count_categories(lo, hi):
        categories["win"][0] += hi < -margin
        categories["win"][1] += lo < -margin
        categories["tie"][0] += lo >= -margin and hi <= margin
        categories["tie"][1] += lo <= margin and hi >= -margin
        categories["harm"][0] += lo > margin
        categories["harm"][1] += hi > margin

    ids = set()
    observed_count = 0
    # Accumulate dyadic sums in exact integer quantum units; construct only
    # the final ratios rather than repeatedly reducing row-level Fractions.
    observed_sum = unrestricted_radius = missing_lower = missing_upper = 0
    for row in rows:
        if type(row) is not tuple or len(row) != 4 or not _paired_roster_id(row[0]):
            raise ValueError("Each row must provide a row ID, target or None, and both forecasts.")
        row_id, target, pred_a, pred_b = row
        if row_id in ids:
            raise ValueError("Duplicate paired row ID.")
        if row_id not in expected:
            raise ValueError("Unexpected paired row ID outside the expected roster.")
        ids.add(row_id)
        a, b = map(_paired_binary64_units, (pred_a, pred_b))
        if target is None:
            limits = bounds.get(row_id)
            if limits is None:
                radius = abs(a - b)
                unrestricted_radius += radius
                if margin is not None:
                    count_categories(-radius, radius)
                continue
            lower, upper = limits
            left = b - a if lower is None else abs(b - lower) - abs(a - lower)
            right = a - b if upper is None else abs(b - upper) - abs(a - upper)
            lo, hi = min(left, right), max(left, right)
            missing_lower += lo
            missing_upper += hi
            if margin is not None:
                count_categories(lo, hi)
        else:
            if row_id in bounds:
                raise ValueError("Truth bounds cannot be supplied for an observed target.")
            y = _paired_binary64_units(target)
            observed_count += 1
            delta = abs(b - y) - abs(a - y)
            observed_sum += delta
            if margin is not None:
                count_categories(delta, delta)
    if ids != expected:
        raise ValueError("Incomplete expected roster: missing paired rows.")
    total = len(expected)
    def mean(units, count):
        return Fraction(units, count * _BINARY64_QUANTUM_DENOMINATOR)

    result = {
        "n_rows": total,
        "n_observed": observed_count,
        "n_missing": total - observed_count,
        "available_mae_b_minus_a": mean(observed_sum, observed_count) if observed_count else None,
        "full_mae_b_minus_a_lower": mean(observed_sum + missing_lower - unrestricted_radius, total),
        "full_mae_b_minus_a_upper": mean(observed_sum + missing_upper + unrestricted_radius, total),
    }
    if margin is not None:
        result["practical_loss_rate_bounds"] = {
            "margin": Fraction(margin, _BINARY64_QUANTUM_DENOMINATOR),
            **{key: (Fraction(lo, total), Fraction(hi, total))
               for key, (lo, hi) in categories.items()},
        }
    return result


def paired_mae_parent_bounds(rows, *, expected_roster, truth_bounds=None):
    """Bound paired B-minus-A MAE with one equal weight per declared parent.

    Supply row tuples as in paired_mae_missing_bounds and an independent
    roster of (row_id, parent_id) tuples. Every row ID must occur once in
    both inputs; membership is not inferred from scoring rows or labels.
    Bounds use the same closed or unbounded interval contract. The output
    keeps every parent, including ones with no observed targets. The equal-
    parent observed-only result is None unless every parent is represented.
    This is a descriptive sensitivity analysis, not a test of independence
    or a claim that declared parents are physically disjoint.
    """
    if not _bounded_paired_sequence(rows) or not _bounded_paired_sequence(expected_roster):
        raise ValueError("Rows and parent roster must be nonempty bounded lists or tuples.")

    parent_by_row, roster_by_parent = {}, {}
    for entry in expected_roster:
        if type(entry) is not tuple or len(entry) != 2 or not all(map(_paired_roster_id, entry)):
            raise ValueError("Parent roster entries must be (row ID, parent ID) tuples with valid IDs.")
        row_id, parent_id = entry
        if row_id in parent_by_row:
            raise ValueError("Duplicate row ID in the parent roster.")
        parent_by_row[row_id] = parent_id
        roster_by_parent.setdefault(parent_id, []).append(row_id)

    rows_by_parent, seen = {}, set()
    for row in rows:
        if type(row) is not tuple or len(row) != 4 or not _paired_roster_id(row[0]):
            raise ValueError("Each row must provide a row ID, target or None, and both forecasts.")
        row_id = row[0]
        if row_id in seen:
            raise ValueError("Duplicate paired row ID.")
        if row_id not in parent_by_row:
            raise ValueError("Unexpected paired row ID outside the parent roster.")
        seen.add(row_id)
        rows_by_parent.setdefault(parent_by_row[row_id], []).append(row)
    if len(seen) != len(parent_by_row):
        raise ValueError("Incomplete parent roster: missing paired rows.")

    bounds_by_parent = {}
    if truth_bounds is not None:
        if type(truth_bounds) is not dict or len(truth_bounds) > len(parent_by_row):
            raise ValueError("Truth bounds must be a bounded dict keyed by roster row ID.")
        for row_id, limits in truth_bounds.items():
            if not _paired_roster_id(row_id) or row_id not in parent_by_row:
                raise ValueError("Truth bounds must identify only expected roster rows.")
            bounds_by_parent.setdefault(parent_by_row[row_id], {})[row_id] = limits

    per_parent = []
    n_observed = n_with_observed = 0
    available = lower = upper = Fraction()
    for parent_id in sorted(roster_by_parent):
        score = paired_mae_missing_bounds(
            rows_by_parent[parent_id], expected_roster=roster_by_parent[parent_id],
            truth_bounds=bounds_by_parent.get(parent_id),
        )
        per_parent.append({"parent": parent_id, **score})
        lower += score["full_mae_b_minus_a_lower"]
        upper += score["full_mae_b_minus_a_upper"]
        n_observed += score["n_observed"]
        if score["n_observed"]:
            n_with_observed += 1
            available += score["available_mae_b_minus_a"]

    n_parents = len(per_parent)
    return {
        "n_rows": len(rows), "n_observed": n_observed, "n_missing": len(rows) - n_observed,
        "n_parents": n_parents, "n_parents_with_observations": n_with_observed,
        "available_equal_parent_mae_b_minus_a": available / n_parents if n_with_observed == n_parents else None,
        "full_equal_parent_mae_b_minus_a_lower": lower / n_parents,
        "full_equal_parent_mae_b_minus_a_upper": upper / n_parents,
        "per_parent": per_parent,
    }


def paired_mae_shared_shift_bounds(rows, *, expected_roster, shift_bounds):
    """Exact finite-roster B-minus-A MAE under one shared target shift.

    Supply (row_id, observed_target, forecast_a, forecast_b, positive_weight)
    tuples, the independently frozen row IDs, and finite closed shift endpoints.
    For log targets the common shift can represent log gain. Predictions and
    weights remain fixed. This is a sensitivity range, not a calibration
    estimate or a confidence interval. Independent row bounds answer a
    different question.

    Each absolute loss is linear between residual breakpoints. An exact
    slope sweep evaluates only the interval endpoints and internal knots
    in O(n log n) time. Ties return the smallest attaining shift.
    """
    if not _bounded_paired_sequence(rows):
        raise ValueError("Rows must be a nonempty bounded list or tuple.")
    if (type(expected_roster) not in (list, tuple, set, frozenset)
            or not 1 <= len(expected_roster) <= 20_000
            or not all(_paired_roster_id(key) for key in expected_roster)):
        raise ValueError("Expected roster must be a nonempty bounded collection of row IDs.")
    expected = set(expected_roster)
    if len(expected) != len(expected_roster):
        raise ValueError("Expected row IDs must be unique.")
    if type(shift_bounds) is not tuple or len(shift_bounds) != 2:
        raise ValueError("Shift bounds must be a finite ordered pair.")
    low, high = map(_paired_binary64_units, shift_bounds)
    if low > high:
        raise ValueError("Shift bounds must be a finite ordered pair.")

    seen, jumps = set(), {}
    gap = slope = weight_sum = 0
    for row in rows:
        if type(row) is not tuple or len(row) != 5 or not _paired_roster_id(row[0]):
            raise ValueError("Rows must be (ID, target, A, B, weight) tuples.")
        key, target, a, b, weight = row
        if key not in expected or key in seen:
            raise ValueError("Rows must match the expected roster exactly.")
        seen.add(key)
        y, pa, pb, w = map(_paired_binary64_units, (target, a, b, weight))
        if w <= 0:
            raise ValueError("Row weights must be positive.")
        weight_sum += w
        for knot, signed_w in ((pb - y, w), (pa - y, -w)):
            gap += signed_w * abs(knot - low)
            slope += signed_w if knot <= low else -signed_w
            if low < knot < high:
                jumps[knot] = jumps.get(knot, 0) + 2 * signed_w
    if seen != expected:
        raise ValueError("Rows must match the expected roster exactly.")

    minimum = maximum = (gap, low)
    initial, previous = gap, low
    for x in sorted(jumps) + [high]:
        gap += slope * (x - previous)
        if gap < minimum[0]:
            minimum = (gap, x)
        if gap > maximum[0]:
            maximum = (gap, x)
        slope += jumps.get(x, 0)
        previous = x
    quantum = _BINARY64_QUANTUM_DENOMINATOR
    divisor = weight_sum * quantum
    return {
        "n_rows": len(seen),
        "at_lower_shift_mae_b_minus_a": Fraction(initial, divisor),
        "at_upper_shift_mae_b_minus_a": Fraction(gap, divisor),
        "min_mae_b_minus_a": Fraction(minimum[0], divisor),
        "max_mae_b_minus_a": Fraction(maximum[0], divisor),
        "min_attaining_shift": Fraction(minimum[1], quantum),
        "max_attaining_shift": Fraction(maximum[1], quantum),
    }


def scheduled_phase_paired_mae(rows, *, expected_roster, expected_cells, phase_weights):
    """Compare aligned forecasts on a predeclared device × phase panel.

    Each row is (row_id, device, phase, target, forecast_a, forecast_b).
    Pair by row ID before calling; each row carries both forecasts, so no
    positional join occurs here. Supply an independently frozen roster of
    (row_id, device, phase) tuples and a schedule of unique (device, phase)
    pairs with one positive weight per phase. Row order is irrelevant.
    Every device must have every declared phase, with at least one observed
    row per cell, and no extras. IDs are nonblank strings; numeric inputs
    are built-in ints exactly representable as binary64, or finite floats.
    Each ordered container is bounded to 20,000 entries.

    The fixed-phase estimand averages loss within cell, weights phases by
    their declared relative weights, and then averages across devices.
    This finite-roster diagnostic does not infer missing cells, establish
    physical independence, or verify when the supplied roster was frozen.
    Reconstructing the expected roster from scored rows cannot detect omission.
    """
    if not all(map(_bounded_paired_sequence, (rows, expected_roster, expected_cells))):
        raise ValueError("Rows, expected roster and expected cells must be nonempty bounded lists or tuples.")
    if type(phase_weights) is not dict or not 1 <= len(phase_weights) <= 20_000:
        raise ValueError("Supply an explicit bounded phase-weight mapping.")
    weights = {}
    for phase, value in phase_weights.items():
        if not _paired_label(phase):
            raise ValueError("Invalid scheduled phase identifier.")
        weights[phase] = _exact_paired_number(value)
        if weights[phase] <= 0:
            raise ValueError("Phase weights must be strictly positive.")
    expected, devices = set(), set()
    for cell in expected_cells:
        if type(cell) is not tuple or len(cell) != 2 or not all(map(_paired_label, cell)):
            raise ValueError("Expected cells must be (device, phase) tuples with valid identifiers.")
        if cell in expected or cell[1] not in weights:
            raise ValueError("Expected cells must be unique and use declared phases.")
        expected.add(cell)
        devices.add(cell[0])
    if len(expected) != len(devices) * len(weights):
        raise ValueError("Expected cells must declare every phase for every device.")

    roster = {}
    for entry in expected_roster:
        if type(entry) is not tuple or len(entry) != 3 or not all(map(_paired_label, entry)):
            raise ValueError("Expected roster entries must be (row ID, device, phase) tuples.")
        row_id, device, phase = entry
        if row_id in roster:
            raise ValueError("Duplicate expected roster row ID.")
        if (device, phase) not in expected:
            raise ValueError("Expected roster entry outside the declared schedule.")
        roster[row_id] = (device, phase)

    cells, ids = {}, set()
    for row in rows:
        if type(row) is not tuple or len(row) != 6 or not all(map(_paired_label, row[:3])):
            raise ValueError("Each row must provide a row ID, device, phase, target, and both forecasts.")
        row_id, device, phase, y, a, b = row
        if row_id in ids:
            raise ValueError("Duplicate paired row ID.")
        ids.add(row_id)
        if (device, phase) not in expected:
            raise ValueError("Observed row outside the declared schedule.")
        if row_id not in roster:
            raise ValueError("Unexpected paired row ID outside the expected roster.")
        if roster[row_id] != (device, phase):
            raise ValueError("Paired row ID is rebound to a different device or phase.")
        y, a, b = map(_exact_paired_number, (y, a, b))
        state = cells.setdefault((device, phase), [0, Fraction(), Fraction()])
        state[0] += 1
        state[1] += abs(a - y)
        state[2] += abs(b - y)
    if len(cells) != len(expected):
        raise ValueError(f"Incomplete scheduled roster: {len(expected) - len(cells)} missing cell(s).")

    if len(ids) != len(roster):
        raise ValueError(f"Incomplete expected roster: {len(roster) - len(ids)} missing row(s).")

    by_device, micro, standard = {}, [Fraction(), Fraction()], [Fraction(), Fraction()]
    weight_sum = sum(weights.values())
    for (device, phase), (n, a, b) in cells.items():
        device_sum = by_device.setdefault(device, [0, Fraction(), Fraction()])
        device_sum[0] += n
        for j, loss in enumerate((a, b)):
            micro[j] += loss
            device_sum[j + 1] += loss
            standard[j] += weights[phase] / weight_sum * (loss / n)

    def summary(a, b):
        difference = b - a
        return {"mae_a": contrast_float(a), "mae_b": contrast_float(b),
                "mae_b_minus_a": contrast_float(difference),
                "better": "A" if difference > 0 else "B" if difference < 0 else "tie"}

    return {
        "n_rows": len(rows), "n_devices": len(devices), "n_scheduled_cells": len(expected),
        "micro": summary(*(total / len(rows) for total in micro)),
        "equal_device": summary(*(sum(v[j] / v[0] for v in by_device.values()) / len(devices)
                                   for j in (1, 2))),
        "fixed_phase_equal_device": summary(*(total / len(devices) for total in standard)),
    }


def _paired_parent_losses(rows, expected_roster):
    def identifier(value):
        return _paired_label(value) and not any(0xD800 <= ord(char) <= 0xDFFF for char in value)

    if not all(map(_bounded_paired_sequence, (rows, expected_roster))):
        raise ValueError("Rows and expected roster must be nonempty bounded lists or tuples with valid Unicode identifiers.")
    roster, device_parent = {}, {}
    for entry in expected_roster:
        if type(entry) is not tuple or len(entry) != 3 or not all(map(identifier, entry)):
            raise ValueError("Expected roster entries must be (row ID, device, parent) tuples with valid Unicode identifiers.")
        row, device, parent = entry
        if row in roster:
            raise ValueError("Duplicate expected roster row ID.")
        if device_parent.setdefault(device, parent) != parent:
            raise ValueError("Each declared device must belong to exactly one parent.")
        roster[row] = (device, parent)

    seen, devices = set(), {}
    for row in rows:
        if type(row) is not tuple or len(row) != 6 or not all(map(identifier, row[:3])):
            raise ValueError("Each row must contain an ID, device, parent, target and both forecasts, with valid Unicode identifiers.")
        row_id, device, parent, y, a, b = row
        if row_id in seen:
            raise ValueError("Duplicate paired row ID.")
        if row_id not in roster:
            raise ValueError("Unexpected paired row ID outside the expected roster.")
        if roster[row_id] != (device, parent):
            raise ValueError("Paired row ID is rebound to a different device or parent.")
        seen.add(row_id)
        y, a, b = map(_exact_paired_number, (y, a, b))
        loss = devices.setdefault(device, [0, Fraction(), Fraction()])
        loss[0] += 1
        loss[1] += abs(a - y)
        loss[2] += abs(b - y)
    if len(seen) != len(roster):
        raise ValueError(f"Incomplete expected roster: {len(roster) - len(seen)} missing row(s).")

    parents = {}
    for device, (n, loss_a, loss_b) in devices.items():
        pool = parents.setdefault(device_parent[device], [0, Fraction(), Fraction()])
        pool[0] += 1
        pool[1] += loss_a / n
        pool[2] += loss_b / n
    return devices, parents


def paired_parent_mae_influence(rows, *, expected_roster):
    """Describe same-roster MAE and the effect of omitting one declared parent.

    Supply (row_id, device, parent, target, forecast_a, forecast_b) tuples
    and an independently frozen (row_id, device, parent) roster. IDs are exact
    nonblank Unicode scalar strings; use source-qualified canonical IDs.
    Rows, devices within parent, then parents each receive equal weight at
    their own level. All bounds are descriptive, not intervals or resampling.
    Parent labels do not verify independence or resolve aliases. The per_parent
    records return supplied parent labels verbatim; use pseudonymous labels
    when sharing the report.
    """
    devices, parents = _paired_parent_losses(rows, expected_roster)
    k = len(parents)
    total_a, total_b, effects, details = Fraction(), Fraction(), [], []
    for parent, (n, loss_a, loss_b) in sorted(parents.items()):
        a, b = loss_a / n, loss_b / n
        total_a += a
        total_b += b
        effects.append(b - a)
        details.append({"parent": parent, "n_devices": n, "mae_b_minus_a": contrast_float(b - a)})
    effect_sum = total_b - total_a
    loo = None
    if k > 1:
        loo = {"min": contrast_float((effect_sum - max(effects)) / (k - 1)),
               "max": contrast_float((effect_sum - min(effects)) / (k - 1))}
    return {"n_rows": len(rows), "n_devices": len(devices), "n_declared_parents": k,
            "mae_a": contrast_float(total_a / k), "mae_b": contrast_float(total_b / k),
            "mae_b_minus_a": contrast_float(effect_sum / k), "per_parent": details,
            "leave_one_parent_out_mae_b_minus_a": loo}



def paired_parent_mae_deletion_bounds(rows, *, expected_roster, max_deletions):
    """Exact B-minus-A nested MAE sensitivity to whole-parent removal.

    Use the same frozen row/device/parent roster and nested weighting as
    paired_parent_mae_influence. Choose the deletion budget independently of
    model outcomes. Every budget retains at least one parent; the full
    comparison is included at budget zero. Each interval is the exact
    descriptive range over all omissions of up to that many parents. These
    ranges are not confidence intervals or a reason to discard sources.
    """
    if type(max_deletions) is not int or max_deletions < 0:
        raise ValueError("The whole-parent deletion budget must be a nonnegative integer.")
    devices, parents = _paired_parent_losses(rows, expected_roster)
    k = len(parents)
    if max_deletions >= k:
        raise ValueError("The whole-parent deletion budget must retain at least one parent.")

    # The smallest retained mean removes the largest effects, and vice
    # versa, because each parent gets equal weight. The extrema are nested:
    # deleting a largest (smallest) remaining value cannot raise (lower)
    # the corresponding mean. Exactly d deletions therefore also bounds
    # every subset with at most d deletions.
    effects = sorted((loss_b - loss_a) / n for n, loss_a, loss_b in parents.values())
    total = sum(effects, Fraction())
    remaining_low, remaining_high = total, total
    bounds = [(total / k, total / k)]
    for d in range(1, max_deletions + 1):
        remaining_low -= effects[-d]
        remaining_high -= effects[d - 1]
        bounds.append((remaining_low / (k - d), remaining_high / (k - d)))
    return {
        "n_rows": len(rows),
        "n_devices": len(devices),
        "n_declared_parents": k,
        "max_deletions": max_deletions,
        "mae_b_minus_a_bounds_by_budget": tuple(bounds),
    }


def _paired_group_residual_units(rows, expected_roster):
    if not all(map(_bounded_paired_sequence, (rows, expected_roster))):
        raise ValueError("Rows and frozen roster must be bounded nonempty lists or tuples.")
    roster = {}
    for membership in expected_roster:
        if (type(membership) is not tuple or len(membership) != 2
                or not all(map(_paired_roster_id, membership))):
            raise ValueError("Frozen roster memberships require valid (row ID, group ID) tuples.")
        row_id, group = membership
        if row_id in roster:
            raise ValueError("Frozen roster row IDs must be unique.")
        roster[row_id] = group
    seen = set()
    for row in rows:
        if type(row) is not tuple or len(row) != 4 or not _paired_roster_id(row[0]):
            raise ValueError("Paired rows require an ID, observation and both predictions.")
        row_id, target, a, b = row
        if row_id not in roster or row_id in seen:
            raise ValueError("Paired rows must match the frozen roster exactly.")
        seen.add(row_id)
        y, pa, pb = map(_paired_binary64_units, (target, a, b))
        yield roster[row_id], pa - y, pb - y
    if len(seen) != len(roster):
        raise ValueError("Paired rows must match the frozen roster exactly.")


def _paired_group_error_units(rows, expected_roster):
    for group, residual_a, residual_b in _paired_group_residual_units(rows, expected_roster):
        yield group, abs(residual_a), abs(residual_b)


def paired_practical_loss_rates(rows, *, expected_roster, margin):
    """Describe how often either forecast beats the other by a fixed margin.

    Supply one (row_id, observed, prediction_a, prediction_b) tuple per
    independently frozen (row_id, group_id) mapping. The nonnegative
    absolute loss margin is specified in the common target units before
    outcomes are compared. Differences within or on either margin boundary
    count as within-margin, not as wins. Every declared row needs both
    predictions and an observation; none is dropped or imputed.

    Results are exact Fractions over the represented binary64 inputs, with
    equal-row and equal-declared-group weighting reported separately.
    Within-margin is a descriptive category, not statistical equivalence.
    Declared groups do not prove independent replication or future accuracy.
    """
    if not all(map(_bounded_paired_sequence, (rows, expected_roster))):
        raise ValueError("Rows and frozen roster must be bounded nonempty lists or tuples.")
    margin_units = _paired_binary64_units(margin)
    if margin_units < 0:
        raise ValueError("Practical absolute-error margin must be nonnegative.")
    by_group = {}
    for group, error_a, error_b in _paired_group_error_units(rows, expected_roster):
        gap = error_b - error_a
        index = 0 if gap > margin_units else 2 if gap < -margin_units else 1
        by_group.setdefault(group, [0, 0, 0])[index] += 1
    names = ("a_lower_loss_beyond_margin", "within_margin", "b_lower_loss_beyond_margin")
    row_rates = {name: Fraction(sum(counts[i] for counts in by_group.values()), len(rows))
                 for i, name in enumerate(names)}
    equal_group_rates = {name: sum((Fraction(counts[i], sum(counts)) for counts in by_group.values()),
                                   Fraction()) / len(by_group) for i, name in enumerate(names)}
    return {
        "n_rows": len(rows), "n_declared_groups": len(by_group),
        "margin_exact": Fraction(margin_units, _BINARY64_QUANTUM_DENOMINATOR),
        "row_weighted": row_rates, "equal_group": equal_group_rates,
    }


def paired_absolute_squared_loss_tradeoff(rows, *, expected_roster, error_scale):
    """Describe when a fixed paired ranking depends on the loss definition.

    Rows are (row_id, observed, prediction_a, prediction_b) and each ID
    has one entry in an independently frozen (row_id, group) roster. Declare
    a positive error scale in common target units independently of outcomes.
    Compare (1-w)*|error|/scale + w*(error/scale)**2 for w in [0,1].
    Endpoints and any exact tie weight are returned without selecting w.
    Negative B-minus-A means lower loss for B. A tie at 0 or 1 need not
    imply an interior rank reversal. This descriptive cohort sensitivity
    does not establish population performance or physical independence.
    """
    scale = _paired_binary64_units(error_scale)
    if scale <= 0:
        raise ValueError("The absolute/squared loss comparison requires a positive error scale.")
    groups = {}
    for group, error_a, error_b in _paired_group_error_units(rows, expected_roster):
        gap = error_b - error_a
        counts = groups.setdefault(group, [0, 0, 0])
        counts[0] += 1
        counts[1] += gap
        counts[2] += gap * (error_a + error_b)

    def summarize(a, b):
        # a and b are exact differences at squared-loss weights zero and one.
        return {
            "normalized_absolute_b_minus_a": a,
            "normalized_squared_b_minus_a": b,
            "tie_squared_weight": a / (a - b) if a != b and min(a, b) <= 0 <= max(a, b) else None,
            "all_weights_tied": a == b == 0,
            "strict_interior_rank_reversal": a < 0 < b or b < 0 < a,
        }

    return {
        "n_rows": len(rows), "n_declared_groups": len(groups),
        "error_scale_exact": Fraction(scale, _BINARY64_QUANTUM_DENOMINATOR),
        "row_weighted": summarize(
            Fraction(sum(group[1] for group in groups.values()), len(rows) * scale),
            Fraction(sum(group[2] for group in groups.values()), len(rows) * scale**2),
        ),
        "equal_group": summarize(
            sum(Fraction(a, n * scale) for n, a, _ in groups.values()) / len(groups),
            sum(Fraction(b, n * scale**2) for n, _, b in groups.values()) / len(groups),
        ),
    }


def paired_capped_absolute_loss_profile(rows, *, expected_roster, cap_bounds):
    """Sharp equal-row B-minus-A mean capped absolute loss over a cap interval.

    Inputs are complete (row ID, observed, forecast A, forecast B) tuples
    on the frozen (row ID, group ID) roster. A single cap, in target units,
    applies to both arms and every row. Negative values favor B. The closed
    nonnegative interval is declared independently of these outcomes.
    Returns exact Fraction values for represented binary64 inputs and the
    smallest cap attaining each extremum; this is a descriptive sensitivity
    check, not a fitted cap or a population inference.
    """
    if type(cap_bounds) not in (tuple, list) or len(cap_bounds) != 2:
        raise ValueError("Cap bounds must give two endpoints.")
    lo, hi = map(_paired_binary64_units, cap_bounds)
    if lo < 0 or hi < lo:
        raise ValueError("Cap bounds must be ordered and nonnegative.")
    events = {}
    groups = set()
    value = slope = 0
    for group, a, b in _paired_group_error_units(rows, expected_roster):
        groups.add(group)
        value += min(b, lo) - min(a, lo)
        slope += (b > lo) - (a > lo)
        for loss, step in ((a, 1), (b, -1)):
            if lo < loss < hi:
                events[loss] = events.get(loss, 0) + step
    lower_value = value
    minimum = maximum = value
    min_cap = max_cap = last = lo
    for cap in (*sorted(events), hi):
        value += (cap - last) * slope
        if value < minimum:
            minimum, min_cap = value, cap
        if value > maximum:
            maximum, max_cap = value, cap
        slope += events.get(cap, 0)
        last = cap
    denominator = len(rows) * _BINARY64_QUANTUM_DENOMINATOR
    return {
        "n_rows": len(rows), "n_declared_groups": len(groups),
        "lower_cap_b_minus_a": Fraction(lower_value, denominator),
        "upper_cap_b_minus_a": Fraction(value, denominator),
        "range_b_minus_a": (Fraction(minimum, denominator), Fraction(maximum, denominator)),
        "minimizing_cap": Fraction(min_cap, _BINARY64_QUANTUM_DENOMINATOR),
        "maximizing_cap": Fraction(max_cap, _BINARY64_QUANTUM_DENOMINATOR),
        "strict_rank_reversal_possible": minimum < 0 < maximum,
    }


def paired_group_mse_components(rows, *, expected_roster):
    """Decompose fixed-cohort MSE for both forecasts and their exact difference.

    Rows are (row_id, observed, prediction_a, prediction_b), on a separately
    frozen (row_id, group_id) roster. All rows must be complete, with shared
    target units. Under either row or equal-group weighting, MSE splits into
    within-group centered dispersion, between-group squared bias dispersion
    and squared overall bias. All terms are exact Fractions for represented
    binary64 values; the signed overall bias is in units of the target and
    other terms are in squared units.

    Between-group dispersion is descriptive, not evidence of physical group
    effects or independence. No test outcomes are used to correct predictions,
    change cohorts, or choose which weighting to report.
    """
    totals = {}
    for group, residual_a, residual_b in _paired_group_residual_units(rows, expected_roster):
        accum = totals.setdefault(group, [0, 0, 0, 0, 0])
        accum[0] += 1
        accum[1] += residual_a
        accum[2] += residual_b
        accum[3] += residual_a * residual_a
        accum[4] += residual_b * residual_b
    quantum = _BINARY64_QUANTUM_DENOMINATOR
    unit_square = quantum**2
    k = len(totals)

    def summarize(column, row_weighted):
        bias = mse = mean_group_bias_square = Fraction()
        for state in totals.values():
            n, error_sum, squares = state[0], state[column], state[column + 2]
            weight = Fraction(n, len(rows)) if row_weighted else Fraction(1, k)
            group_bias = Fraction(error_sum, n * quantum)
            bias += weight * group_bias
            mse += weight * Fraction(squares, n * unit_square)
            mean_group_bias_square += weight * group_bias**2
        bias_square = bias**2
        return {
            "bias": bias,
            "mse": mse,
            "within_group_centered_mse": mse - mean_group_bias_square,
            "between_group_bias_dispersion": mean_group_bias_square - bias_square,
            "overall_bias_squared": bias_square,
        }

    def view(row_weighted):
        a, b = (summarize(column, row_weighted) for column in (1, 2))
        return {"a": a, "b": b, "b_minus_a": {key: b[key] - a[key] for key in a}}

    return {"n_rows": len(rows), "n_declared_groups": k,
            "row_weighted": view(True), "equal_group": view(False)}


def paired_threshold_decision_cost_bounds(rows, *, expected_roster, threshold,
                                          false_positive_cost, false_negative_cost,
                                          known_total_events=None, known_events_by_group=None):
    """Bound paired threshold decision costs for independently bounded truths.

    Supply (row_id, truth_lower, truth_upper, prediction_a, prediction_b)
    tuples, and an independently frozen (row_id, group_id) roster. Predict
    and observe the event at or above the same predeclared finite threshold.
    Reaching the threshold counts as an event. A truth interval crossing the
    threshold allows either event state; a point interval is an exact truth.

    The caller freezes common target units, nonnegative cost penalties,
    and the complete roster before comparing models. Bounds are exact for
    represented binary64 inputs. By default truths can vary independently.
    Optionally constrain the total count of events to a known integer from
    the same frozen cohort and threshold, obtained independently of model
    comparisons. Alternatively, constrain events separately for every
    declared group with an exact group-ID-to-count dict. A pooled count and
    a by-group count declaration are mutually exclusive. Counts refer to
    the supplied row population, not overlapping reports or weighted rates.
    No other dependence is assumed and the caller establishes count
    provenance. Each weighting's extrema may be attained by different
    admissible event assignments; no assignments are returned or imputed.
    These are descriptive cost sensitivities, not a probability model or
    authorization to deploy a decision rule.
    """
    if not all(map(_bounded_paired_sequence, (rows, expected_roster))):
        raise ValueError("Rows and frozen roster must be bounded nonempty lists or tuples.")
    if known_total_events is not None and (
        type(known_total_events) is not int or not 0 <= known_total_events <= len(expected_roster)
    ):
        raise ValueError("Known total events must be a nonnegative integer within the frozen roster size.")
    t, fp, fn = map(_paired_binary64_units, (threshold, false_positive_cost, false_negative_cost))
    if min(fp, fn) < 0 or fp + fn == 0:
        raise ValueError("Both costs must be nonnegative, with at least one positive.")
    roster = {}
    for member in expected_roster:
        if (type(member) is not tuple or len(member) != 2
                or not all(map(_paired_roster_id, member))):
            raise ValueError("Frozen roster entries require valid (row ID, group ID) tuples.")
        key, group = member
        if key in roster:
            raise ValueError("Frozen roster row IDs must be unique.")
        roster[key] = group

    grouped_constraint = known_events_by_group is not None
    if grouped_constraint:
        if known_total_events is not None:
            raise ValueError("Supply either known total events or group counts, not both.")
        if type(known_events_by_group) is not dict or not 1 <= len(known_events_by_group) <= len(roster):
            raise ValueError("Known group event counts require a bounded group-ID-to-count dict.")
        counts = dict(known_events_by_group)
        if (any(not _paired_roster_id(group) or type(count) is not int or count < 0
                for group, count in counts.items()) or counts.keys() != set(roster.values())):
            raise ValueError("Known group event counts must cover every frozen group exactly with nonnegative integers.")

    seen, totals = set(), {}
    ambiguous = ambiguous_disagreement = n_definite_event = 0
    constrained = known_total_events is not None or grouped_constraint
    event_shifts = []
    definite_by_group = {}
    for row in rows:
        if type(row) is not tuple or len(row) != 5 or not _paired_roster_id(row[0]):
            raise ValueError("Paired rows require an ID, two truth bounds and two predictions.")
        key = row[0]
        if key not in roster or key in seen:
            raise ValueError("Paired rows must match the frozen roster exactly.")
        seen.add(key)
        lower, upper, a, b = map(_paired_binary64_units, row[1:])
        if lower > upper:
            raise ValueError("Each truth interval must have ordered endpoints.")
        different = int(b >= t) - int(a >= t)
        group = roster[key]
        if lower < t <= upper:
            ambiguous += 1
            ambiguous_disagreement += different != 0
            cost_if_negative, cost_if_positive = different * fp, -different * fn
            if constrained:
                low = high = cost_if_negative
                # Include zero shifts: an agreed decision can still absorb
                # one of the required unknown events.
                event_shifts.append((group, cost_if_positive - cost_if_negative))
            else:
                low, high = min(cost_if_negative, cost_if_positive), max(cost_if_negative, cost_if_positive)
        else:
            n_definite_event += lower >= t
            if grouped_constraint and lower >= t:
                definite_by_group[group] = definite_by_group.get(group, 0) + 1
            low = high = different * fp if upper < t else -different * fn
        pooled = totals.setdefault(group, [0, 0, 0])
        pooled[0] += 1
        pooled[1] += low
        pooled[2] += high
    if len(seen) != len(roster):
        raise ValueError("Paired rows must match the frozen roster exactly.")

    quantum = _BINARY64_QUANTUM_DENOMINATOR
    report = {
        "n_rows": len(seen), "n_declared_groups": len(totals),
        "n_ambiguous_truth_rows": ambiguous,
        "n_ambiguous_truth_rows_with_action_disagreement": ambiguous_disagreement,
        "row_weighted_b_minus_a_cost_bounds": tuple(
            Fraction(sum(group[i] for group in totals.values()), len(seen) * quantum)
            for i in (1, 2)),
        "equal_group_b_minus_a_cost_bounds": tuple(
            sum(Fraction(group[i], group[0] * quantum) for group in totals.values()) / len(totals)
            for i in (1, 2)),
    }
    def extrema(shifts, baseline, divisor, remaining):
        ordered = sorted(shifts)
        # The same k event assignments affect both arms. Relative to the
        # all-non-event baseline for unresolved rows, each switched row
        # contributes a fixed additive change. Sorting finds sharp extrema.
        return ((baseline + sum(ordered[:remaining])) / divisor,
                (baseline + sum(ordered[len(ordered) - remaining:])) / divisor)

    if grouped_constraint:
        by_group = {}
        for group, shift in event_shifts:
            by_group.setdefault(group, []).append(shift)
        per_group = {}
        for group, (n, baseline, _) in totals.items():
            remaining = counts[group] - definite_by_group.get(group, 0)
            shifts = by_group.get(group, ())
            if not 0 <= remaining <= len(shifts):
                raise ValueError("Known group event counts conflict with the closed truth intervals.")
            per_group[group] = extrema(shifts, Fraction(baseline), 1, remaining)
        # A positive group multiplier cannot change the minimum or maximum
        # within a group. Group quotas can be achieved simultaneously.
        report.update(
            n_groups_with_known_event_counts=len(counts),
            row_weighted_b_minus_a_cost_bounds=tuple(
                sum(pair[i] for pair in per_group.values()) / (len(seen) * quantum) for i in (0, 1)),
            equal_group_b_minus_a_cost_bounds=tuple(
                sum(pair[i] / totals[group][0] for group, pair in per_group.items()) /
                (len(totals) * quantum) for i in (0, 1)),
        )
    elif known_total_events is not None:
        remaining = known_total_events - n_definite_event
        if not 0 <= remaining <= ambiguous:
            raise ValueError("Known total events conflict with the closed truth intervals.")

        row_low, _ = report["row_weighted_b_minus_a_cost_bounds"]
        group_low, _ = report["equal_group_b_minus_a_cost_bounds"]
        row_divisor, group_divisor = len(seen) * quantum, len(totals) * quantum
        report.update(
            known_total_events=known_total_events,
            row_weighted_b_minus_a_cost_bounds=extrema(
                (shift for _, shift in event_shifts), row_low * row_divisor, row_divisor, remaining),
            equal_group_b_minus_a_cost_bounds=extrema(
                (Fraction(shift, totals[group][0]) for group, shift in event_shifts),
                group_low * group_divisor, group_divisor, remaining),
        )
    return report


def paired_quantile_pinball_loss(rows, *, expected_roster, quantile):
    """Compare two forecasts explicitly intended for the same fixed quantile.

    Supply (row_id, observed, quantile_forecast_a, quantile_forecast_b) tuples
    and an independently declared (row_id, group_id) roster. A strictly
    interior quantile must be fixed before comparisons. Missing rows and
    either missing forecast reject; no calibration or model selection occurs.

    This target-unit loss charges q times the magnitude of underprediction
    and (1-q) times the magnitude of overprediction. Results use exact
    arithmetic for represented binary64 values, with row and equal-group
    weighting kept separate. A lower descriptive loss alone neither
    verifies quantile calibration nor establishes future performance.
    """
    q = _paired_binary64_units(quantile)
    unit = _BINARY64_QUANTUM_DENOMINATOR
    if not 0 < q < unit:
        raise ValueError("Pinball loss requires a quantile strictly between zero and one.")
    totals = {}
    for group, residual_a, residual_b in _paired_group_residual_units(rows, expected_roster):
        sums = totals.setdefault(group, [0, 0, 0, 0, 0])
        sums[0] += 1
        sums[1] += max(-residual_a, 0)
        sums[2] += max(residual_a, 0)
        sums[3] += max(-residual_b, 0)
        sums[4] += max(residual_b, 0)

    def report(means):
        def arm(under, over):
            return {"underprediction_contribution": under,
                    "overprediction_contribution": over, "pinball_loss": under + over}
        a = arm(q * means[0], (unit - q) * means[1])
        b = arm(q * means[2], (unit - q) * means[3])
        return {"a": a, "b": b, "b_minus_a": {key: b[key] - a[key] for key in a}}

    squared_unit = unit**2
    return {
        "n_rows": len(rows), "n_declared_groups": len(totals), "quantile_exact": Fraction(q, unit),
        "row_weighted": report([Fraction(sum(state[i] for state in totals.values()),
                                         len(rows) * squared_unit) for i in range(1, 5)]),
        "equal_group": report([sum(Fraction(state[i], state[0] * squared_unit)
                                   for state in totals.values()) / len(totals) for i in range(1, 5)]),
    }


def paired_quantile_pinball_bounds(rows, *, expected_roster, quantile):
    """Sharp same-truth B-minus-A pinball bounds on a frozen grouped cohort.

    Give one (row_id, truth_lower, truth_upper, qforecast_a, qforecast_b)
    tuple per independently frozen (row_id, group_id) pair. Closed finite
    truth limits may coincide for observed labels. Both forecasts target the
    same predeclared interior quantile. This function evaluates the two
    losses at the *same* admissible truth, not independent labels per arm.

    Conditional on fixed forecasts, positive weighting and independent
    admissibility across rows, extrema sum exactly. No label is imputed and
    no row is dropped. These are descriptive sensitivity bounds, not a
    calibration claim, confidence interval or selection rule.
    """
    if not all(map(_bounded_paired_sequence, (rows, expected_roster))):
        raise ValueError("Rows and frozen roster must be bounded nonempty lists or tuples.")
    unit = _BINARY64_QUANTUM_DENOMINATOR
    q = _paired_binary64_units(quantile)
    if not 0 < q < unit:
        raise ValueError("Pinball loss requires a quantile strictly between zero and one.")
    roster = {}
    for entry in expected_roster:
        if type(entry) is not tuple or len(entry) != 2 or not all(map(_paired_roster_id, entry)):
            raise ValueError("Frozen roster entries require valid (row ID, group ID) tuples.")
        row_id, group = entry
        if row_id in roster:
            raise ValueError("Frozen roster row IDs must be unique.")
        roster[row_id] = group

    def difference(y, a, b):
        return (q * (max(y - b, 0) - max(y - a, 0))
                + (unit - q) * (max(b - y, 0) - max(a - y, 0)))

    seen, totals = set(), {}
    n_interval = n_uncertain = 0
    for row in rows:
        if type(row) is not tuple or len(row) != 5 or not _paired_roster_id(row[0]):
            raise ValueError("Each row requires an ID, two truth endpoints and both quantile forecasts.")
        row_id = row[0]
        if row_id not in roster or row_id in seen:
            raise ValueError("Paired rows must match the frozen roster exactly.")
        seen.add(row_id)
        lo, hi, a, b = map(_paired_binary64_units, row[1:])
        if lo > hi:
            raise ValueError("Closed truth limits must be ordered.")
        n_interval += lo < hi
        # Slopes in y outside the two forecasts cancel. Between the two
        # forecasts the difference has constant slope -1 or +1 independent
        # of q, so the truth endpoints suffice even if an internal knot exists.
        at_low, at_high = difference(lo, a, b), difference(hi, a, b)
        n_uncertain += at_low != at_high
        pool = totals.setdefault(roster[row_id], [0, 0, 0])
        pool[0] += 1
        pool[1] += min(at_low, at_high)
        pool[2] += max(at_low, at_high)
    if len(seen) != len(roster):
        raise ValueError("Paired rows must match the frozen roster exactly.")

    quantum_squared = unit**2
    return {
        "n_rows": len(seen), "n_declared_groups": len(totals),
        "n_nondegenerate_truth_intervals": n_interval,
        "n_nondegenerate_paired_cost_intervals": n_uncertain,
        "quantile_exact": Fraction(q, unit),
        "row_weighted_pinball_b_minus_a_bounds": tuple(
            Fraction(sum(pool[i] for pool in totals.values()), len(seen) * quantum_squared)
            for i in (1, 2)),
        "equal_group_pinball_b_minus_a_bounds": tuple(
            sum(Fraction(pool[i], pool[0] * quantum_squared) for pool in totals.values()) / len(totals)
            for i in (1, 2)),
    }


def paired_group_reference_scaled_mae(rows, *, expected_roster, reference_scenarios):
    """Score B-minus-A MAE over explicit joint positive reference scenarios.

    Complete rows are (row_id, observed, forecast_a, forecast_b), with
    an independently frozen (row_id, group_id) roster. Each named scenario
    maps every roster group to one positive reference error in that group's
    target unit, applied identically to both models. Freeze these references
    or the allowed scenarios from external metrology or pre-origin baseline
    errors; do not recompute them from scored truth. Use a common unit for
    interpreting the raw aggregate.

    Group normalization changes relative contributions across groups. The
    result gives exact fractions using represented binary64 inputs, for
    equal rows or equal groups, and attained extrema across the listed
    scenarios only. It is not a confidence set, a bound between scenarios,
    or an implementation of a particular time-series reference recipe.
    """
    if type(reference_scenarios) is not dict or not 1 <= len(reference_scenarios) <= 128:
        raise ValueError("Supply a bounded nonempty dict of named reference scenarios.")
    totals = {}
    for group, a, b in _paired_group_error_units(rows, expected_roster):
        record = totals.setdefault(group, [0, 0])
        record[0] += b - a
        record[1] += 1
    if len(totals) * len(reference_scenarios) > 20_000:
        raise ValueError("Joint scenarios must contain at most 20,000 group-reference pairs.")
    row_scores, group_scores = {}, {}
    n, g = len(rows), len(totals)
    for scenario, references in reference_scenarios.items():
        if not _paired_roster_id(scenario) or type(references) is not dict or references.keys() != totals.keys():
            raise ValueError("Use valid scenario names and complete frozen group reference maps.")
        if not all(map(_paired_roster_id, references)):
            raise ValueError("Reference groups must be valid literal identifiers.")
        row_sum, group_sum = Fraction(), Fraction()
        for group, (gap, count) in totals.items():
            scale = _paired_binary64_units(references[group])
            if scale <= 0:
                raise ValueError("Every group reference must be strictly positive.")
            row_sum += Fraction(gap, scale)
            group_sum += Fraction(gap, scale * count)
        row_scores[scenario] = row_sum / n
        group_scores[scenario] = group_sum / g

    def result(values, raw):
        left = min(values, key=lambda name: (values[name], name))
        right = min(values, key=lambda name: (-values[name], name))
        return {
            "raw_b_minus_a_mae": raw,
            "b_minus_a_by_scenario": dict(sorted(values.items())),
            "scaled_b_minus_a_scenario_bounds": (values[left], values[right]),
            "attaining_scenarios": (left, right),
        }

    unit = _BINARY64_QUANTUM_DENOMINATOR
    return {
        "n_rows": n, "n_groups": g, "n_reference_scenarios": len(reference_scenarios),
        "row_weighted": result(row_scores, Fraction(sum(x[0] for x in totals.values()), unit*n)),
        "equal_group": result(group_scores, sum(Fraction(x, unit*y) for x, y in totals.values()) / g),
    }


def paired_mae_group_weight_bounds(rows, *, expected_roster, group_weight_bounds):
    """Bound B-minus-A MAE over a predeclared target group composition.

    Supply complete (row_id, observed, forecast_a, forecast_b) tuples on a
    separately frozen (row_id, group_id) roster. The weight-bound dictionary
    assigns a closed interval in [0, 1] to every declared group. These are
    marginal lower/upper bounds; weights jointly sum to exactly one.
    Forecasts, truth and the within-group equal-row means are held fixed.

    Inputs are interpreted at their represented binary64 values, so a
    closed point-weight specification must sum to one *exactly*. Returned
    Fractions are descriptive sharp sensitivity bounds, not transport or
    independence evidence. Groups may have weight zero if declared, but
    still require their complete paired truth and forecast roster.
    """
    if type(group_weight_bounds) is not dict or not 1 <= len(group_weight_bounds) <= 20_000:
        raise ValueError("Group weights require one bounded dict of closed ranges.")
    unit = _BINARY64_QUANTUM_DENOMINATOR
    declared = {}
    for group, limits in group_weight_bounds.items():
        if not _paired_roster_id(group) or type(limits) is not tuple or len(limits) != 2:
            raise ValueError("Group weight entries require a valid group ID and two closed endpoints.")
        lower, upper = map(_paired_binary64_units, limits)
        if not 0 <= lower <= upper <= unit:
            raise ValueError("Group weight endpoints must be ordered and within [0, 1].")
        declared[group] = lower, upper
    low_sum = sum(lo for lo, _ in declared.values())
    high_sum = sum(hi for _, hi in declared.values())
    if not low_sum <= unit <= high_sum:
        raise ValueError("Declared group weight intervals cannot sum to exactly one.")

    group_totals = {}
    for group, a, b in _paired_group_error_units(rows, expected_roster):
        totals = group_totals.setdefault(group, [0, 0])
        totals[0] += 1
        totals[1] += b - a
    if declared.keys() != group_totals.keys():
        raise ValueError("Group weights must cover the frozen roster groups exactly.")
    delta = {group: Fraction(gap, n * unit) for group, (n, gap) in group_totals.items()}
    starting_score = sum(delta[group] * lower for group, (lower, _) in declared.items())

    def allocate(order):
        remaining = unit - low_sum
        score = starting_score
        for group in order:
            if remaining == 0:
                break
            lower, upper = declared[group]
            extra = min(remaining, upper - lower)
            score += extra * delta[group]
            remaining -= extra
        return score / unit

    # From each weight's lower bound, allocate all remaining mass to groups
    # in order of fixed contrasts. Shifting mass from a worse ordered group
    # with free capacity to a better one cannot worsen the chosen extremum.
    ordered = sorted(delta, key=delta.__getitem__)
    n_groups = len(group_totals)
    return {
        "n_rows": len(rows), "n_declared_groups": n_groups,
        "equal_group_b_minus_a": sum(delta.values()) / n_groups,
        "equal_group_composition_feasible": all(
            lower * n_groups <= unit <= upper * n_groups for lower, upper in declared.values()),
        "target_group_weighted_mae_b_minus_a_bounds": (allocate(ordered), allocate(reversed(ordered))),
    }


def paired_mae_group_sign_stability(rows, *, expected_roster):
    """Identify which whole-group omissions alter the exact paired MAE winner.

    Rows are (row ID, target, forecast A, forecast B); the independent frozen
    roster fixes (row ID, group ID). Both comparisons use the same rows and
    omit the same complete group. Micro weights rows equally; equal-group
    weights each remaining group equally after averaging its rows. Signs are
    computed exactly for the represented binary64 inputs, not rounded losses.
    This is a descriptive sensitivity check, not permission to omit a group,
    a test of group independence, or evidence about unobserved groups.
    """
    group_totals = {}
    for group, a, b in _paired_group_error_units(rows, expected_roster):
        entry = group_totals.setdefault(group, [0, 0])
        entry[0] += 1
        entry[1] += b - a
    micro = sum(total for _, total in group_totals.values())
    group_means = {group: Fraction(total, n) for group, (n, total) in group_totals.items()}
    equal_group = sum(group_means.values(), Fraction())

    def winner(delta):
        return "A" if delta > 0 else "B" if delta < 0 else "tie"

    full = {"micro": winner(micro), "equal_group": winner(equal_group)}
    omissions = []
    if len(group_totals) > 1:
        for group, (n, total) in sorted(group_totals.items()):
            omissions.append({
                "omitted_group": group,
                "n_omitted_rows": n,
                "micro": winner(micro - total),
                "equal_group": winner(equal_group - group_means[group]),
            })

    def classify(weighting):
        original = full[weighting]
        return {
            "strict_reversals": tuple(item["omitted_group"] for item in omissions
                                      if original != "tie" and item[weighting] not in (original, "tie")),
            "ties_created": tuple(item["omitted_group"] for item in omissions
                                  if original != "tie" and item[weighting] == "tie"),
            "ties_resolved": tuple(item["omitted_group"] for item in omissions
                                   if original == "tie" and item[weighting] != "tie"),
        }

    return {
        "n_rows": len(rows),
        "n_groups": len(group_totals),
        "winner": full,
        "without_group": tuple(omissions),
        "changes": {weighting: classify(weighting) for weighting in full},
    }


def paired_mse_shared_shift_profile(rows, *, expected_roster, shift_bounds):
    """Exact paired MSE contrast under a single shared target offset.

    Supply (row ID, observed target, forecast A, forecast B) tuples, an
    independently frozen (row ID, group ID) roster, and a closed pair of
    finite shift endpoints. Shift every target by the same amount but keep
    forecasts fixed. Micro weights rows equally; equal-group weights group
    row means equally. For residuals a and b the B-minus-A squared contrast
    is (b² - a²) - 2s(b - a); the common s² cancels. This is a finite-roster
    sensitivity analysis, not an estimated offset or confidence interval.
    """
    if type(shift_bounds) is not tuple or len(shift_bounds) != 2:
        raise ValueError("Shift bounds must be a finite ordered pair.")
    low, high = map(_paired_binary64_units, shift_bounds)
    if low > high:
        raise ValueError("Shift bounds must be a finite ordered pair.")
    groups = {}
    for group, a, b in _paired_group_residual_units(rows, expected_roster):
        entry = groups.setdefault(group, [0, 0, 0])
        entry[0] += 1
        entry[1] += (b - a) * (b + a)
        entry[2] -= 2 * (b - a)
    q = _BINARY64_QUANTUM_DENOMINATOR

    def summarize(intercept, slope):
        low_value = (intercept + slope * low) / (q * q)
        high_value = (intercept + slope * high) / (q * q)
        zero = -intercept / slope if slope else None
        return {
            "at_lower_shift_mse_b_minus_a": low_value,
            "at_upper_shift_mse_b_minus_a": high_value,
            "mse_b_minus_a_bounds": (min(low_value, high_value), max(low_value, high_value)),
            "tie_shift": zero / q if zero is not None and low <= zero <= high else None,
            "tied_throughout": low_value == high_value == 0,
        }

    return {
        "n_rows": len(rows),
        "n_groups": len(groups),
        "micro": summarize(*(Fraction(sum(entry[j] for entry in groups.values()), len(rows))
                            for j in (1, 2))),
        "equal_group": summarize(*(sum(Fraction(entry[j], entry[0]) for entry in groups.values())
                                  / len(groups) for j in (1, 2))),
    }


def lower_tail_rank_floor_audit(calibration_scores, query_scores, *, alpha, score_lower_bound=None):
    """Describe the operational floor of a conservative lower-tail rank rule.

    The rule flags p=(1+# calibration scores <= query score)/(n+1) <= alpha.
    Supply independent frozen sequences of finite binary64 scores and exact
    integer or Fraction alpha in (0, 1); include every score including ties.
    Algebraic attainability means some real score strictly below the reported
    cutoff could flag, not that a particular scoring system can produce one.
    If a certified score lower bound is declared, check all scores against it
    and evaluate the best p-value over the closed domain at that bound.
    This does not certify which scores the system actually emits.
    No exchangeability, error control or population guarantee is evaluated.
    """
    from bisect import bisect_right

    if not all(map(_bounded_paired_sequence, (calibration_scores, query_scores))):
        raise ValueError("Calibration and query scores require bounded nonempty sequences.")
    if type(alpha) not in (int, Fraction) or not 0 < alpha < 1:
        raise ValueError("Alpha must be an exact Fraction in (0, 1).")

    calibration = sorted(map(_paired_binary64_units, calibration_scores))
    queries = tuple(map(_paired_binary64_units, query_scores))
    lower = None if score_lower_bound is None else _paired_binary64_units(score_lower_bound)
    if lower is not None and min(calibration[0], min(queries)) < lower:
        raise ValueError("An observed score is below the declared score lower bound.")
    n = len(calibration)
    q = _BINARY64_QUANTUM_DENOMINATOR
    def score(units):
        return Fraction(units, q)

    rank_budget = alpha * (n + 1)
    maximum_count = rank_budget.numerator // rank_budget.denominator - 1
    cutoff = calibration[maximum_count] if maximum_count >= 0 else None
    minimum_score = calibration[0]
    minimum_count = bisect_right(calibration, minimum_score)
    query_ranks = tuple(bisect_right(calibration, value) for value in queries)
    observed_minimum = min(queries)
    domain_floor = Fraction(1 + bisect_right(calibration, lower), n + 1) if lower is not None else None
    return {
        "n_calibration": n,
        "n_queries": len(queries),
        "alpha": alpha,
        "algebraic_p_floor": Fraction(1, n + 1),
        "attainable_for_some_real_score": cutoff is not None,
        "score_lower_bound": score(lower) if lower is not None else None,
        "declared_domain_p_floor": domain_floor,
        "attainable_in_declared_domain": domain_floor <= alpha if domain_floor is not None else None,
        "calibration_minimum": score(minimum_score),
        "calibration_minimum_count": minimum_count,
        "calibration_minimum_fraction": Fraction(minimum_count, n),
        "p_at_calibration_minimum": Fraction(1 + minimum_count, n + 1),
        "query_minimum": score(observed_minimum),
        "query_p_floor": Fraction(1 + min(query_ranks), n + 1),
        "queries_tied_at_calibration_minimum": queries.count(minimum_score),
        "queries_below_calibration_minimum": sum(value < minimum_score for value in queries),
        "queries_flagged": sum(count <= maximum_count for count in query_ranks),
        "strict_score_cutoff": score(cutoff) if cutoff is not None else None,
        "query_minimum_minus_cutoff": (
            score(observed_minimum - cutoff) if cutoff is not None else None),
        "queries_at_cutoff": queries.count(cutoff) if cutoff is not None else None,
    }


def held_group_condition_lookup_mae(training, held, *, expected_train, expected_held):
    """Measure a train-only exact-condition lookup against a training mean.

    Training and held records are (row ID, observed target). The independent
    frozen rosters contain (row ID, group ID, canonical condition ID); freeze
    their canonical IDs before viewing outcomes. Fit the pooled training mean
    within each condition, falling back to the pooled global training mean
    if unseen. Scores use micro weighting and equal held-group weighting on
    the same full panel. Seen/unseen subreports are micro only and descriptive:
    they need not have the same support or difficulty. This split does not
    validate physical independence or establish portability to new conditions.
    """
    def aligned(records, expected):
        if not all(map(_bounded_paired_sequence, (records, expected))):
            raise ValueError("Records and rosters require bounded nonempty sequences.")
        roster, seen = {}, set()
        for entry in expected:
            if type(entry) is not tuple or len(entry) != 3 or not all(map(_paired_roster_id, entry)):
                raise ValueError("Frozen memberships require (row ID, group ID, condition ID).")
            key, group, condition = entry
            if key in roster:
                raise ValueError("Frozen roster row IDs must be unique.")
            roster[key] = (group, condition)
        for row in records:
            if type(row) is not tuple or len(row) != 2 or not _paired_roster_id(row[0]):
                raise ValueError("Each record requires one row ID and one target.")
            key, value = row
            if key not in roster or key in seen:
                raise ValueError("Records must match their frozen roster exactly.")
            seen.add(key)
            yield key, *roster[key], _paired_binary64_units(value)
        if len(seen) != len(roster):
            raise ValueError("Records must match their frozen roster exactly.")

    q = _BINARY64_QUANTUM_DENOMINATOR
    totals, training_ids, training_groups = {}, set(), set()
    training_sum = 0
    for key, group, condition, value in aligned(training, expected_train):
        training_ids.add(key)
        training_groups.add(group)
        training_sum += value
        stats = totals.setdefault(condition, [0, 0])
        stats[0] += 1
        stats[1] += value
    global_mean = Fraction(training_sum, len(training))
    means = {condition: Fraction(total, count) for condition, (count, total) in totals.items()}

    by_group, subgroups = {}, {True: [0, 0, 0], False: [0, 0, 0]}
    def accumulate(stats, lookup_loss, global_loss):
        stats[0] += 1
        stats[1] += lookup_loss
        stats[2] += global_loss

    for key, group, condition, value in aligned(held, expected_held):
        if key in training_ids or group in training_groups:
            raise ValueError("Training and held rows and groups must be disjoint.")
        observed = condition in means
        lookup_loss = abs(value - means.get(condition, global_mean))
        global_loss = abs(value - global_mean)
        accumulate(by_group.setdefault(group, [0, 0, 0]), lookup_loss, global_loss)
        accumulate(subgroups[observed], lookup_loss, global_loss)

    def report(lookup, global_loss):
        return {"lookup_mae": lookup, "global_mean_mae": global_loss,
                "lookup_minus_global_mae": lookup - global_loss}

    def weighted(groups, balanced):
        if balanced:
            return report(*(sum(g[i] / (g[0] * q) for g in groups) / len(groups)
                            for i in (1, 2)))
        count = sum(g[0] for g in groups)
        return report(*(sum(g[i] for g in groups) / (count * q) for i in (1, 2)))

    return {
        "n_training_rows": len(training),
        "n_training_conditions": len(means),
        "n_held_rows": len(held),
        "n_held_groups": len(by_group),
        "micro": weighted(tuple(by_group.values()), False),
        "equal_held_group": weighted(tuple(by_group.values()), True),
        "by_condition_support": {
            name: {"n_held_rows": subgroups[status][0],
                   "micro": weighted((subgroups[status],), False) if subgroups[status][0] else None}
            for status, name in ((True, "seen"), (False, "unseen"))
        },
    }


def paired_group_mae_win_profile(rows, *, expected_roster, margin=0):
    """Count intact held groups by their paired aggregate MAE comparison.

    Rows are (row ID, target, forecast A, forecast B), matched to an
    independently frozen (row ID, group ID) roster. Loss is averaged across
    rows within each group before classification. A group is tied if its
    absolute MAE difference is at most the predeclared nonnegative margin
    in target units. Group means and comparisons are exact for represented
    binary64 values. Equal-group win prevalence is not the winner under
    equal-group mean loss and is not an inferential probability.
    """
    threshold = _paired_binary64_units(margin)
    if threshold < 0:
        raise ValueError("The practical MAE margin must be nonnegative.")
    totals = {}
    for group, a, b in _paired_group_error_units(rows, expected_roster):
        entry = totals.setdefault(group, [0, 0, 0])
        entry[0] += 1
        entry[1] += a
        entry[2] += b

    counts = {"a_wins": 0, "ties": 0, "b_wins": 0}
    details = []
    unit = _BINARY64_QUANTUM_DENOMINATOR
    for group, (n, a, b) in sorted(totals.items()):
        delta = b - a
        classification = ("a_wins" if delta > n * threshold else
                          "b_wins" if delta < -n * threshold else "ties")
        counts[classification] += 1
        details.append({
            "group": group, "n_rows": n,
            "mae_b_minus_a": Fraction(delta, n * unit),
            "classification": classification,
        })

    def difference(n, a, b):
        return Fraction(b - a, n * unit)

    return {
        "n_rows": len(rows),
        "n_groups": len(totals),
        "margin": Fraction(threshold, unit),
        "group_counts": counts,
        "group_fractions": {key: Fraction(count, len(totals)) for key, count in counts.items()},
        "micro_mae_b_minus_a": difference(len(rows), *(sum(t[i] for t in totals.values()) for i in (1, 2))),
        "equal_group_mae_b_minus_a": sum(item["mae_b_minus_a"] for item in details) / len(totals),
        "per_group": tuple(details),
    }


def three_level_endpoint_contrast(rows, *, expected_strata, levels):
    """Summarize unequal-step endpoint slopes on a fully crossed frozen panel.

    Each row is (stratum ID, condition level, endpoint). Supply independently
    frozen unique strata and exactly three strict ascending numeric levels.
    Each stratum must contribute one endpoint at each level. Values are finite
    binary64 or exactly representable integers; slopes use exact arithmetic.
    The second divided difference is (right slope - left slope)/(high - low).
    Reversals require strictly opposite slope signs; flat steps are separate.
    This descriptive comparison assumes neither independent adjacent steps
    nor a causal interpretation of the condition.
    """
    if not all(map(_bounded_paired_sequence, (rows, expected_strata))):
        raise ValueError("Rows and expected strata require bounded nonempty sequences.")
    if not all(map(_paired_roster_id, expected_strata)):
        raise ValueError("Expected stratum IDs must be valid strings.")
    panel = {stratum: {} for stratum in expected_strata}
    if len(panel) != len(expected_strata):
        raise ValueError("Expected stratum IDs must be unique.")
    if type(levels) is not tuple or len(levels) != 3:
        raise ValueError("Exactly three ascending levels are required.")
    low, mid, high = map(_paired_binary64_units, levels)
    if not low < mid < high:
        raise ValueError("Exactly three strictly ascending levels are required.")
    for row in rows:
        if type(row) is not tuple or len(row) != 3 or not _paired_roster_id(row[0]):
            raise ValueError("Each endpoint row requires a stratum, level and endpoint.")
        stratum, x, y = row
        x = _paired_binary64_units(x)
        if stratum not in panel or x not in (low, mid, high) or x in panel[stratum]:
            raise ValueError("Each declared stratum-level cell must occur exactly once.")
        panel[stratum][x] = _paired_binary64_units(y)
    if any(len(values) != 3 for values in panel.values()):
        raise ValueError("Each declared stratum-level cell must occur exactly once.")

    unit = _BINARY64_QUANTUM_DENOMINATOR
    details = {}
    for stratum, values in sorted(panel.items()):
        left = Fraction(values[mid] - values[low], mid - low)
        right = Fraction(values[high] - values[mid], high - mid)
        details[stratum] = {
            "left_slope": left,
            "right_slope": right,
            "right_minus_left_slope": right - left,
            "second_divided_difference": (right - left) * Fraction(unit, high - low),
            "strict_reversal": "peak" if left > 0 > right else "valley" if left < 0 < right else None,
            "has_flat_step": left == 0 or right == 0,
        }
    fields = ("left_slope", "right_slope", "right_minus_left_slope", "second_divided_difference")
    return {
        "n_strata": len(details),
        "levels": tuple(Fraction(x, unit) for x in (low, mid, high)),
        "per_stratum": details,
        "equal_stratum_mean": {k: sum(item[k] for item in details.values()) / len(details) for k in fields},
        "n_peaks": sum(item["strict_reversal"] == "peak" for item in details.values()),
        "n_valleys": sum(item["strict_reversal"] == "valley" for item in details.values()),
        "n_strata_with_flat_step": sum(item["has_flat_step"] for item in details.values()),
    }


def paired_lower_tail_rank_alerts(calibration, queries, *, expected_calibration, expected_queries, alpha):
    """Report operational alert discordance under a common lower-tail rank rule.

    Records are (row ID, score A, score B); independently frozen rosters
    contain (row ID, group ID). Calibration and query IDs and groups must be
    disjoint. For each model flag when (1 + # own calibration scores <= own
    query score)/(n + 1) <= exact alpha. Both models receive exactly the same
    calibration and query rows. Cells are ordered by A then B: 01 means only
    B alerts. This is not an assessment of correctness or error control.
    """
    from bisect import bisect_right

    if type(alpha) is not Fraction or not 0 < alpha < 1:
        raise ValueError("Alpha must be an exact Fraction in (0, 1).")

    def aligned(records, expected):
        if not all(map(_bounded_paired_sequence, (records, expected))):
            raise ValueError("Records and frozen rosters require bounded nonempty sequences.")
        roster, scores = {}, {}
        for membership in expected:
            if (type(membership) is not tuple or len(membership) != 2
                    or not all(map(_paired_roster_id, membership))):
                raise ValueError("Frozen roster entries require valid (row ID, group ID) tuples.")
            key, group = membership
            if key in roster:
                raise ValueError("Frozen roster row IDs must be unique.")
            roster[key] = group
        for row in records:
            if type(row) is not tuple or len(row) != 3 or not _paired_roster_id(row[0]):
                raise ValueError("Records require an ID and both scores.")
            key, a, b = row
            if key not in roster or key in scores:
                raise ValueError("Records must match their frozen roster exactly.")
            scores[key] = (_paired_binary64_units(a), _paired_binary64_units(b))
        if len(scores) != len(roster):
            raise ValueError("Records must match their frozen roster exactly.")
        return roster, scores

    cal_roster, cal = aligned(calibration, expected_calibration)
    query_roster, query = aligned(queries, expected_queries)
    if cal_roster.keys() & query_roster.keys() or set(cal_roster.values()) & set(query_roster.values()):
        raise ValueError("Calibration and query rows and groups must be disjoint.")
    n_plus_one = len(cal) + 1
    rank_limit = (alpha.numerator * n_plus_one) // alpha.denominator
    ordered = [sorted(pair[i] for pair in cal.values()) for i in range(2)]
    names = ("00", "01", "10", "11")
    cells = dict.fromkeys(names, 0)
    group_cells = {}
    for key, pair in query.items():
        a, b = (1 + bisect_right(ordered[i], pair[i]) <= rank_limit for i in range(2))
        cell = names[2 * a + b]
        cells[cell] += 1
        group_cells.setdefault(query_roster[key], dict.fromkeys(names, 0))[cell] += 1

    def report(counts):
        n = sum(counts.values())
        return {
            "n_queries": n, "cells": counts,
            "alert_rate_b_minus_a": Fraction(counts["01"] - counts["10"], n),
            "discordance_rate": Fraction(counts["01"] + counts["10"], n),
        }

    groups = {g: report(group_cells[g]) for g in sorted(group_cells)}
    return {
        "n_calibration": len(cal), "n_query_groups": len(groups), "pooled": report(cells),
        "per_group": groups,
        "equal_group_alert_rate_b_minus_a": (
            sum(g["alert_rate_b_minus_a"] for g in groups.values()) / len(groups)),
    }


def paired_group_mae_upper_tail(rows, *, expected_roster, tail_mass):
    """Describe the worst equal-group tail of paired B-minus-A MAE.

    Average each group's complete paired rows before sorting group effects.
    A strictly positive tail mean indicates higher B loss in the worst part
    of the declared group distribution. A fractional boundary group is
    weighted only by its remaining mass; when effects tie at the boundary
    the result is invariant to the choice of tied groups. This empirical
    tail statistic is not a confidence bound or a population percentile.
    """
    if type(tail_mass) is not Fraction or not 0 < tail_mass <= 1:
        raise ValueError("Tail mass must be an exact Fraction in (0, 1].")
    totals = {}
    for group, a, b in _paired_group_error_units(rows, expected_roster):
        entry = totals.setdefault(group, [0, 0])
        entry[0] += 1
        entry[1] += b - a
    unit = _BINARY64_QUANTUM_DENOMINATOR
    effects = sorted((Fraction(delta, n * unit) for n, delta in totals.values()), reverse=True)
    mass = len(effects) * tail_mass
    whole = mass.numerator // mass.denominator
    remainder = mass - whole
    tail_sum = sum(effects[:whole])
    if remainder:
        tail_sum += remainder * effects[whole]
    boundary = effects[whole if remainder else whole - 1]
    return {
        "n_rows": len(rows), "n_groups": len(effects), "tail_mass": tail_mass,
        "equal_group_mae_b_minus_a": sum(effects) / len(effects),
        "upper_tail_mean_mae_b_minus_a": tail_sum / mass,
        "boundary_mae_b_minus_a": boundary,
        "n_groups_above_boundary": sum(value > boundary for value in effects),
        "n_groups_at_boundary": sum(value == boundary for value in effects),
    }


def paired_group_bias_cancellation_audit(rows, *, expected_roster):
    """Separate signed residual bias from its cancellation across groups.

    Rows are (row ID, target, A prediction, B prediction), matched to an
    independently frozen (row ID, group ID) roster. Bias is prediction
    minus target. For row-mass and equal-group weighting, report the mean
    signed group bias and mean absolute group bias separately; the latter
    is not row-level MAE. Their difference after taking the absolute value
    of the signed mean is a nonnegative cancellation gap. All quantities
    are exact for represented binary64 inputs. This is descriptive, not
    evidence of calibration, group independence or a population effect.
    """
    groups = {}
    for group, a, b in _paired_group_residual_units(rows, expected_roster):
        entry = groups.setdefault(group, [0, 0, 0])
        entry[0] += 1
        entry[1] += a
        entry[2] += b
    unit = _BINARY64_QUANTUM_DENOMINATOR
    details = {}
    for group, (n, a, b) in sorted(groups.items()):
        bias_a, bias_b = Fraction(a, n * unit), Fraction(b, n * unit)
        details[group] = {"n_rows": n, "a": bias_a, "b": bias_b, "b_minus_a": bias_b - bias_a}

    def report(row_mass):
        den = len(rows) if row_mass else len(groups)
        def model(key):
            weighted = [(g[key], g["n_rows"] if row_mass else 1) for g in details.values()]
            signed = sum(value * weight for value, weight in weighted) / den
            magnitude = sum(abs(value) * weight for value, weight in weighted) / den
            return {"signed_bias": signed, "mean_absolute_group_bias": magnitude,
                    "cancellation_gap": magnitude - abs(signed)}
        a, b = map(model, ("a", "b"))
        return {"a": a, "b": b, "b_minus_a": {key: b[key] - a[key] for key in a}}

    return {"n_rows": len(rows), "n_groups": len(groups), "per_group": details,
            "row_mass": report(True), "equal_group": report(False)}


def paired_mae_held_label_offset_oracle(rows, *, expected_roster):
    """Quantify the in-sample advantage of forbidden held-label refitting.

    On a complete frozen (row ID, group ID) roster, compare unchanged forecasts
    to corrections fitted on those SAME held labels: one additive constant for
    all rows, or a separate constant for every group. Both use row-weighted
    MAE on the same roster. These post-hoc minima are descriptive lower bounds
    for the specified offset families, never scores of a deployable model.
    Fitted offsets are deliberately not returned. Calculations are exact for
    represented binary64 inputs; an L1 minimizer is the lower residual median.
    """
    groups = {}
    for group, a, b in _paired_group_residual_units(rows, expected_roster):
        entry = groups.setdefault(group, ([], []))
        entry[0].append(a)
        entry[1].append(b)

    def oracle_loss(residuals):
        values = sorted(residuals)
        median = values[(len(values) - 1) // 2]
        return sum(abs(value - median) for value in values)

    denominator = len(rows) * _BINARY64_QUANTUM_DENOMINATOR
    def model(column):
        per_group = [group[column] for group in groups.values()]
        flat = [value for group in per_group for value in group]
        native = Fraction(sum(map(abs, flat)), denominator)
        global_oracle = Fraction(oracle_loss(flat), denominator)
        group_oracle = Fraction(sum(map(oracle_loss, per_group)), denominator)
        return {"native_mae": native, "held_global_offset_oracle_mae": global_oracle,
                "held_group_offset_oracle_mae": group_oracle,
                "additional_group_refit_advantage": global_oracle - group_oracle}

    a, b = map(model, (0, 1))
    return {"n_rows": len(rows), "n_groups": len(groups), "a": a, "b": b,
            "b_minus_a": {key: b[key] - a[key] for key in a}}


def paired_window_slope_mae(rows, *, expected_roster, expected_times=None):
    """Score exact change per elapsed time for paired two-endpoint forecasts.

    Rows contain (window ID, start time, end time, observed start, observed
    end, A start, A end, B start, B end). Both models must use the same
    units, targets, timestamps and windows. The independently frozen roster
    contains (window ID, group ID); use only forecasts created at the agreed
    forecast origin. Slope MAE is descriptive, discounts a common intercept
    within a window and does not assume windows are independent. Error on
    the levels remains a different metric.

    Supply an independently frozen dictionary of window ID to (start time,
    end time) as expected_times to bind both timestamps exactly. Without it
    the roster checks identity only and the score trusts the supplied times.
    Use one clock and time unit; integer and float spellings of the same
    exactly representable value compare equally.
    """
    if not all(map(_bounded_paired_sequence, (rows, expected_roster))):
        raise ValueError("Rows and expected roster must be bounded nonempty sequences.")
    roster, seen, groups = {}, set(), {}
    for entry in expected_roster:
        if type(entry) is not tuple or len(entry) != 2 or not all(map(_paired_roster_id, entry)):
            raise ValueError("Frozen roster entries require valid (window ID, group ID) tuples.")
        key, group = entry
        if key in roster:
            raise ValueError("Frozen window IDs must be unique.")
        roster[key] = group
    frozen = None
    if expected_times is not None:
        if type(expected_times) is not dict or len(expected_times) != len(roster):
            raise ValueError("Expected times must cover the complete frozen window roster.")
        frozen = {}
        for key, pair in expected_times.items():
            if (not _paired_roster_id(key) or key not in roster
                    or type(pair) is not tuple or len(pair) != 2):
                raise ValueError("Expected times require a (start, end) tuple for each frozen window.")
            start, end = map(_paired_binary64_units, pair)
            if end <= start:
                raise ValueError("The frozen window time must increase strictly.")
            frozen[key] = (start, end)
    for row in rows:
        if type(row) is not tuple or len(row) != 9 or not _paired_roster_id(row[0]):
            raise ValueError("Each row requires a window ID, two times and three endpoint pairs.")
        key = row[0]
        if key not in roster or key in seen:
            raise ValueError("Rows must match the frozen window roster exactly.")
        seen.add(key)
        start, end = map(_paired_binary64_units, row[1:3])
        if frozen is not None and (start, end) != frozen[key]:
            raise ValueError("Observed endpoints must match the frozen window times exactly.")
        y0, y1, a0, a1, b0, b1 = map(_paired_binary64_units, row[3:])
        elapsed = end - start
        if elapsed <= 0:
            raise ValueError("The window time must increase strictly.")
        observed = y1 - y0
        item = groups.setdefault(roster[key], [0, Fraction(), Fraction()])
        item[0] += 1
        item[1] += Fraction(abs(a1 - a0 - observed), elapsed)
        item[2] += Fraction(abs(b1 - b0 - observed), elapsed)
    if len(seen) != len(roster):
        raise ValueError("Rows must match the frozen window roster exactly.")

    def summarize(a, b):
        return {"a_slope_mae": a, "b_slope_mae": b, "slope_mae_b_minus_a": b - a}

    return {
        "n_windows": len(seen),
        "n_groups": len(groups),
        "micro": summarize(*(sum(g[i] for g in groups.values()) / len(rows) for i in (1, 2))),
        "equal_group": summarize(*(sum(g[i] / g[0] for g in groups.values()) / len(groups)
                                   for i in (1, 2))),
    }


def paired_fixed_lower_cutoff_tie_audit(rows, *, expected_roster, cutoff_a, cutoff_b,
                                        report_disagreement=False):
    """Audit outcome-free boundary sensitivity at two externally fixed cutoffs.

    Records are (row ID, score A, score B) with a separately frozen (row ID,
    group ID) roster. Quantities are compared at represented binary64
    precision. Strict alerts use score < cutoff; inclusive alerts use <=.
    Neither outcomes nor calibration inputs are accepted. The two policies
    are descriptive counterfactuals, not estimated alert accuracy or a
    recommendation to change the cutoff or its operational policy.

    Opt in to exact paired disagreement rates for all four choices of
    one global tie policy per model. Equal-group rates give each group
    the same weight under each common scenario, then take extrema over
    scenarios; they do not allow the policy to vary across groups.
    """
    if type(report_disagreement) is not bool:
        raise ValueError("report_disagreement must be boolean.")
    if (not _bounded_paired_sequence(rows)
            or any(type(row) is not tuple or len(row) != 3 for row in rows)):
        raise ValueError("Rows require an ID and two finite scores on a bounded nonempty roster.")
    a_cut, b_cut = map(_paired_binary64_units, (cutoff_a, cutoff_b))
    # The common zero anchor reuses the exact validated numeric/roster contract.
    triples = [(key, 0, a, b) for key, a, b in rows]
    cells = {}
    for group, a, b in _paired_group_residual_units(triples, expected_roster):
        # Index 0 means below, 1 equal, and 2 above.
        i = 0 if a < a_cut else 1 if a == a_cut else 2
        j = 0 if b < b_cut else 1 if b == b_cut else 2
        cells.setdefault(group, [0] * 9)[3 * i + j] += 1

    def report(table):
        n = sum(table)
        def policy(bound_a, bound_b):
            binary = dict.fromkeys(("00", "01", "10", "11"), 0)
            for k, count in enumerate(table):
                i, j = divmod(k, 3)
                binary[f"{int(i <= bound_a)}{int(j <= bound_b)}"] += count
            return {"cells": binary,
                    "alert_rate_b_minus_a": Fraction(binary["01"] - binary["10"], n)}

        a_tied, b_tied = sum(table[3:6]), sum(table[1::3])
        strict = policy(0, 0)
        strict_net = strict["alert_rate_b_minus_a"]
        result = {
            "n_rows": n,
            "below_equal_above_table": tuple(tuple(table[k:k + 3]) for k in (0, 3, 6)),
            "a_tie_fraction": Fraction(a_tied, n),
            "b_tie_fraction": Fraction(b_tied, n),
            "strict": strict,
            "inclusive": policy(1, 1),
            "separate_tie_policy_alert_rate_b_minus_a_bounds": (
                strict_net - Fraction(a_tied, n), strict_net + Fraction(b_tied, n)),
        }
        if report_disagreement:
            scenarios = {}
            for ai, a_name in enumerate(("strict", "inclusive")):
                for bi, b_name in enumerate(("strict", "inclusive")):
                    binary = policy(ai, bi)["cells"]
                    scenarios[f"a_{a_name}_b_{b_name}"] = Fraction(binary["10"] + binary["01"], n)
            result["disagreement"] = summarize(scenarios)
        return result

    def summarize(scenarios):
        return {
            "rates_by_global_policy": scenarios,
            "sharp_rate_bounds": (min(scenarios.values()), max(scenarios.values())),
        }

    per_group = {group: report(cells[group]) for group in sorted(cells)}
    result = {
        "n_rows": len(rows), "n_groups": len(cells),
        "pooled": report([sum(table[k] for table in cells.values()) for k in range(9)]),
        "per_group": per_group,
    }
    if report_disagreement:
        rates = [group["disagreement"]["rates_by_global_policy"] for group in per_group.values()]
        result["equal_group_disagreement"] = summarize({
            scenario: sum(group[scenario] for group in rates) / len(rates)
            for scenario in rates[0]
        })
    return result


def bound_monotone_selective_cost(
    *, cohort_size: int, selected_size: int, baseline_failures: int,
    selected_baseline_failures: int, pooled_prevented: int,
    action_cost: Fraction | int, failure_cost: Fraction | int = 1,
    compare_alternatives: bool = False,
) -> dict:
    """Return exact finite-cohort policy cost differences relative to no action.

    All counts describe the same roster and endpoint. The selected subset is
    fixed before outcomes. The pooled count means failures prevented on that
    roster by acting on everyone, not a different sample's observed count or a
    randomized trial's effect estimate. Assume action cannot cause a failure
    and one unit's outcome does not depend on actions assigned to others.
    These inputs/assumptions are supplied, not estimated or verified here.

    Costs are exact integers/rationals per action and per failure. Negative
    differences favor the policy over never acting. Bounds are sharp under
    the stated assumptions, with ties reported separately. This is neither
    a confidence interval nor evidence that intervention works.

    Opt in to sharp comparisons with blanket action and with the expected
    cost of a uniformly random (outcome-blind) subset of the same size. The
    latter is not a bound against each realized random subset.
    """
    counts = (cohort_size, selected_size, baseline_failures,
              selected_baseline_failures, pooled_prevented)
    if any(type(value) is not int or value < 0 for value in counts) or cohort_size == 0:
        raise ValueError("Counts must be nonnegative integers and the cohort must be nonempty.")
    unselected_failures = baseline_failures - selected_baseline_failures
    if (selected_size > cohort_size or selected_baseline_failures > selected_size
            or not 0 <= unselected_failures <= cohort_size - selected_size
            or pooled_prevented > baseline_failures):
        raise ValueError("Incompatible counts for the same frozen cohort.")
    low = max(0, pooled_prevented - unselected_failures)
    high = min(pooled_prevented, selected_baseline_failures)
    return {"selected_prevented": (low, high), **_selective_cost_summary(
        cohort_size, selected_size, pooled_prevented, low, high, action_cost, failure_cost,
        compare_alternatives)}


def _policy_cost_ranking(best, worst):
    return (
        "always_lower" if worst < 0 else "always_higher" if best > 0 else
        "tie" if best == worst == 0 else "strict_reversal_possible" if best < 0 < worst else
        "lower_or_tie" if best < 0 else "higher_or_tie"
    )


def _selective_cost_summary(cohort_size, selected_size, pooled_prevented, low, high,
                            action_cost, failure_cost, compare_alternatives):
    if type(compare_alternatives) is not bool:
        raise ValueError("compare_alternatives must be boolean.")
    if (type(action_cost) not in (int, Fraction) or type(failure_cost) not in (int, Fraction)
            or action_cost < 0 or failure_cost <= 0):
        raise ValueError("Require exact nonnegative action cost and positive failure cost.")

    def difference(n_action, n_prevented):
        return Fraction(n_action * action_cost - n_prevented * failure_cost, cohort_size)

    best, worst = difference(selected_size, high), difference(selected_size, low)
    blanket = difference(cohort_size, pooled_prevented)
    blind_expected = difference(
        selected_size, Fraction(selected_size * pooled_prevented, cohort_size))
    report = {
        "selective_minus_never": (best, worst),
        "blanket_minus_never": blanket,
        "blind_same_budget_minus_never_expected": blind_expected,
        "selective_ranking": _policy_cost_ranking(best, worst),
    }
    if compare_alternatives:
        # Both baselines are point-identified in every admissible completion.
        # Subtracting a constant preserves attainable endpoints. In the blind
        # comparison, the identical per-unit action costs cancel exactly.
        against_blanket = (best - blanket, worst - blanket)
        against_blind = (best - blind_expected, worst - blind_expected)
        report.update(
            selective_minus_blanket=against_blanket,
            selective_minus_blind_same_budget_expected=against_blind,
            selective_vs_blanket_ranking=_policy_cost_ranking(*against_blanket),
            selective_vs_blind_same_budget_expected_ranking=_policy_cost_ranking(*against_blind),
        )
    return report


def bound_signed_selective_cost(
    *, cohort_size: int, selected_size: int, baseline_failures: int,
    selected_baseline_failures: int, pooled_net_prevented: int,
    action_cost: Fraction | int, failure_cost: Fraction | int = 1,
    compare_alternatives: bool = False,
    max_induced_failures: int | None = None,
) -> dict:
    """Bound same-cohort selective policy cost when action may also harm.

    The independently established pooled *net* prevented count under blanket
    action may be negative. It equals gross prevented minus induced failures,
    not a fitted risk or a population-average treatment effect. The optional
    cap bounds the total number of induced failures in that exact cohort,
    not its net loss. `None` imposes no cap beyond the binary outcome itself.
    Without interference, subgroup net values sum to the pooled count and
    each subgroup net is bounded by its untreated successes and failures.
    Returned rational cost differences are sharp under these declarations,
    are per cohort member, and do not provide sampling uncertainty.
    With ``compare_alternatives=True``, also compare with blanket and with
    the expected uniform same-budget cost; see the monotone counterpart.
    """
    counts = (cohort_size, selected_size, baseline_failures, selected_baseline_failures)
    if any(type(value) is not int or value < 0 for value in counts) or cohort_size == 0:
        raise ValueError("Counts must be nonnegative integers and the cohort must be nonempty.")
    unsel_size = cohort_size - selected_size
    unsel_fail = baseline_failures - selected_baseline_failures
    if (selected_size > cohort_size or selected_baseline_failures > selected_size
            or not 0 <= unsel_fail <= unsel_size):
        raise ValueError("Incompatible counts for the same frozen cohort.")
    sel_ok, unsel_ok = selected_size - selected_baseline_failures, unsel_size - unsel_fail
    cap = sel_ok + unsel_ok if max_induced_failures is None else max_induced_failures
    net = pooled_net_prevented
    if type(cap) is not int or not 0 <= cap <= sel_ok + unsel_ok:
        raise ValueError("Induced failure cap must be an integer within baseline successes.")
    if type(net) is not int or not -cap <= net <= baseline_failures:
        raise ValueError("Pooled net prevention is incompatible with baseline counts or harm cap.")

    # For candidate subgroup net x, the least induced failures needed are
    # max(0,-x) + max(0,x-net). Since net >= -cap, that sum <= cap iff
    # -cap <= x <= net+cap. Intersect with both subgroup support intervals.
    low = max(-sel_ok, net - unsel_fail, -cap)
    high = min(selected_baseline_failures, net + unsel_ok, net + cap)
    return {"selected_net_prevention": (low, high), **_selective_cost_summary(
        cohort_size, selected_size, net, low, high, action_cost, failure_cost,
        compare_alternatives)}


def bound_paired_two_stage_policy_cost(
    *, loss_bounds: dict, policy_a: dict, policy_b: dict,
    per_action_cost: Fraction | int = 0,
) -> dict:
    """Sharp B−A cost sensitivity for two mixtures of the same four histories.

    A in histories AA/AB/BA/BB means action; B means sham. All four
    closed loss intervals must describe the same target cohort, endpoint,
    and assessment clock. Mixtures are exact ex-ante weights on whole
    histories, not individualized treatment rules or observed arm fractions.
    Add action cost only when it is not already in terminal loss. No
    dependence restriction across the four unknown means is imposed; the
    two policies share each history's unknown mean. This is not an estimate,
    an identification result from observed arms, or a confidence interval.
    """
    histories = ("AA", "AB", "BA", "BB")
    required = set(histories)

    def exact(v):
        return type(v) in (int, Fraction)

    for mapping in (loss_bounds, policy_a, policy_b):
        if type(mapping) is not dict or mapping.keys() != required:
            raise ValueError("Supply the four exact histories AA, AB, BA and BB.")
    if not exact(per_action_cost) or per_action_cost < 0:
        raise ValueError("Action cost must be an exact nonnegative rational.")
    for policy in (policy_a, policy_b):
        if (any(not exact(v) or v < 0 for v in policy.values())
                or sum(policy.values()) != 1):
            raise ValueError("Policy weights must be exact and nonnegative, summing to one.")
    lo = hi = resource = Fraction(0)
    contributing = cancelled = tied_cells = 0
    for history in histories:
        interval = loss_bounds[history]
        if (type(interval) is not tuple or len(interval) != 2
                or not all(map(exact, interval)) or interval[0] > interval[1]):
            raise ValueError("History loss intervals require ordered exact rational endpoints.")
        left, right = interval
        gap = policy_b[history] - policy_a[history]
        resource += gap * history.count("A") * per_action_cost
        if left != right:
            contributing += bool(gap)
            cancelled += gap == 0 and policy_a[history] > 0
            tied_cells += gap == 0 and policy_a[history] == 0
        first, last = gap * left, gap * right
        lo += min(first, last)
        hi += max(first, last)
    return {
        "cost_b_minus_a": (lo + resource, hi + resource),
        "action_cost_b_minus_a": resource,
        "varying_histories_with_nonzero_contrast": contributing,
        "varying_histories_cancelled": cancelled,
        "varying_histories_unused": tied_cells,
    }


def diagnose_assignment_delivery_contrast(
    *, sham_arm: tuple, command_arm: tuple, direct_loss_contrast_bounds=None,
) -> dict:
    """Separate exact assignment loss from achieved-action sensitivity.

    Each arm declares (attempted, delivered, total_loss) for the same endpoint,
    decision horizon, and prior-history population. Totals include all
    randomly assigned attempts, not just valid deliveries. Fixed aggregate
    counts do not certify randomization, no interference, a first-stage
    population effect, or any other identification condition.

    If a caller supplies exact lower/upper bounds on the additive *mean*
    direct loss contrast (command minus sham), divide the residual assignment
    loss by a positive observed delivery contrast. The result is a
    conditional algebraic sensitivity of a Wald ratio, not a causal estimate
    or confidence interval. No exclusion restriction is imposed by default.
    """
    def exact(v):
        return type(v) in (int, Fraction)

    for arm in (sham_arm, command_arm):
        if type(arm) is not tuple or len(arm) != 3:
            raise ValueError("Each arm requires (attempted, delivered, total loss).")
        n, done, loss = arm
        if (type(n) is not int or type(done) is not int or n <= 0
                or not 0 <= done <= n or not exact(loss)):
            raise ValueError("Each arm requires positive attempts, valid deliveries and exact total loss.")
    if direct_loss_contrast_bounds is not None:
        bounds = direct_loss_contrast_bounds
        if (type(bounds) is not tuple or len(bounds) != 2
                or not all(map(exact, bounds)) or bounds[0] > bounds[1]):
            raise ValueError("Direct loss bounds require two ordered exact rational endpoints.")
    s, c = sham_arm, command_arm
    itt = Fraction(c[2], c[0]) - Fraction(s[2], s[0])
    delivery = Fraction(c[1], c[0]) - Fraction(s[1], s[0])
    sensitivity = None
    if delivery > 0 and direct_loss_contrast_bounds is not None:
        lower, upper = direct_loss_contrast_bounds
        sensitivity = ((itt - upper) / delivery, (itt - lower) / delivery)
    return {"assignment_loss_command_minus_sham": itt,
            "delivery_rate_command_minus_sham": delivery,
            "conditional_scaled_residual_bounds": sensitivity}


def summarize_cluster_saturation_losses(blocks, *, expected_plan):
    """Descriptive two-saturation comparison with equal physical-block weighting.

    The independently frozen plan maps each block ID to (attempted size,
    count assigned action). Observed entries are (block ID, observed action count,
    observed sham count, action loss sum, sham loss sum), on a common endpoint. Exactly two distinct interior
    assignment fractions are required so both statuses are observed in
    every block. All attempts contribute; actual delivery is not a filter.
    This verifies roster/assignment declarations, not randomization, physical
    interference boundaries, causal effects, or standard errors.
    """
    if type(expected_plan) is not dict or not _bounded_paired_sequence(blocks):
        raise ValueError("Supply bounded observations and an independent block plan.")
    if len(expected_plan) != len(blocks) or not expected_plan:
        raise ValueError("Observed blocks must match the complete frozen plan.")
    planned = {}
    for block, spec in expected_plan.items():
        if (not _paired_roster_id(block) or type(spec) is not tuple or len(spec) != 2
                or any(type(v) is not int for v in spec) or not 0 < spec[1] < spec[0]):
            raise ValueError("Plan requires block IDs and two nonempty assignment statuses.")
        planned[block] = spec
    if len({Fraction(a, n) for n, a in planned.values()}) != 2:
        raise ValueError("Plan requires exactly two distinct interior assignment fractions.")

    seen, groups = set(), {}
    for row in blocks:
        if (type(row) is not tuple or len(row) != 5 or not _paired_roster_id(row[0])
                or any(type(n) is not int for n in row[1:3])
                or any(type(loss) not in (int, Fraction) for loss in row[3:])):
            raise ValueError("Observed blocks require an ID, exact counts and exact loss sums.")
        block, action_n, sham_n, action_sum, sham_sum = row
        if block not in planned or block in seen:
            raise ValueError("Observed blocks must match the complete frozen plan exactly.")
        seen.add(block)
        n, a = planned[block]
        if (action_n, sham_n) != (a, n-a):
            raise ValueError("Observed status counts must match all planned attempts.")
        fraction = Fraction(a, n)
        combined = (Fraction(action_sum, a), Fraction(sham_sum, n-a),
                    Fraction(action_sum + sham_sum, n))
        groups.setdefault(fraction, []).append(combined)

    def summarize(fraction, rows):
        a, b, total = (sum(values) / len(rows) for values in zip(*rows))
        return {"assignment_fraction": fraction, "n_blocks": len(rows),
                "action_mean": a, "sham_mean": b, "overall_mean": total,
                "action_minus_sham": a - b}

    low, high = [summarize(p, groups[p]) for p in sorted(groups)]
    return {"low": low, "high": high,
            "high_minus_low_sham": high["sham_mean"] - low["sham_mean"],
            "high_minus_low_overall": high["overall_mean"] - low["overall_mean"]}


def audit_fixed_budget_joint_allocations(observations, *, expected_roster):
    """Describe spread and concentrated policies in independent physical units.

    The frozen roster maps unit IDs to (policy, {block: (attempts, actions)}).
    Policies use one common sorted *attempted-size* shape; the spread vector
    must be more even in terms of cumulative assignment counts, after sorting
    counts descending. All units must share the same attempt and action totals.
    Unlike comparison by a block's own arm, the whole unit's loss includes all
    blocks and all attempts. The result does not establish independent physical
    units, randomization, delivery, or a causal estimate.
    """
    if (type(expected_roster) is not dict or not _bounded_paired_sequence(observations)
            or not expected_roster or len(expected_roster) != len(observations)):
        raise ValueError("Observed units must match a bounded nonempty frozen roster.")
    from itertools import accumulate

    plan = {}
    vectors = {}
    sizes, budget = None, None
    seen_blocks = set()
    for unit, design in expected_roster.items():
        if (not _paired_roster_id(unit) or type(design) is not tuple or len(design) != 2
                or type(design[0]) is not str or design[0] not in ("spread", "concentrated")
                or type(design[1]) is not dict or not 2 <= len(design[1]) <= 10000
                or len(seen_blocks) + len(design[1]) > 100000):
            raise ValueError("Frozen units require a known policy and bounded physical blocks.")
        policy, blocks = design
        for block, counts in blocks.items():
            if (not _paired_roster_id(block) or block in seen_blocks
                    or type(counts) is not tuple or len(counts) != 2
                    or any(type(v) is not int for v in counts)
                    or not 1 <= counts[0] <= 1000000 or not 0 <= counts[1] <= counts[0]):
                raise ValueError("Frozen physical blocks must be unique with valid all-attempt counts.")
            seen_blocks.add(block)
        shape = tuple(sorted(v[0] for v in blocks.values()))
        if shape[0] != shape[-1]:
            raise ValueError("Equal-size blocks are required for comparing counts rather than rates.")
        actions = tuple(sorted((v[1] for v in blocks.values()), reverse=True))
        this_budget = sum(actions)
        if sizes is None:
            sizes, budget = shape, this_budget
        if shape != sizes or this_budget != budget or not 0 < this_budget < sum(shape):
            raise ValueError("Both policies require matching block shape and a common interior budget.")
        if vectors.setdefault(policy, actions) != actions:
            raise ValueError("Every unit in a policy must follow its frozen allocation shape.")
        plan[unit] = (policy, dict(blocks))
    if set(vectors) != {"spread", "concentrated"}:
        raise ValueError("Both joint allocation policies must be observed.")
    gaps = tuple(c - s for s, c in zip(accumulate(vectors["spread"]),
                                       accumulate(vectors["concentrated"])))
    if min(gaps) < 0 or max(gaps) <= 0:
        raise ValueError("Concentrated allocation must strictly majorize spread allocation.")

    seen = set()
    sums = {"spread": [], "concentrated": []}
    for row in observations:
        if (type(row) is not tuple or len(row) != 2 or not _paired_roster_id(row[0])
                or row[0] not in plan or row[0] in seen or type(row[1]) is not dict):
            raise ValueError("Observed units must match the frozen roster exactly.")
        unit, blocks = row
        seen.add(unit)
        policy, expected = plan[unit]
        if len(blocks) != len(expected) or any(type(b) is not str or b not in expected for b in blocks):
            raise ValueError("Observed physical blocks must match all frozen blocks.")
        total = Fraction(0)
        for b, result in blocks.items():
            if (type(result) is not tuple or len(result) != 3
                    or any(type(n) is not int for n in result[:2])
                    or result[:2] != expected[b] or type(result[2]) not in (int, Fraction)):
                raise ValueError("Observed block counts must include all intended attempts and actions.")
            total += result[2]
        sums[policy].append(total)
    means = {p: sum(losses) / len(losses) for p, losses in sums.items()}
    return {"actions_per_unit": budget, "attempts_per_unit": sum(sizes),
            "n_units": {p: len(losses) for p, losses in sums.items()},
            "mean_unit_loss": means,
            "spread_minus_concentrated_mean_unit_loss": means["spread"] - means["concentrated"]}


def bound_assigned_loss_with_missing_attempts(rows, *, expected_assignment, loss_support):
    """Bound all-attempt B-minus-A loss without filtering on observation.

    The independent frozen roster maps each attempted unit ID to "A"/"B".
    Each row is (unit ID, observed exact loss or None); a missing value still
    requires its row. The common exact loss_support is a closed endpoint
    range fixed independently of these observations. Observed zeros are not
    missing. Endpoints are sharp over unrestricted missing values in this
    support. This is a finite-roster contrast, not a population interval or
    a guarantee that the endpoint support or assignments are scientifically valid.
    """
    exact = (int, Fraction)
    if (type(loss_support) is not tuple or len(loss_support) != 2
            or any(type(x) not in exact for x in loss_support)
            or loss_support[0] > loss_support[1]):
        raise ValueError("Declare ordered exact loss support endpoints.")
    if (type(expected_assignment) is not dict or not _bounded_paired_sequence(rows)
            or not expected_assignment or len(rows) != len(expected_assignment)):
        raise ValueError("Supply exactly one row for every frozen assignment.")
    low, high = loss_support
    stats = {"A": [0, 0, Fraction(0)], "B": [0, 0, Fraction(0)]}
    pending = {}
    for unit, arm in expected_assignment.items():
        if not _paired_roster_id(unit) or type(arm) is not str or arm not in stats:
            raise ValueError("Frozen assignments require valid unique unit IDs and A/B labels.")
        pending[unit] = arm
        stats[arm][0] += 1
    if not all(n for n, _, _ in stats.values()):
        raise ValueError("The frozen roster must contain both assignment arms.")
    for row in rows:
        if (type(row) is not tuple or len(row) != 2
                or not _paired_roster_id(row[0]) or row[0] not in pending):
            raise ValueError("Supply exactly one row for every frozen assignment.")
        unit, value = row
        s = stats[pending.pop(unit)]
        if value is not None:
            if type(value) not in exact or not low <= value <= high:
                raise ValueError("Observed loss must be exact and inside the declared support.")
            s[1] += 1
            s[2] += value
    reports = {}
    for arm, (n, observed, total) in stats.items():
        missing = n - observed
        reports[arm] = {
            "attempted": n, "observed": observed, "missing": missing,
            "observed_mean": total / observed if observed else None,
            "all_attempt_mean_bounds": ((total + low * missing) / n,
                                        (total + high * missing) / n),
        }
    a, b = reports["A"], reports["B"]
    al, ah = a["all_attempt_mean_bounds"]
    bl, bh = b["all_attempt_mean_bounds"]
    observed_delta = (b["observed_mean"] - a["observed_mean"]
                      if a["observed"] and b["observed"] else None)
    return {"arms": reports, "observed_only_b_minus_a": observed_delta,
            "all_attempt_b_minus_a_bounds": (bl - ah, bh - al)}


def bound_standardized_assignment_loss(
    rows, *, expected_assignment, loss_support_by_stratum, target_weights,
):
    """Bound standardized B-minus-A loss with explicit missing assigned outcomes.

    Each unit maps to (frozen preassignment stratum ID, "A"/"B"); rows contain
    (unit, observed exact loss or None). Supports and target weights are exact
    and fixed independently of the observed outcomes. Every positive-weight
    stratum must have attempts in both arms and every declared attempt must be
    present. Compute finite-roster endpoints on a common target mixture, not
    a confidence interval or a guarantee of adequate support or randomization.
    """
    exact = (int, Fraction)
    if (type(expected_assignment) is not dict or not _bounded_paired_sequence(rows)
            or not expected_assignment or len(expected_assignment) != len(rows)):
        raise ValueError("Supply exactly one row per frozen assignment.")
    if (type(loss_support_by_stratum) is not dict or type(target_weights) is not dict
            or not 1 <= len(target_weights) <= 10000
            or len(loss_support_by_stratum) != len(target_weights)):
        raise ValueError("Supply one exact support and target weight per stratum.")
    weights = {}
    supports = {}
    for stratum, weight in target_weights.items():
        if not _paired_roster_id(stratum) or type(weight) not in exact or not 0 < weight <= 1:
            raise ValueError("Target weights require unique stratum IDs and positive exact fractions.")
        weights[stratum] = Fraction(weight)
    if sum(weights.values()) != 1:
        raise ValueError("Frozen target weights must sum exactly to one.")
    for stratum, support in loss_support_by_stratum.items():
        if (not _paired_roster_id(stratum) or stratum not in weights or type(support) is not tuple
                or len(support) != 2 or any(type(x) not in exact for x in support)
                or support[0] > support[1]):
            raise ValueError("Each target stratum requires independently declared ordered exact endpoints.")
        supports[stratum] = support

    plans = {s: {} for s in weights}
    pending = {}
    for unit, assigned in expected_assignment.items():
        if (not _paired_roster_id(unit) or type(assigned) is not tuple or len(assigned) != 2
                or not _paired_roster_id(assigned[0]) or assigned[0] not in plans
                or type(assigned[1]) is not str or assigned[1] not in ("A", "B")):
            raise ValueError("Frozen assignments require unit ID, target stratum and A/B label.")
        stratum, arm = assigned
        plans[stratum][unit] = arm
        pending[unit] = stratum
    if any(set(plan.values()) != {"A", "B"} for plan in plans.values()):
        raise ValueError("Every target stratum requires attempted units in both arms.")

    outcomes = {s: [] for s in weights}
    for row in rows:
        if (type(row) is not tuple or len(row) != 2 or not _paired_roster_id(row[0])
                or row[0] not in pending):
            raise ValueError("Supply exactly one row per frozen assignment.")
        outcomes[pending.pop(row[0])].append(row)

    reports = {}
    lower = upper = Fraction(0)
    for s, w in weights.items():
        summary = bound_assigned_loss_with_missing_attempts(
            outcomes[s], expected_assignment=plans[s], loss_support=supports[s])
        l, u = summary["all_attempt_b_minus_a_bounds"]
        lower += w * l
        upper += w * u
        reports[s] = {"target_weight": w, **summary}
    return {"strata": reports, "standardized_b_minus_a_bounds": (lower, upper)}


def compare_missing_loss_evidence_options(
    rows, *, expected_assignment, loss_support_by_stratum, target_weights,
    recover_units, narrower_supports,
):
    """Compare single evidence options by exact removal of bound width.

    All design inputs use the frozen contract of
    bound_standardized_assignment_loss. A recover option is one named
    presently missing unit, with its eventual value assumed observable in
    the frozen support. A narrower-support option is a candidate independent
    certified subset for both arms of a stratum, compatible with currently
    observed outcomes. The return only quantifies interval width changes.
    Validity of the narrower premise, direction, value of information or
    ability to perform recovery are not established here. Options are evaluated
    separately, never added across overlapping missing outcomes.
    """
    if ((not _bounded_paired_sequence(recover_units) and not (
            type(recover_units) in (list, tuple) and len(recover_units) == 0))
            or type(narrower_supports) is not dict
            or len(narrower_supports) > 10000):
        raise ValueError("Supply bounded recovery and support options.")
    summary = bound_standardized_assignment_loss(
        rows, expected_assignment=expected_assignment,
        loss_support_by_stratum=loss_support_by_stratum, target_weights=target_weights)
    lower, upper = summary["standardized_b_minus_a_bounds"]
    width = upper - lower
    values = dict(rows)
    observed_by_stratum = {}
    for unit, v in values.items():
        if v is not None:
            s, _ = expected_assignment[unit]
            if s not in observed_by_stratum:
                observed_by_stratum[s] = (v, v)
            else:
                a, b = observed_by_stratum[s]
                observed_by_stratum[s] = (min(a, v), max(b, v))

    recovery = {}
    for unit in recover_units:
        if (not _paired_roster_id(unit) or unit in recovery or unit not in values
                or values[unit] is not None):
            raise ValueError("Recovery options must be unique frozen units with missing loss.")
        s, arm = expected_assignment[unit]
        lo, hi = loss_support_by_stratum[s]
        group = summary["strata"][s]
        gain = group["target_weight"] * (hi - lo) / group["arms"][arm]["attempted"]
        recovery[unit] = {"width_removed": gain, "remaining_width": width-gain}
    support_options = {}
    exact = (int, Fraction)
    for s, p in narrower_supports.items():
        if (not _paired_roster_id(s) or s not in summary["strata"] or type(p) is not tuple
                or len(p) != 2 or any(type(t) not in exact for t in p)):
            raise ValueError("Support options require one exact interval for a known stratum.")
        lo, hi = loss_support_by_stratum[s]
        a, b = p
        if not lo <= a <= b <= hi:
            raise ValueError("A support option must be a subset of the frozen support.")
        if s in observed_by_stratum:
            obs_lo, obs_hi = observed_by_stratum[s]
            if not a <= obs_lo <= obs_hi <= b:
                raise ValueError("A support option conflicts with an observed outcome.")
        group = summary["strata"][s]
        missing_mass = sum(Fraction(t["missing"], t["attempted"])
                           for t in group["arms"].values())
        gain = group["target_weight"] * missing_mass * ((hi-lo)-(b-a))
        support_options[s] = {"width_removed": gain, "remaining_width": width-gain}

    return {"current_width": width, "recover_one": recovery, "narrow_one_stratum": support_options}


def summarize_two_policy_minimax_regret(loss_b_minus_a_bounds, *, fixed_b_premium=0):
    """Exact worst-case regret for two actions with a common loss endpoint.

    Supply closed exact bounds for B-minus-A loss and optionally B's fixed
    incremental cost in the same units (exclude it from the input bounds).
    Regret is relative to the better of A and B in each admissible state.
    Mixed regret, when reported, concerns randomized mean loss, not
    realized per-unit guarantees; choosing to mix is a separate design
    decision. No confidence, probability over states, or feasibility of
    randomization is implied. Interprets endpoints as attainable for
    these losses; if conservative, the result is an upper bound instead.
    """
    exact = (int, Fraction)
    if (type(loss_b_minus_a_bounds) is not tuple or len(loss_b_minus_a_bounds) != 2
            or any(type(v) not in exact for v in loss_b_minus_a_bounds)
            or loss_b_minus_a_bounds[0] > loss_b_minus_a_bounds[1]
            or type(fixed_b_premium) not in exact):
        raise ValueError("Supply ordered exact rational loss bounds and an exact premium.")
    lo, hi = (Fraction(v) + fixed_b_premium for v in loss_b_minus_a_bounds)
    risk_a, risk_b = max(Fraction(0), -lo), max(Fraction(0), hi)
    best = min(risk_a, risk_b)
    pure = tuple(a for a, risk in (("A", risk_a), ("B", risk_b)) if risk == best)
    if not risk_a and not risk_b:
        mix, mixed_risk = (Fraction(0), Fraction(1)), Fraction(0)
    else:
        p = risk_a / (risk_a + risk_b)
        mix, mixed_risk = (p, p), p * risk_b
    return {"cost_adjusted_b_minus_a_bounds": (lo, hi),
            "worst_regret_by_pure_policy": {"A": risk_a, "B": risk_b},
            "minimax_pure_policies": pure, "minimax_pure_regret": best,
            "minimax_mixed_b_probability_bounds": mix,
            "minimax_mixed_expected_regret": mixed_risk}


def summarize_coarsened_policy_evidence(
    base_loss_bounds, *, outcome_loss_sets, fixed_acquisition_cost=0,
):
    """Worst-case two-policy regret after any declared observable report.

    Each outcome maps to a nonempty sequence of exact closed B-minus-A loss
    intervals, possibly disconnected. Outcomes can overlap (the same loss
    can produce different reports) but their union must cover the whole
    frozen base interval. Include acquisition failures as observable outcomes;
    an uninformative failure carries the full base. Fixed nonnegative cost is
    in the endpoint units and counted once regardless of the chosen policy.
    The admissible loss sets are input premises, not inferred from retention
    rates. Results are worst case, not expected over the unknown outcomes.
    """
    base = summarize_two_policy_minimax_regret(base_loss_bounds)
    exact = (int, Fraction)
    if (type(fixed_acquisition_cost) not in exact or fixed_acquisition_cost < 0
            or type(outcome_loss_sets) is not dict or not 1 <= len(outcome_loss_sets) <= 10000):
        raise ValueError("Supply bounded observable outcomes and an exact nonnegative cost.")
    left, right = base["cost_adjusted_b_minus_a_bounds"]
    all_intervals = []
    outcomes = {}
    for name, loss_set in outcome_loss_sets.items():
        if not _paired_roster_id(name) or not _bounded_paired_sequence(loss_set):
            raise ValueError("Every observable outcome needs named closed loss intervals.")
        if len(all_intervals) + len(loss_set) > 100000:
            raise ValueError("The combined outcome loss sets are too large.")
        parts = []
        for interval in loss_set:
            if (type(interval) is not tuple or len(interval) != 2
                    or any(type(v) not in exact for v in interval)
                    or not left <= interval[0] <= interval[1] <= right):
                raise ValueError("All outcome intervals must be exact subsets of frozen loss support.")
            parts.append(interval)
        all_intervals.extend(parts)
        lo = min(p[0] for p in parts)
        hi = max(p[1] for p in parts)
        # The loss-regret function depends on extremal states, not on gaps
        # between them. Coverage, separately, must use every interval.
        outcomes[name] = summarize_two_policy_minimax_regret((lo, hi))
    merged = left
    for lo, hi in sorted(all_intervals):
        if lo > merged:
            raise ValueError("The observable outcomes leave a gap in frozen loss support.")
        merged = max(merged, hi)
    if merged != right:
        raise ValueError("The observable outcomes do not cover the full frozen loss support.")
    pure_key, mixed_key = "minimax_pure_regret", "minimax_mixed_expected_regret"
    pure = max(v[pure_key] for v in outcomes.values())
    mixed = max(v[mixed_key] for v in outcomes.values())
    cost = Fraction(fixed_acquisition_cost)
    return {"base": base, "outcomes": outcomes, "fixed_acquisition_cost": cost,
            "worst_resolved_pure_regret": pure, "worst_resolved_mixed_expected_regret": mixed,
            "pure_gain_net_of_cost": base[pure_key] - pure - cost,
            "mixed_gain_net_of_cost": base[mixed_key] - mixed - cost}


def bound_paired_verifier_outcomes(rows, *, expected_roster):
    """Bound B minus A verifier performance on the same frozen attempt traces.

    An observed row is (attempt_id, a_accepted_by_deadline,
    b_accepted_by_deadline, independently_valid_or_none). Both on-time
    decisions must be known even when physical validity is unobserved.
    Only compare shadow rules with an identical physical prefix and a common
    independent binary endpoint. Not appropriate if a verifier changes
    subsequent pulses or reads that may themselves change that endpoint.

    Each rate uses every frozen attempt, not only accepted/audited attempts.
    For a given missing shared endpoint, concordant decisions contribute
    zero to both contrasts. A discordant decision may contribute to either
    false or valid acceptance, never both. Contrast endpoints are sharp over
    unrestricted missing binary labels, not confidence or population bounds.
    """
    if (not _bounded_paired_sequence(rows) or not _bounded_paired_sequence(expected_roster)
            or len(rows) != len(expected_roster)):
        raise ValueError("Supply complete bounded rows and a separately frozen attempt roster.")
    if (not all(map(_paired_roster_id, expected_roster))
            or len(set(expected_roster)) != len(expected_roster)):
        raise ValueError("Frozen attempt IDs must be unique valid labels.")
    remaining = set(expected_roster)
    # Columns: known false accepts, known valid accepts, accepted with no label.
    policy = {"A": [0, 0, 0], "B": [0, 0, 0]}
    false_gap = valid_gap = a_only_missing = b_only_missing = concordant_missing = 0
    for row in rows:
        if type(row) is not tuple or len(row) != 4:
            raise ValueError("Each attempt needs two on-time decisions and a common endpoint.")
        key, a, b, valid = row
        if not _paired_roster_id(key) or key not in remaining:
            raise ValueError("Attempts must match the entire frozen roster exactly once.")
        if type(a) is not bool or type(b) is not bool or (valid is not None and type(valid) is not bool):
            raise ValueError("Decisions must be Boolean; an unaudited endpoint is None.")
        remaining.remove(key)
        column = 2 if valid is None else int(valid)
        policy["A"][column] += a
        policy["B"][column] += b
        d = int(b) - int(a)
        if valid is None:
            a_only_missing += d == -1
            b_only_missing += d == 1
            concordant_missing += d == 0
        elif valid:
            valid_gap += d
        else:
            false_gap += d

    n = len(rows)

    def rate(k):
        return Fraction(k, n)

    def bounds(k, downside, upside):
        return rate(k - downside), rate(k + upside)

    return {
        "attempt_count": n,
        "missing_endpoint": {"a_only_accept": a_only_missing, "b_only_accept": b_only_missing,
                             "concordant": concordant_missing},
        "by_policy": {
            name: {"accept_rate": rate(f + v + m),
                   "false_accept_rate_bounds": bounds(f, 0, m),
                   "valid_accept_rate_bounds": bounds(v, 0, m)}
            for name, (f, v, m) in policy.items()
        },
        "b_minus_a_accept_rate": rate(false_gap + valid_gap + b_only_missing - a_only_missing),
        "b_minus_a_false_accept_rate_bounds": bounds(false_gap, a_only_missing, b_only_missing),
        "b_minus_a_valid_accept_rate_bounds": bounds(valid_gap, a_only_missing, b_only_missing),
    }


def summarize_yoked_verifier_regimes(rows_by_unit, *, expected_blocks):
    """Separate read-schedule and evidence effects in a yoked verifier design.

    Each frozen block maps to ((sparse_unit, sparse_attempt_ids),
    (dense_unit, dense_attempt_ids)), where units and attempted IDs are
    globally unique, and both physical units in a block have the same
    number of planned attempts. Every block has equal weight.

    Sparse rows are (id, accepted_by_deadline, valid_or_none). Dense rows
    are (id, accepted_if_masked, accepted_if_visible, valid_or_none): both
    decisions use the identical physically measured dense trace and an
    independently observed common endpoint, with no feedback into reads.
    Masking means the same rule sees only the sparse-scheduled positions
    of the dense trace. All rates use the whole planned roster. The masked
    vs. sparse contrast can include changed values at shared positions,
    not only a change in failure counts.

    Bounds are sharp over unrestricted missing labels. Dense visibility's
    paired contrast cancels missing concordant endpoints. Estimate the net
    dense-visible vs. sparse contrast directly, not by adding intervals
    sharing dense-masked outcomes. Actual experimental isolation, common
    deadline, rule and assignment, and sampling uncertainty are external.
    """
    if (type(expected_blocks) is not dict or not 1 <= len(expected_blocks) <= 10_000
            or type(rows_by_unit) is not dict or len(rows_by_unit) != 2 * len(expected_blocks)):
        raise ValueError("Supply exactly two observed physical units per frozen block.")
    units, attempts = set(), set()
    designs = []
    for block, pair in expected_blocks.items():
        if not _paired_roster_id(block) or type(pair) is not tuple or len(pair) != 2:
            raise ValueError("Every block requires ordered sparse and dense physical units.")
        design = []
        for arm in pair:
            if type(arm) is not tuple or len(arm) != 2:
                raise ValueError("Each physical unit requires a frozen attempt roster.")
            unit, roster = arm
            if (not _paired_roster_id(unit) or unit in units or unit not in rows_by_unit
                    or not _bounded_paired_sequence(roster)):
                raise ValueError("Physical units must be unique with observed, bounded rosters.")
            for attempt in roster:
                if not _paired_roster_id(attempt) or attempt in attempts:
                    raise ValueError("Frozen attempt IDs must be globally unique.")
                attempts.add(attempt)
                if len(attempts) > 200_000:
                    raise ValueError("Combined frozen attempt rosters are too large.")
            units.add(unit)
            design.append(arm)
        if len(design[0][1]) != len(design[1][1]):
            raise ValueError("Sparse and dense units need equal planned attempts within each block.")
        designs.append(design)

    rate_keys = ("false_accept_rate_bounds", "valid_accept_rate_bounds")
    a_b_c = ("sparse", "dense_masked", "dense_visible")
    marginals = {k: [] for k in a_b_c}
    masked_visibility = []
    n_attempts = 0
    for (u_a, ids_a), (u_d, ids_d) in designs:
        sparse = rows_by_unit[u_a]
        if not _bounded_paired_sequence(sparse) or any(type(r) is not tuple or len(r) != 3 for r in sparse):
            raise ValueError("Sparse observations require an attempt, one decision and an endpoint.")
        a = bound_paired_verifier_outcomes(
            [(key, accept, accept, valid) for key, accept, valid in sparse],
            expected_roster=ids_a)["by_policy"]["A"]
        d = bound_paired_verifier_outcomes(rows_by_unit[u_d], expected_roster=ids_d)
        marginals["sparse"].append(a)
        marginals["dense_masked"].append(d["by_policy"]["A"])
        marginals["dense_visible"].append(d["by_policy"]["B"])
        masked_visibility.append({
            "accept_rate": d["b_minus_a_accept_rate"],
            **{key: d["b_minus_a_" + key] for key in rate_keys},
        })
        n_attempts += len(ids_a)

    def average(rows):
        n = len(rows)
        return {"accept_rate": sum(r["accept_rate"] for r in rows) / n,
                **{key: tuple(sum(r[key][i] for r in rows) / n for i in range(2))
                   for key in rate_keys}}

    result = {name: average(rows) for name, rows in marginals.items()}
    a, b, c = (result[name] for name in a_b_c)

    def subtract_across_units(later, earlier):
        return {"accept_rate": later["accept_rate"] - earlier["accept_rate"],
                **{key: (later[key][0] - earlier[key][1], later[key][1] - earlier[key][0])
                   for key in rate_keys}}

    return {"blocks": len(designs), "planned_attempts_per_regime": n_attempts,
            "by_regime": result,
            "schedule_dense_masked_minus_sparse": subtract_across_units(b, a),
            "evidence_dense_visible_minus_dense_masked": average(masked_visibility),
            "net_dense_visible_minus_sparse": subtract_across_units(c, a)}


def summarize_factorial_read_dispatch(observations, *, expected_blocks):
    """Exact all-attempt contrasts for two read schedules and dispatch delays.

    Each frozen block maps the four named cells (sparse_fast, sparse_hold,
    dense_fast, dense_hold) to distinct (physical_unit, planned_attempts)
    pairs. The four denominators must match within a block; blocks receive
    equal weight. One observed tuple per physical unit contains its ID,
    then counts for (valid, invalid, unknown terminal assay) among on-time
    accepts and those three counts among all other attempts, in that order.

    The hold is assigned after immutable acquisition and must not change
    either the physical read regime or the independent terminal assay. The
    assay contrast is a negative-control outcome for that premise; a
    small estimated contrast does not itself establish equivalence.
    Bounds are sharp over unrestricted unknown endpoint labels, not sampling
    confidence intervals. The function checks declarations, not isolation,
    timing, assignment, or delivery of the read and delay factors.
    """
    arms = ("sparse_fast", "sparse_hold", "dense_fast", "dense_hold")
    if (type(expected_blocks) is not dict or not expected_blocks
            or not _bounded_paired_sequence(observations)
            or len(observations) != len(expected_blocks) * len(arms)):
        raise ValueError("Supply four observations for each frozen factorial block.")
    roster, plans = {}, []
    for block, plan in expected_blocks.items():
        if not _paired_roster_id(block) or type(plan) is not dict or plan.keys() != set(arms):
            raise ValueError("Every block requires the four fixed read-by-dispatch cells.")
        ids, attempts = [], set()
        for arm in arms:
            entry = plan[arm]
            if type(entry) is not tuple or len(entry) != 2:
                raise ValueError("A cell requires a physical unit and planned attempt count.")
            unit, n = entry
            if (not _paired_roster_id(unit) or unit in roster
                    or type(n) is not int or not 1 <= n <= 1_000_000):
                raise ValueError("Physical unit IDs must be globally unique with valid counts.")
            roster[unit] = n
            ids.append(unit)
            attempts.add(n)
        if len(attempts) != 1:
            raise ValueError("Cells within a block require equal planned attempts.")
        plans.append(tuple(ids))

    rates = {}
    for row in observations:
        if type(row) is not tuple or len(row) != 7:
            raise ValueError("Every unit needs the two complete three-status counts.")
        unit, av, ai, au, nv, ni, nu = row
        counts = row[1:]
        if (not _paired_roster_id(unit) or unit not in roster or unit in rates
                or any(type(x) is not int or x < 0 for x in counts)
                or sum(counts) != roster[unit]):
            raise ValueError("Observed unit counts must exhaust its unique frozen attempt roster.")
        n = roster[unit]
        rates[unit] = {
            "on_time_accept_rate": Fraction(av + ai + au, n),
            "valid_accept_rate_bounds": (Fraction(av, n), Fraction(av + au, n)),
            "false_accept_rate_bounds": (Fraction(ai, n), Fraction(ai + au, n)),
            "terminal_valid_rate_bounds": (Fraction(av + nv, n), Fraction(av + nv + au + nu, n)),
        }

    weights = {
        "dense_minus_sparse_fast": (-1, 0, 1, 0),
        "dense_minus_sparse_hold": (0, -1, 0, 1),
        "hold_minus_fast_sparse": (-1, 1, 0, 0),
        "hold_minus_fast_dense": (0, 0, -1, 1),
        "interaction": (1, -1, -1, 1),
    }
    point = "on_time_accept_rate"
    interval_keys = ("valid_accept_rate_bounds", "false_accept_rate_bounds",
                     "terminal_valid_rate_bounds")

    def summary(coefficients):
        point_accum = Fraction(0)
        bounds = {k: [Fraction(0), Fraction(0)] for k in interval_keys}
        for ids in plans:
            for coefficient, unit in zip(coefficients, ids):
                if not coefficient:
                    continue
                unit_metrics = rates[unit]
                point_accum += coefficient * unit_metrics[point]
                for k, target in bounds.items():
                    lo, hi = unit_metrics[k]
                    if coefficient < 0:
                        lo, hi = hi, lo
                    target[0] += coefficient * lo
                    target[1] += coefficient * hi
        return {point: point_accum / len(plans),
                **{k: tuple(v / len(plans) for v in b) for k, b in bounds.items()}}

    return {"blocks": len(plans), "total_attempts": sum(roster.values()),
            "by_regime": {arm: summary(tuple(int(i == j) for j in range(4)))
                          for i, arm in enumerate(arms)},
            "contrasts": {name: summary(weight) for name, weight in weights.items()}}


def exact_matched_assignment_test(observed, *, expected_pairs):
    """Exact paired-design Fisher test of no effect on any unit's endpoint.

    The externally frozen plan maps pair IDs to (A_unit, B_unit, attempts).
    Each unit's observed row is (unit_id, adjudicated_binary_events, attempts).
    A and B within a pair must have the same positive attempted denominator;
    pairs may differ in size but receive equal weight. Every attempted
    endpoint must be adjudicated, and pairing must precede assignment.

    The randomization reference independently swaps the A/B label in each
    pair with probability 1/2, holding unit outcomes fixed under the sharp
    null. It is not valid under nonuniform/conditioned assignments, adaptive
    analysis, or cross-unit interference. This tests a sharp null, not an
    average-effect confidence interval. The caller declares the assignment
    actually used, complete outcomes, matched units, and endpoint.
    """
    from bisect import bisect_left, bisect_right
    from math import lcm

    if (type(expected_pairs) is not dict or not 1 <= len(expected_pairs) <= 32
            or not _bounded_paired_sequence(observed) or len(observed) != 2 * len(expected_pairs)):
        raise ValueError("Supply 1 to 32 frozen matched pairs and both observed units per pair.")
    roster, plan = {}, []
    for pair, spec in expected_pairs.items():
        if not _paired_roster_id(pair) or type(spec) is not tuple or len(spec) != 3:
            raise ValueError("Each pair requires an ID, two distinct units and a planned denominator.")
        a, b, n = spec
        if (not _paired_roster_id(a) or not _paired_roster_id(b) or a == b
                or a in roster or b in roster or type(n) is not int or not 1 <= n <= 1_000_000):
            raise ValueError("Physical units must be globally unique with valid planned counts.")
        roster[a] = roster[b] = n
        plan.append(spec)

    values = {}
    for row in observed:
        if type(row) is not tuple or len(row) != 3:
            raise ValueError("Each unit needs an ID, binary event count and observed denominator.")
        unit, events, n = row
        if (not _paired_roster_id(unit) or unit not in roster or unit in values
                or type(n) is not int or n != roster[unit] or type(events) is not int
                or not 0 <= events <= n):
            raise ValueError("Observed counts must match the complete unique observed roster.")
        values[unit] = events

    raw = [Fraction(values[b] - values[a], n) for a, b, n in plan]
    scale = lcm(*(v.denominator for v in raw))
    deltas = [v.numerator * (scale // v.denominator) for v in raw if v]
    observed_score = sum(deltas)
    m = len(deltas)

    def signed_sums(chunk):
        sums = [0]
        for delta in chunk:
            sums = [s - delta for s in sums] + [s + delta for s in sums]
        return sums

    left = signed_sums(deltas[:m // 2])
    right = sorted(signed_sums(deltas[m // 2:]))
    absolute = abs(observed_score)
    ge = le = extreme = 0
    for x in left:
        ge += len(right) - bisect_left(right, observed_score - x)
        le += bisect_right(right, observed_score - x)
        if absolute:
            extreme += bisect_right(right, -absolute - x)
            extreme += len(right) - bisect_left(right, absolute - x)

    # Zero contrasts leave the full randomized design unchanged, but all
    # their labels multiply each reference-tail count by the same factor.
    effective_designs = 1 << m
    return {"pairs": len(raw), "nonzero_pairs": m, "randomization_assignments": 1 << len(raw),
            "observed_b_minus_a": Fraction(observed_score, scale * len(raw)),
            "p_value_greater": Fraction(ge, effective_designs),
            "p_value_less": Fraction(le, effective_designs),
            "p_value_two_sided": Fraction(extreme, effective_designs) if absolute else Fraction(1)}


def _map_threshold_success_ceiling(currents, n_hrs, n_lrs):
    # At a threshold above the entire map, every row predicts HRS. In
    # decreasing current order, each tied block must cross as one decision.
    numerator = best = n_hrs * n_lrs
    for v in sorted(currents, reverse=True):
        hrs, lrs = currents[v]
        numerator += lrs * n_hrs - hrs * n_lrs
        best = max(best, numerator)
    return Fraction(best, 2 * n_hrs * n_lrs)


def _shared_read_threshold_success_ceiling(plan, stats, currents, group_sizes):
    # Sweep a single threshold over the entire cohort. Contributions at
    # identical currents must cross together, even from different maps.
    increments = {}
    for key, current_counts in currents.items():
        group = plan[key][0]
        h, l = stats[key]
        common = 2 * len(group_sizes) * group_sizes[group]
        hrs_weight, lrs_weight = Fraction(1, common * h[0]), Fraction(1, common * l[0])
        for value, (nh, nl) in current_counts.items():
            increment = nl * lrs_weight - nh * hrs_weight
            increments[value] = increments.get(value, 0) + increment
    score = best = Fraction(1, 2)
    for value in sorted(increments, reverse=True):
        score += increments[value]
        best = max(best, score)
    return best


def compare_grouped_read_references(rows, *, expected_maps, references,
                                    include_empirical_ceiling=False,
                                    include_shared_empirical_ceiling=False):
    """Compare two frozen current references on a nested read benchmark.

    Each map in expected_maps has (group_id, tuple/list of planned draw IDs).
    A row has (map_id, draw_id, true_lrs_bool, observed_current). References
    maps the same map IDs to (reference_a, reference_b) in current units.
    Equality to reference predicts LRS; increasing current means LRS.
    Both physical states are mandatory for every map. Exact binary64 input
    arithmetic is used for all currents and reference midpoint errors.

    The continuous label is the midpoint of the two state-specific mean
    currents in a map. The decision endpoint is the average of its two
    state-specific success fractions. Weight states, maps within a group,
    and groups equally at their respective levels; never pool all draws.
    The midpoint is a diagnostic label, not an optimal classifier under
    arbitrary class distributions. The optional retrospective ceiling chooses
    the best high-current-LRS threshold separately on each labeled map (ties
    move together, and constant decisions are allowed). It provides an exact
    balanced-success ceiling and two gaps, not a trainable threshold estimate,
    an attainable deployment guarantee, or an extra fitted comparator.
    The shared option reports both ceilings and their difference, the
    empirical cost of requiring one common threshold across maps.
    References are caller-supplied
    out-of-sample predictions; this function cannot certify provenance,
    independence, or the high-current LRS convention for an instrument.
    """
    if type(include_empirical_ceiling) is not bool:
        raise ValueError("include_empirical_ceiling must be Boolean.")
    if type(include_shared_empirical_ceiling) is not bool:
        raise ValueError("include_shared_empirical_ceiling must be Boolean.")
    if (type(expected_maps) is not dict or not expected_maps
            or type(references) is not dict or references.keys() != expected_maps.keys()
            or not _bounded_paired_sequence(rows) or len(expected_maps) > len(rows)):
        raise ValueError("Supply matching frozen map rosters and two references for every map.")
    plan, total = {}, 0
    for map_id, spec in expected_maps.items():
        if not _paired_roster_id(map_id) or type(spec) is not tuple or len(spec) != 2:
            raise ValueError("Each map needs a valid ID, group and frozen draw roster.")
        group, draws = spec
        if (not _paired_roster_id(group) or not _bounded_paired_sequence(draws)
                or not all(map(_paired_roster_id, draws)) or len(set(draws)) != len(draws)):
            raise ValueError("Each map needs a valid group and unique draw IDs.")
        ref = references[map_id]
        if type(ref) is not tuple or len(ref) != 2:
            raise ValueError("Supply exactly two finite reference currents per map.")
        plan[map_id] = (group, set(draws), tuple(_exact_paired_number(v) for v in ref))
        total += len(draws)
        if total > len(rows):
            raise ValueError("Observed rows must exhaust the frozen draw roster.")
    if len(rows) != total:
        raise ValueError("Observed rows must exhaust the frozen draw roster.")
    # For each state: count, exact sum, correct A, correct B.
    stats = {key: [[0, Fraction(0), 0, 0], [0, Fraction(0), 0, 0]] for key in plan}
    want_ceiling = include_empirical_ceiling or include_shared_empirical_ceiling
    currents = {key: {} for key in plan} if want_ceiling else None
    for row in rows:
        if type(row) is not tuple or len(row) != 4:
            raise ValueError("Each draw needs a map, draw ID, Boolean LRS label and current.")
        map_id, draw, lrs, value = row
        if (not _paired_roster_id(map_id) or map_id not in plan or not _paired_roster_id(draw)
                or draw not in plan[map_id][1] or type(lrs) is not bool):
            raise ValueError("Observed rows must match the frozen draw roster exactly once.")
        _, remaining, (ref_a, ref_b) = plan[map_id]
        remaining.remove(draw)
        v = _exact_paired_number(value)
        s = stats[map_id][int(lrs)]
        s[0] += 1
        s[1] += v
        s[2] += (v >= ref_a) == lrs
        s[3] += (v >= ref_b) == lrs
        if currents is not None:
            currents[map_id].setdefault(v, [0, 0])[int(lrs)] += 1

    per_group = {}
    ceilings_by_group = {}
    for key, (h, l) in stats.items():
        if h[0] == 0 or l[0] == 0:
            raise ValueError("Both HRS and LRS must be observed on every declared map.")
        group, _, (a, b) = plan[key]
        means = (h[1] / h[0], l[1] / l[0])
        midpoint = sum(means) / 2
        accuracy = [(Fraction(h[i], h[0]) + Fraction(l[i], l[0])) / 2 for i in (2, 3)]
        per_group.setdefault(group, []).append(
            (abs(a - midpoint), abs(b - midpoint), *accuracy, means[1] <= means[0]))

        if currents is not None:
            ceiling = _map_threshold_success_ceiling(currents[key], h[0], l[0])
            ceilings_by_group.setdefault(group, []).append(ceiling)

    def mean(rows):
        return tuple(sum(col) / len(rows) for col in zip(*rows))

    keys = ("mae_a", "mae_b", "balanced_success_a", "balanced_success_b")
    by_group = {}
    aggregates = []
    for group, values in per_group.items():
        aggregated = mean([v[:4] for v in values])
        aggregates.append(aggregated)
        by_group[group] = {"maps": len(values), **dict(zip(keys, aggregated))}
    equal_group = dict(zip(keys, mean(aggregates)))
    if currents is not None:
        def report_ceiling(record, ceiling):
            record.update(empirical_threshold_success_ceiling=ceiling,
                          success_gap_to_ceiling_a=ceiling - record["balanced_success_a"],
                          success_gap_to_ceiling_b=ceiling - record["balanced_success_b"])

        group_ceilings = []
        for group, ceilings in ceilings_by_group.items():
            ceiling = sum(ceilings) / len(ceilings)
            report_ceiling(by_group[group], ceiling)
            group_ceilings.append(ceiling)
        per_map_ceiling = sum(group_ceilings) / len(group_ceilings)
        report_ceiling(equal_group, per_map_ceiling)
        if include_shared_empirical_ceiling:
            shared = _shared_read_threshold_success_ceiling(
                plan, stats, currents, {group: len(maps) for group, maps in per_group.items()})
            equal_group.update(empirical_shared_threshold_success_ceiling=shared,
                               empirical_cost_of_shared_threshold=per_map_ceiling - shared)
    return {"maps": len(plan), "draws": total,
            "nonincreasing_state_mean_maps": sum(v[4] for g in per_group.values() for v in g),
            "by_group": by_group, "equal_group": equal_group}


def bound_grouped_read_success_difference(rows, *, expected_maps, references):
    """Bound paired B-minus-A balanced success on the entire frozen roster.

    expected_maps maps map IDs to (group, {draw ID: true LRS bool}). Supply a
    row (map ID, draw ID, current evidence) for every draw exactly once;
    evidence is a finite value, a closed (lower, upper) interval, or None.
    No rows are dropped. Both frozen thresholds see the same unknown current;
    equality predicts LRS. State, map, then group averages are equally weighted.

    The endpoints are sharp for independently varying currents inside the
    stated supports. Additional cross-draw constraints can tighten them.
    References are frozen and states known; this is neither an estimator for
    missing state labels nor a confidence interval.
    """
    if (type(expected_maps) is not dict or not expected_maps
            or type(references) is not dict or references.keys() != expected_maps.keys()
            or not _bounded_paired_sequence(rows) or len(expected_maps) > len(rows)):
        raise ValueError("Supply matching frozen read rosters and two references per map.")
    plan, total = {}, 0
    for map_id, spec in expected_maps.items():
        if not _paired_roster_id(map_id) or type(spec) is not tuple or len(spec) != 2:
            raise ValueError("Each map needs a valid ID, group and frozen state roster.")
        group, draws = spec
        if (not _paired_roster_id(group) or type(draws) is not dict or not draws
                or len(draws) > len(rows) - total
                or not all(_paired_roster_id(d) and type(y) is bool for d, y in draws.items())):
            raise ValueError("Each map needs valid draw IDs with Boolean LRS labels.")
        n_lrs = sum(draws.values())
        n_hrs = len(draws) - n_lrs
        if min(n_hrs, n_lrs) == 0:
            raise ValueError("Both HRS and LRS must be declared for every map.")
        ref = references[map_id]
        if type(ref) is not tuple or len(ref) != 2:
            raise ValueError("Supply exactly two finite reference currents per map.")
        a, b = map(_exact_paired_number, ref)
        plan[map_id] = (group, dict(draws), (n_hrs, n_lrs), a, b)
        total += len(draws)
    if len(rows) != total:
        raise ValueError("Observed rows must exhaust the frozen draw roster.")
    stats = {key: [[0, 0], [0, 0]] for key in plan}
    n_missing, n_bounded, n_unresolved = 0, 0, 0
    for row in rows:
        if type(row) is not tuple or len(row) != 3:
            raise ValueError("Each draw needs a map, draw ID and current evidence.")
        key, draw, evidence = row
        if (not _paired_roster_id(key) or key not in plan or not _paired_roster_id(draw)
                or draw not in plan[key][1]):
            raise ValueError("Observed rows must match the frozen draw roster exactly once.")
        _, pending, _, a, b = plan[key]
        state = pending.pop(draw)
        if evidence is None:
            lo = hi = None
            n_missing += 1
        elif type(evidence) is tuple:
            if len(evidence) != 2:
                raise ValueError("A current interval needs two finite endpoints.")
            lo, hi = map(_exact_paired_number, evidence)
            if lo > hi:
                raise ValueError("Current interval endpoints must be ordered.")
            n_bounded += 1
        else:
            lo = hi = _exact_paired_number(evidence)
        if a == b:
            continue
        cut_low, cut_high = min(a, b), max(a, b)
        # The two decisions differ only on the half-open threshold gap.
        if lo is not None and (hi < cut_low or lo >= cut_high):
            continue
        b_calls_lrs_in_gap = b < a
        sign = 1 if b_calls_lrs_in_gap == state else -1
        certainly_differs = lo is not None and lo >= cut_low and hi < cut_high
        lower, upper = (sign, sign) if certainly_differs else (min(0, sign), max(0, sign))
        n_unresolved += lower != upper
        totals = stats[key][int(state)]
        totals[0] += lower
        totals[1] += upper

    grouped = {}
    for key, (group, _, counts, _, _) in plan.items():
        grouped.setdefault(group, []).append(tuple(
            (Fraction(stats[key][0][side], counts[0]) + Fraction(stats[key][1][side], counts[1])) / 2
            for side in (0, 1)
        ))

    def mean(pairs):
        return tuple(sum(col) / len(pairs) for col in zip(*pairs))

    per_group = {k: mean(v) for k, v in grouped.items()}
    return {"maps": len(plan), "draws": total, "unbounded_draws": n_missing,
            "interval_draws": n_bounded, "unresolved_contrast_draws": n_unresolved,
            "by_group": per_group, "equal_group_b_minus_a_bounds": mean(list(per_group.values()))}


def paired_vector_projection_errors(rows, *, expected_vectors):
    """Separate along-target and orthogonal squared errors on paired vectors.

    expected_vectors maps vector ID to (group ID, frozen channel IDs).
    Rows are (vector ID, channel ID, target, output A, output B), one per
    channel. All values are finite binary64. Scores average vectors within
    groups, then groups equally. Nonzero-energy vectors have exact relative
    squared error and its decomposition into amplitude and orthogonal
    terms. Zero-target vectors are counted and retain their absolute error,
    but they do not contribute to a ratio (empty groups are not zeros).

    Projection uses the held target only to diagnose errors. It neither
    estimates a deployable correction nor changes either scored output.
    Channels in a vector must share the caller's physical output units.
    """
    if (type(expected_vectors) is not dict or not expected_vectors
            or not _bounded_paired_sequence(rows) or len(expected_vectors) > len(rows)):
        raise ValueError("Supply a bounded frozen vector roster and paired channels.")
    plan, total = {}, 0
    for key, spec in expected_vectors.items():
        if not _paired_roster_id(key) or type(spec) is not tuple or len(spec) != 2:
            raise ValueError("Each vector needs a valid ID, group and channel roster.")
        group, channels = spec
        if (not _paired_roster_id(group) or not _bounded_paired_sequence(channels)
                or len(channels) > len(rows) - total
                or not all(map(_paired_roster_id, channels))
                or len(set(channels)) != len(channels)):
            raise ValueError("Supply unique valid channels for every vector.")
        plan[key] = group, len(channels), set(channels)
        total += len(channels)
    if len(rows) != total:
        raise ValueError("Observed channels must exhaust the frozen roster.")

    # All pairwise products share the same binary64 quantum squared.
    units = {k: [0, 0, 0, 0, 0] for k in plan}
    for row in rows:
        if type(row) is not tuple or len(row) != 5:
            raise ValueError("Each channel needs a vector, channel, target and two outputs.")
        key, channel, y, a, b = row
        if (not _paired_roster_id(key) or key not in plan or not _paired_roster_id(channel)
                or channel not in plan[key][2]):
            raise ValueError("Observed channels must match the frozen roster exactly once.")
        plan[key][2].remove(channel)
        y, a, b = map(_paired_binary64_units, (y, a, b))
        e_a, e_b = a - y, b - y
        stats = units[key]
        stats[0] += y * y
        stats[1] += e_a * e_a
        stats[2] += e_b * e_b
        stats[3] += y * e_a
        stats[4] += y * e_b

    grouped = {}
    for key, (energy, a, b, dot_a, dot_b) in units.items():
        group, count, _ = plan[key]
        den = count * _BINARY64_QUANTUM_DENOMINATOR ** 2
        absolute = Fraction(a, den), Fraction(b, den)
        relative = None
        if energy:
            loss_a, loss_b = Fraction(a, energy), Fraction(b, energy)
            amp_a, amp_b = Fraction(dot_a, energy) ** 2, Fraction(dot_b, energy) ** 2
            relative = loss_a, loss_b, amp_a, amp_b, loss_a - amp_a, loss_b - amp_b
        grouped.setdefault(group, []).append((absolute, relative))

    names_abs = "channel_mse_a", "channel_mse_b"
    names_rel = ("relative_squared_error_a", "relative_squared_error_b",
                 "amplitude_squared_error_a", "amplitude_squared_error_b",
                 "orthogonal_squared_error_a", "orthogonal_squared_error_b")

    def average(series, names):
        return dict(zip(names, (sum(col) / len(series) for col in zip(*series)))) if series else None

    per_group, group_abs, group_rel = {}, [], []
    zero_total = 0
    for group, records in grouped.items():
        relative = [x for _, x in records if x is not None]
        abs_row = average([x for x, _ in records], names_abs)
        rel_row = average(relative, names_rel)
        group_abs.append(tuple(abs_row.values()))
        if rel_row is not None:
            group_rel.append(tuple(rel_row.values()))
        zeros = len(records) - len(relative)
        zero_total += zeros
        per_group[group] = {"vectors": len(records), "zero_target_vectors": zeros,
                            "absolute": abs_row, "nonzero_target": rel_row}
    return {"channel_rows": total, "vectors": len(plan), "zero_target_vectors": zero_total,
            "nonzero_target_groups": len(group_rel), "by_group": per_group,
            "equal_group_absolute": average(group_abs, names_abs),
            "equal_group_nonzero_target": average(group_rel, names_rel)}


def bound_grouped_recall_trajectories(rows, *, expected_checkpoints, terminal_window):
    """Bound checkpoint recall on fixed, ordered query trajectories.

    expected_checkpoints maps each query to (group, ordered checkpoint IDs).
    Rows are (query, checkpoint, success bool or None). Absent rows and None
    are unknown, never automatically failures. Outcomes refer only to planned
    checkpoints, not between-checkpoint behavior. The terminal window is the
    last fixed number of declared checkpoints, including missing ones.
    Marginal event bounds are sharp for unconstrained missing checkpoints;
    they are not simultaneous endpoints or statistical confidence limits.
    """
    if (type(expected_checkpoints) is not dict or not expected_checkpoints
            or len(expected_checkpoints) > 20_000 or type(rows) not in (list, tuple)
            or len(rows) > 20_000 or type(terminal_window) is not int or terminal_window < 1):
        raise ValueError("Supply a bounded frozen query plan and positive terminal window.")
    plan, n = {}, 0
    for key, spec in expected_checkpoints.items():
        if not _paired_roster_id(key) or type(spec) is not tuple or len(spec) != 2:
            raise ValueError("Each query requires a valid ID, group and ordered checkpoints.")
        group, checkpoints = spec
        if (not _paired_roster_id(group) or not _bounded_paired_sequence(checkpoints)
                or not terminal_window <= len(checkpoints) <= 20_000 - n
                or not all(map(_paired_roster_id, checkpoints)) or len(set(checkpoints)) != len(checkpoints)):
            raise ValueError("Declare unique checkpoints and a terminal window for each query.")
        plan[key] = group, dict.fromkeys(checkpoints)
        n += len(checkpoints)
    if len(rows) > n:
        raise ValueError("Observed checkpoints must match the frozen plan.")
    seen = set()
    for row in rows:
        if type(row) is not tuple or len(row) != 3:
            raise ValueError("Each record needs a query, checkpoint and Boolean or missing status.")
        key, mark, success = row
        if (not _paired_roster_id(key) or key not in plan or not _paired_roster_id(mark)
                or mark not in plan[key][1] or (key, mark) in seen):
            raise ValueError("Observed checkpoints must match the frozen plan without duplicates.")
        if success is not None and type(success) is not bool:
            raise ValueError("Checkpoint success must be Boolean or missing.")
        seen.add((key, mark))
        plan[key][1][mark] = success

    names = ("ever_success", "terminal_success", "terminal_window_success", "relapse")
    groups, missing, complete = {}, 0, 0
    for group, ledger in plan.values():
        seq = list(ledger.values())
        miss = seq.count(None)
        missing += miss
        complete += miss == 0
        lower_seen = upper_seen = lower_relapse = upper_relapse = False
        for v in seq:
            lower_relapse |= lower_seen and v is False
            upper_relapse |= upper_seen and v is not True
            lower_seen |= v is True
            upper_seen |= v is not False
        end = seq[-1]
        tail = seq[-terminal_window:]
        groups.setdefault(group, []).append((
            (lower_seen, upper_seen), (end is True, end is not False),
            (all(v is True for v in tail), all(v is not False for v in tail)),
            (lower_relapse, upper_relapse),
        ))

    def means(series):
        return tuple(tuple(Fraction(sum(s[k][end] for s in series), len(series))
                           for end in (0, 1)) for k in range(len(names)))

    group_bounds = {group: means(records) for group, records in groups.items()}
    macro = means(list(group_bounds.values()))
    return {"queries": len(plan), "planned_checkpoints": n,
            "missing_checkpoints": missing, "complete_queries": complete,
            "by_group": {group: dict(zip(names, values)) for group, values in group_bounds.items()},
            "equal_group": dict(zip(names, macro))}
