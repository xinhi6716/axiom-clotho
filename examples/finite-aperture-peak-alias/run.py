"""Ideal rectangular-aperture averages can hide a finite-grid peak."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
import re


def summary(trace):
    return {
        "full_aperture_mean": str(Fraction(sum(trace), 4)),
        "half_aperture_means": [str(Fraction(sum(trace[i:i+2]), 2)) for i in (0, 2)],
        "peak": max(trace),
        "fraction_above_two": str(Fraction(sum(v > 2 for v in trace), 4)),
    }


def case():
    return {name: summary(trace) for name, trace in {
        "constant": (1, 1, 1, 1),
        "sharp": (0, 4, 0, 0),
        "broad": (2, 2, 0, 0),
    }.items()}


def _exact(value):
    if type(value) not in (int, Fraction):
        raise ValueError("expected exact integer or rational")
    value = Fraction(value)
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 256:
        raise ValueError("numeric operand exceeds 256 bits")
    return value


def bin_amplitude_envelopes(bin_count, amplitude_cap, aperture_sums):
    """Sharp feasible amplitude interval of each bin, not a sub-bin peak bound.

    Each supplied (start, stop, lower, upper) aperture is on a common
    half-open equal-duration grid and constrains the unweighted sum of its
    bins. A trusted mean becomes a sum by multiplying by (stop - start).
    Amplitudes are nonnegative, capped, and piecewise constant on this grid.
    Endpoints are attained separately; they need not be simultaneous.
    """
    if type(bin_count) is not int or not 1 <= bin_count <= 64:
        raise ValueError("expected an integer bin count in [1, 64]")
    cap = _exact(amplitude_cap)
    if cap < 0:
        raise ValueError("amplitude cap must be nonnegative")

    # P[j] - P[i] <= w is a directed constraint i -> j of weight w.
    d = [[None] * (bin_count + 1) for _ in range(bin_count + 1)]
    zero = Fraction(0)
    for i in range(bin_count + 1):
        d[i][i] = zero
    for i in range(bin_count):
        d[i][i + 1] = cap
        d[i + 1][i] = zero

    def edge(i, j, weight):
        if d[i][j] is None or weight < d[i][j]:
            d[i][j] = weight

    for count, (start, stop, lower, upper) in enumerate(aperture_sums, 1):
        if count > 256:
            raise ValueError("at most 256 aperture sum constraints")
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= bin_count):
            raise ValueError("invalid half-open common-grid aperture")
        lower, upper = _exact(lower), _exact(upper)
        if not 0 <= lower <= upper:
            raise ValueError("aperture sum bounds must be nonnegative and ordered")
        edge(start, stop, upper)
        edge(stop, start, -lower)

    for k, through in enumerate(d):
        for row in d:
            if row[k] is None:
                continue
            left = row[k]
            for j, right in enumerate(through):
                if right is not None:
                    option = left + right
                    if row[j] is None or option < row[j]:
                        row[j] = option
        if any(d[i][i] < 0 for i in range(bin_count + 1)):
            raise ValueError("inconsistent jointly feasible aperture and cap constraints")

    # Shortest path distances out of either endpoint give feasible prefix
    # potentials that attain the corresponding bound, up to global translation.
    return tuple((-d[i + 1][i], d[i][i + 1]) for i in range(bin_count))


def amplitude_report(bin_count, amplitude_cap, aperture_sums):
    bounds = bin_amplitude_envelopes(bin_count, amplitude_cap, aperture_sums)
    return {
        "amplitude_bounds_by_bin": [[str(lo), str(hi)] for lo, hi in bounds],
        "sharp_upper_grid_peak": str(max(hi for _, hi in bounds)),
    }


def _manifest(path):
    def distinct(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate manifest field")
            result[key] = value
        return result

    def number(value):
        if type(value) is int:
            return _exact(value)
        if type(value) is str and len(value) <= 157 and re.fullmatch(r"[+-]?[0-9]+(?:/[0-9]+)?", value):
            return _exact(Fraction(value))
        raise ValueError("use integers or exact rational strings")

    with Path(path).open("rb") as handle:
        content = handle.read(131_073)
    if len(content) > 131_072:
        raise ValueError("aperture manifest exceeds 128 KiB")
    record = json.loads(content, object_pairs_hook=distinct)
    if type(record) is not dict or set(record) != {"bin_count", "amplitude_cap", "aperture_sums"}:
        raise ValueError("expected bin_count, amplitude_cap, aperture_sums")
    if type(record["aperture_sums"]) is not list:
        raise ValueError("expected a list of aperture sum bounds")
    rows = []
    for row in record["aperture_sums"]:
        if type(row) is not list or len(row) != 4:
            raise ValueError("expected [start, stop, lower, upper]")
        a, b, lo, hi = row
        rows.append((a, b, number(lo), number(hi)))
    return record["bin_count"], number(record["amplitude_cap"]), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-aperture-json", help="exact capped grid and rectangular aperture sums")
    args = parser.parse_args()
    try:
        result = (case() if args.grid_aperture_json is None
                  else amplitude_report(*_manifest(args.grid_aperture_json)))
    except (ValueError, ZeroDivisionError, OSError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
