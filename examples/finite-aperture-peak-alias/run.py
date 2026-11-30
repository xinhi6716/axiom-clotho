"""Ideal rectangular-aperture averages can hide a finite-grid peak."""

import argparse
import json
from itertools import islice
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


def _prefix_distances(bin_count, amplitude_cap, aperture_sums):
    """Exact closure. None cap omits only the forward (amplitude) edges."""
    if type(bin_count) is not int or not 1 <= bin_count <= 64:
        raise ValueError("expected an integer bin count in [1, 64]")
    cap = amplitude_cap
    if cap is not None and cap < 0:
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

    return d


def bin_amplitude_envelopes(bin_count, amplitude_cap, aperture_sums):
    """Sharp feasible amplitude intervals for nonnegative capped grid bins.

    Apertures are (start, stop, lower sum, upper sum), zero-based half-open
    windows on a common equal-duration grid. Multiply a trusted mean by its
    bin count to obtain its sum. Endpoints need not be simultaneous.
    """
    d = _prefix_distances(bin_count, _exact(amplitude_cap), aperture_sums)
    # Shortest path distances out of either endpoint give feasible prefix
    # potentials that attain the corresponding bound, up to global translation.
    return tuple((-d[i + 1][i], d[i][i + 1]) for i in range(bin_count))


def amplitude_report(bin_count, amplitude_cap, aperture_sums):
    bounds = bin_amplitude_envelopes(bin_count, amplitude_cap, aperture_sums)
    return {
        "amplitude_bounds_by_bin": [[str(lo), str(hi)] for lo, hi in bounds],
        "sharp_upper_grid_peak": str(max(hi for _, hi in bounds)),
    }


def minimum_feasible_grid_peak(bin_count, amplitude_cap, aperture_sums):
    """Return the exact smallest peak and one jointly feasible attaining grid.

    This is a piecewise-constant educational model, not a between-bin or
    analogue assertion. The optional computation is bounded at 32 bins.
    """
    if type(bin_count) is not int or not 1 <= bin_count <= 32:
        raise ValueError("minimum peak requires an integer bin count in [1, 32]")
    cap = _exact(amplitude_cap)
    apertures = tuple(islice(aperture_sums, 257))
    if len(apertures) > 256:
        raise ValueError("at most 256 aperture sum constraints")
    # Check feasibility at the original qualified cap before trying to lower it.
    cap_distances = _prefix_distances(bin_count, cap, apertures)
    if cap == 0:
        return cap, tuple(cap_distances[0][i + 1] - cap_distances[0][i]
                          for i in range(bin_count))

    constants = _prefix_distances(bin_count, None, apertures)
    # A weighted cycle using one or more hypothetical cap edges i -> i+1
    # becomes a cycle among their starts, with transition weights given by
    # the shortest fixed-weight path from the preceding edge's head to the
    # next one's tail. (The first all-fixed negative case failed above.)
    reduced = [tuple((j, w) for j, w in enumerate(constants[i + 1][:bin_count])
                     if w is not None) for i in range(bin_count)]
    minimum = Fraction(0)
    for start in range(bin_count):
        weights = [None] * bin_count
        weights[start] = Fraction(0)
        for hops in range(1, bin_count + 1):
            nxt = [None] * bin_count
            for i, known in enumerate(weights):
                if known is not None:
                    for j, edge in reduced[i]:
                        candidate = known + edge
                        if nxt[j] is None or candidate < nxt[j]:
                            nxt[j] = candidate
            if nxt[start] is not None:
                minimum = max(minimum, -nxt[start] / hops)
            weights = nxt
    # A minimum cycle mean is attained by a simple cycle (at most n edges).
    # Prefix potentials at the minimizing cap give a feasible witness.
    attained = _prefix_distances(bin_count, minimum, apertures)
    witness = tuple(attained[0][i + 1] - attained[0][i] for i in range(bin_count))
    assert minimum <= cap and max(witness) == minimum
    return minimum, witness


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
    parser.add_argument("--minimize-grid-peak", action="store_true",
                        help="also compute the exact smallest jointly feasible peak")
    args = parser.parse_args()
    try:
        if args.grid_aperture_json is None:
            if args.minimize_grid_peak:
                parser.error("--minimize-grid-peak requires --grid-aperture-json")
            result = case()
        else:
            inputs = _manifest(args.grid_aperture_json)
            result = amplitude_report(*inputs)
            if args.minimize_grid_peak:
                peak, witness = minimum_feasible_grid_peak(*inputs)
                result["sharp_lower_grid_peak"] = str(peak)
                result["attaining_minimal_peak_grid"] = list(map(str, witness))
    except (ValueError, ZeroDivisionError, OSError, RecursionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
