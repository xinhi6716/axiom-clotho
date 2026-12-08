"""Fit deployable forecasts for sampled endpoint bins with completed history.

The caller must provide only previously completed same-device history. A bin
is an acquired observation, not an estimate of an unobserved switching event.
Bin zero and the last bin are outcomes, not positions on the voltage grid.
"""

from collections.abc import Iterable
import math


_SCHEMA = "clotho-repeat-endpoint-transition-v1"
_BOUNDARY = "drop-outside-grid-and-renormalize-interior-no-clipping"
_MAX_BINS = 256


def _bin(value: int, n_bins: int) -> int:
    if type(value) is not int or not 0 <= value < n_bins:
        raise ValueError("endpoint bin is outside the declared roster")
    return value


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be positive and finite")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be positive and finite") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def _bins(n_bins: int) -> int:
    if type(n_bins) is not int or not 3 <= n_bins <= _MAX_BINS:
        raise ValueError(f"n_bins must be an integer in [3, {_MAX_BINS}]")
    return n_bins


def fit_transition(
    rows: Iterable[tuple[int | None, int]],
    *,
    n_bins: int = 22,
    alpha: float = 5.0,
    bandwidth: float = 2.0,
) -> dict:
    """Compress training pairs into a fixed PMF table.

    Each training row has the same weight. Nearby previous voltage bins
    contribute a Gaussian kernel on the original voltage-bin index. Acquired
    outcomes contribute signed displacements; special outcomes contribute
    only to their own absolute categories. Displacements that cannot land on
    the query's interior grid are discarded and the retained interior is
    renormalized without changing estimated special-state mass. If no
    displacement lands on the grid, use the marginal conditional interior.
    An effective prior of `alpha` rows shrinks to the training marginal.
    Missing or non-voltage history predicts only the training marginal.
    """
    n = _bins(n_bins)
    alpha = _positive(alpha, "alpha")
    bandwidth = _positive(bandwidth, "bandwidth")
    absolute = [0] * n
    pairs = [[0] * n for _ in range(n)]
    for previous, current in rows:
        current = _bin(current, n)
        absolute[current] += 1
        if previous is not None:
            previous = _bin(previous, n)
            if 0 < previous < n - 1:
                pairs[previous][current] += 1
    observations = sum(absolute)
    if not observations:
        raise ValueError("transition fitting requires training outcomes")
    marginal = [v / observations for v in absolute]
    frequencies = [
        (previous, current, count)
        for previous, outcomes in enumerate(pairs)
        for current, count in enumerate(outcomes) if count
    ]
    forecasts = [marginal.copy() for _ in range(n)]
    for query in range(1, n - 1):
        votes = [0.] * n
        inside_total = 0.
        for previous, outcome, count in frequencies:
            distance = (previous - query) / bandwidth
            weight = count * math.exp(-0.5 * distance * distance)
            if outcome == 0 or outcome == n - 1:
                votes[outcome] += weight
            else:
                inside_total += weight
                shifted = query + outcome - previous
                if 0 < shifted < n - 1:
                    votes[shifted] += weight
        effective = math.fsum((votes[0], votes[-1], inside_total))
        if effective > 0:
            usable_total = math.fsum(votes[1:-1])
            interior_mass = inside_total / effective
            local = [vote / effective for vote in votes]
            if usable_total > 0:
                local[1:-1] = [(vote / usable_total) * interior_mass for vote in votes[1:-1]]
            elif inside_total > 0:
                marginal_inside = math.fsum(marginal[1:-1])
                local[1:-1] = [(mass / marginal_inside) * interior_mass for mass in marginal[1:-1]]
            # Normalize before scaling to avoid multiplying subnormal votes by probabilities.
            mix = 1.0 / (1.0 + alpha / effective)
            forecasts[query] = [
                (1.0 - mix) * prior + mix * probability
                for prior, probability in zip(marginal, local)
            ]
    return {
        "schema": _SCHEMA,
        "boundary": _BOUNDARY,
        "n_bins": n,
        "marginal": marginal,
        "by_previous_bin": forecasts,
    }


def predict_transition(model: dict, previous_bin: int | None) -> list[float]:
    """Predict from fitted probabilities only, with a portable JSON object."""
    if not isinstance(model, dict) or set(model) != {
        "schema", "boundary", "n_bins", "marginal", "by_previous_bin"
    } or model["schema"] != _SCHEMA or model["boundary"] != _BOUNDARY:
        raise ValueError("invalid fitted transition schema or boundary policy")
    n = _bins(model["n_bins"])
    if previous_bin is not None:
        _bin(previous_bin, n)
    table = model["by_previous_bin"]
    if not isinstance(table, list) or len(table) != n:
        raise ValueError("invalid fitted transition table")
    pmf = model["marginal"] if previous_bin in (None, 0, n - 1) else table[previous_bin]
    if not isinstance(pmf, list) or len(pmf) != n or any(
        type(p) not in (int, float) or not 0 <= p <= 1 for p in pmf
    ) or not math.isclose(math.fsum(pmf), 1., abs_tol=1e-12, rel_tol=0.):
        raise ValueError("invalid fitted transition probabilities")
    return [float(v) for v in pmf]
