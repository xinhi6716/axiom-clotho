"""Score exact observed classes on a frozen ordered roster.

This is deliberately separate from aperture compatibility scoring: a
recorded voltage-bin endpoint and a latent interval are different targets.
Every arm supplies an unsmoothed PMF; the one comparison-wide smoothing
rule applies only to log loss, never to the ordinal RPS or raw zero flag.
"""

import math
from collections.abc import Mapping, Set
from dataclasses import dataclass
from numbers import Integral, Real


@dataclass(frozen=True)
class PointPmfScore:
    raw_rps: float
    smoothed_nll: float
    raw_zero: bool


def _ordered(values, what):
    # Reject unordered or string-like containers rather than mistake their
    # iteration order/characters for an explicit model output contract.
    if isinstance(values, (Mapping, Set, str, bytes, bytearray)):
        raise ValueError(f"expected ordered {what}")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(f"expected ordered {what}") from exc


def _label(value):
    if isinstance(value, str) and value:
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise ValueError("class label must be a nonempty string or integer")


def _positions(values, *, minimum, what):
    labels = tuple(_label(v) for v in _ordered(values, what))
    positions = {label: i for i, label in enumerate(labels)}
    if len(labels) < minimum or len(positions) != len(labels):
        raise ValueError(f"expected at least {minimum} unique {what}")
    return positions


def _probability(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("probability must be a real number")
    # Check before converting so very large integer inputs fail cleanly.
    if not 0 <= value <= 1:
        raise ValueError("probability must be finite and within [0, 1]")
    return float(value)


def _pmf(values, n):
    probabilities = _ordered(values, "probabilities")
    if len(probabilities) != n:
        raise ValueError("probability count does not match class count")
    p = tuple(_probability(v) for v in probabilities)
    if abs(math.fsum(p) - 1) > 1e-12:
        raise ValueError("PMF must sum to one")
    return p


def align_pmf(roster, classes, probabilities):
    """Place sparse classifier columns on the full roster, filling only absent classes with zero."""
    positions = _positions(roster, minimum=2, what="roster classes")
    sparse = _positions(classes, minimum=1, what="classifier classes")
    if not sparse.keys() <= positions.keys():
        raise ValueError("classifier returned class outside frozen roster")
    p = _pmf(probabilities, len(sparse))
    dense = [0.0] * len(positions)
    for label, column in sparse.items():
        dense[positions[label]] = p[column]
    return tuple(dense)


def _lookup(positions, observed):
    try:
        return positions[_label(observed)]
    except KeyError as exc:
        raise ValueError("observed class outside frozen roster") from exc


def _smoothing(value, n):
    mass = _probability(value)
    if mass == 0 or mass / n == 0:
        raise ValueError("smoothing must give positive representable mass to each roster class")
    return mass


def _score(p, observed_index, smoothing):
    raw = p[observed_index]
    n = len(p)
    cdf = 0.0
    ordinal_errors = []
    for cut, value in enumerate(p[:-1]):
        cdf += value
        ordinal_errors.append((cdf - (observed_index <= cut)) ** 2)
    uniform_blend = (1 - smoothing) * raw + smoothing / n
    return PointPmfScore(math.fsum(ordinal_errors) / (n - 1), -math.log(uniform_blend), raw == 0)


def point_scores(roster, observed, probabilities, *, smoothing=0.05):
    """Evaluate a single dense raw PMF against an exact observed class."""
    positions = _positions(roster, minimum=2, what="roster classes")
    n = len(positions)
    return _score(_pmf(probabilities, n), _lookup(positions, observed), _smoothing(smoothing, n))


def score_paired(roster, observed, arms, *, smoothing=0.05):
    """Score >=2 named dense PMFs with one roster, one target, and one smoothing mass."""
    if (not isinstance(arms, Mapping) or len(arms) < 2
            or any(not isinstance(name, str) or not name for name in arms)):
        raise ValueError("expected at least two named scoring arms")
    positions = _positions(roster, minimum=2, what="roster classes")
    n = len(positions)
    y = _lookup(positions, observed)
    mass = _smoothing(smoothing, n)
    return {name: _score(_pmf(values, n), y, mass) for name, values in arms.items()}
