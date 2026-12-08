"""Fixed persistence comparators for prospectively available acquired endpoints."""

from math import fsum, isfinite
from numbers import Real


def _probabilities(values, name):
    try:
        weights = tuple(values)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable PMF") from exc
    if not weights or any(isinstance(w, bool) or not isinstance(w, Real)
                          or not (0 <= w <= 1) or not isfinite(w)
                          for w in weights):
        raise ValueError(f"{name} must contain finite probabilities")
    total = fsum(weights)
    if abs(total - 1) > 1e-12:
        raise ValueError(f"{name} must sum to one")
    return tuple(float(w) / total for w in weights)


def persistence_pmf(previous_bin, marginal, *, step_weights=(1.0,), horizon=1,
                    fallback_fraction=0.0):
    """Return a PMF on [initial, ordered voltage bins..., nonattainment].

    Pass the completed, eligible previous endpoint class or None. Initial and
    nonattainment have no numeric voltage-bin displacement and use the full
    supplied marginal, as does missing history. This function does not select
    historical rows or estimate parameters; the caller must ensure temporal
    eligibility and construct the marginal only from training data.

    step_weights[j] is total probability of absolute movement j per acquisition:
    j=0 stays; j>0 splits equally between both directions. Each latent walk step
    reflects at the first and last numeric bins (no flux into special states).
    Reflection is reversal-symmetric, not mean-unbiased at a finite edge.
    horizon counts walk steps. The default gives exact one-hot persistence.
    fallback_fraction mixes in the unchanged marginal even for eligible history.
    """
    marginal = _probabilities(marginal, "marginal")
    radial = _probabilities(step_weights, "step_weights")
    n = len(marginal)
    if n < 3:
        raise ValueError("at least one numeric bin and two special states are required")
    if previous_bin is not None and (type(previous_bin) is not int
                                     or not 0 <= previous_bin < n):
        raise ValueError("previous_bin must be None or an in-range integer class")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (isinstance(fallback_fraction, bool) or not isinstance(fallback_fraction, Real)
            or not 0 <= fallback_fraction <= 1):
        raise ValueError("fallback_fraction must lie in [0,1]")
    if previous_bin in (None, 0, n - 1) or fallback_fraction == 1:
        return list(marginal)

    numeric = n - 2
    state = [0.0] * numeric
    state[previous_bin - 1] = 1.0
    if numeric > 1 and any(radial[1:]):
        period = 2 * (numeric - 1)

        def reflect(index):
            k = index % period
            return min(k, period - k)

        # Fold arbitrary offsets into a fixed numeric-domain transition once.
        kernel = []
        for origin in range(numeric):
            terms = [[] for _ in state]
            terms[origin].append(radial[0])
            for distance, mass in enumerate(radial[1:], 1):
                if mass:
                    terms[reflect(origin - distance)].append(mass / 2)
                    terms[reflect(origin + distance)].append(mass / 2)
            kernel.append([fsum(bucket) for bucket in terms])
        for _ in range(horizon):
            state = [fsum(state[i] * kernel[i][j] for i in range(numeric))
                     for j in range(numeric)]
    state = [0.0, *state, 0.0]
    scale = fsum(state)
    return [(1 - fallback_fraction) * (p / scale) + fallback_fraction * m
            for p, m in zip(state, marginal)]
