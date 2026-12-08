"""Penalized self-consistency for finite, set-valued operational onset bins.

The fitted objective is weighted log mass inside observed support, plus a
fixed uniform log-probability penalty. It does not identify a latent law
without an appropriate observation/coarsening model.
"""

from collections import defaultdict
from math import fsum, isfinite


def _positive(value, label):
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be positive and finite")
    try:
        out = float(value)
    except OverflowError as e:
        raise ValueError(f"{label} must be positive and finite") from e
    if not isfinite(out) or out <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return out


def fit_interval_pmf(supports, weights, n_bins, pseudocount=0.05,
                     max_iterations=512, tolerance=1e-10):
    """Return a fitted PMF and convergence flag, or None if uninformative.

    None and explicit full support have constant compatibility likelihood and
    do not contribute to the normalized informative weight. An unconverged
    iterate is returned for diagnostics; callers must not issue from it.
    """
    if type(n_bins) is not int or not 2 <= n_bins <= 1025:
        raise ValueError("expected bounded number of onset bins")
    if type(max_iterations) is not int or not 1 <= max_iterations <= 4096:
        raise ValueError("invalid interval EM iteration budget")
    prior = _positive(pseudocount, "pseudocount")
    tol = _positive(tolerance, "tolerance")
    if not 1e-12 <= prior <= 1e6 or not 1e-15 <= tol <= 1e-3:
        raise ValueError("pseudocount or tolerance outside numerical budget")
    if (type(supports) not in (list, tuple) or type(weights) not in (list, tuple)
            or len(supports) != len(weights) or not 1 <= len(supports) <= 20000):
        raise ValueError("expected bounded aligned support and weight sequences")

    by_support = defaultdict(list)
    inspected = 0
    for candidates, w in zip(supports, weights, strict=True):
        w = _positive(w, "observation weight")
        if candidates is None:
            continue
        if type(candidates) not in (list, tuple) or not 1 <= len(candidates) <= n_bins:
            raise ValueError("invalid interval support length")
        inspected += len(candidates)
        if inspected > 2_000_000:
            raise ValueError("interval support validation budget exceeded")
        if (any(type(j) is not int or not 0 <= j < n_bins for j in candidates)
                or any(a >= b for a, b in zip(candidates, candidates[1:]))):
            raise ValueError("support bins must be ordered, distinct and in range")
        if len(candidates) < n_bins:
            by_support[tuple(candidates)].append(w)
    if not by_support:
        return None
    if max_iterations * (n_bins + sum(map(len, by_support))) > 16_000_000:
        raise ValueError("interval EM work budget exceeded")

    # Scaling first prevents overflow from large, yet individually finite, weights.
    scale = max(max(ws) for ws in by_support.values())
    masses = [(js, fsum(w / scale for w in ws)) for js, ws in sorted(by_support.items())]
    total = fsum(w for _, w in masses)
    masses = [(js, w / total) for js, w in masses if w]
    p = [1.0 / n_bins] * n_bins
    for step in range(1, max_iterations + 1):
        nxt = [prior / n_bins] * n_bins
        for candidates, w in masses:
            denom = fsum(p[j] for j in candidates)
            for j in candidates:
                nxt[j] += w * (p[j] / denom)
        norm = fsum(nxt)
        nxt = [x / norm for x in nxt]
        converged = max(abs(a - b) for a, b in zip(p, nxt)) <= tol
        p = nxt
        if converged:
            break
    return dict(probabilities=p, iterations=step, converged=converged)
