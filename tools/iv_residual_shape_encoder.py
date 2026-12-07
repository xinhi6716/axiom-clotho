"""Compress one fully observed, already transformed I–V residual curve.

The supplied basis is fixed before seeing the current residuals. Here the loss
is the unweighted sum of squared residuals over its frozen knots, plus a strictly
positive ridge penalty on *all* coefficients. This stage never reads another
device, refits a basis, or fills a missing observation.
"""
import math

import numpy as np


def _finite(x):
    if type(x) not in (int, float):
        raise ValueError("shape encoding requires finite binary64 numbers")
    try:
        y = float(x)
    except OverflowError as exc:
        raise ValueError("shape encoding number exceeds binary64 range") from exc
    if not math.isfinite(y) or (type(x) is int and y != x):
        raise ValueError("shape encoding requires finite binary64 numbers")
    return y


def encode_residuals(basis, residuals, penalty):
    """Return fitted coefficients in supplied column order, or None if missing.

    Rank is checked on the design itself, not inferred from the penalty's
    artificial rows. A malformed supplied basis is rejected even if a current
    is missing. Submitting None is the explicit complete-device opt-out.
    """
    lam = _finite(penalty)
    if lam <= 0:
        raise ValueError("shape ridge penalty must be strictly positive")
    if type(basis) is not list or not basis or type(basis[0]) is not list or not basis[0]:
        raise ValueError("shape basis must be a nonempty dense row matrix")
    n, k = len(basis), len(basis[0])
    if k > n or any(type(row) is not list or len(row) != k for row in basis):
        raise ValueError("shape basis must be rectangular and identifiable over the knots")
    if type(residuals) is not list or len(residuals) != n:
        raise ValueError("shape residuals must match the frozen knot count")
    design = np.array([[_finite(x) for x in row] for row in basis], dtype=np.float64)
    values = [None if y is None else _finite(y) for y in residuals]
    try:
        if np.linalg.matrix_rank(design) != k:
            raise ValueError("shape basis is rank deficient over the frozen knots")
        if any(y is None for y in values):
            return None
        augmented = np.concatenate((design, math.sqrt(lam) * np.eye(k)), axis=0)
        response = np.concatenate((np.asarray(values, dtype=np.float64), np.zeros(k)))
        fit, _, rank, _ = np.linalg.lstsq(augmented, response, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("shape ridge encoding did not converge") from exc
    if rank != k or not np.all(np.isfinite(fit)):
        raise ValueError("shape ridge encoding is not representable")
    return fit.tolist()
