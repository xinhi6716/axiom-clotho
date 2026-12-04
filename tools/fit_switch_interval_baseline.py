#!/usr/bin/env python3
"""Fit a finite-grid interval-mass baseline from a frozen training receipt.

Bin indices 0..H are first switch by successively recorded horizons and
after the last horizon, respectively. Each chip has equal total weight,
shared equally by its logged intervals. The conditional interval-likelihood
model assumes a common admissible coarsening mechanism. It does not infer
interval-internal probabilities that the observations cannot distinguish.
The output artifact includes no individual training rows or chip identifiers.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, number, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, number, unique_fields


ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
MAX_HORIZONS = 128
MAX_ROWS = 20_000
MAX_ITERATIONS = 2000
MAX_CELL_UPDATES = 25_000_000


def _receipt(raw, expected):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded training receipt bytes")
    if sha256(raw).hexdigest() != expected:
        raise ValueError("training receipt SHA-256 mismatch")
    r = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(r) is not dict or r.keys() != {
        "split", "horizons", "observations", "max_iterations", "tolerance"
    } or r["split"] != "TRAIN_ONLY":
        raise ValueError("expected a pinned TRAIN_ONLY interval fitting receipt")
    raw_h = r["horizons"]
    if type(raw_h) is not list or not 1 <= len(raw_h) <= MAX_HORIZONS:
        raise ValueError("invalid horizon grid size")
    grid = tuple(map(number, raw_h))
    if grid[0] < 0 or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    steps = r["max_iterations"]
    if type(steps) is not int or not 1 <= steps <= MAX_ITERATIONS:
        raise ValueError("invalid EM iteration limit")
    tolerance = r["tolerance"]
    if type(tolerance) is not str:
        raise ValueError("tolerance must be an exact number string")
    tolerance = number(tolerance)
    if not Fraction(1, 10**12) <= tolerance <= Fraction(1, 100):
        raise ValueError("tolerance must be within [1e-12, 0.01]")
    by_chip = r["observations"]
    if type(by_chip) is not dict or not 1 <= len(by_chip) <= MAX_ROWS:
        raise ValueError("expected nonempty bounded training chip roster")
    weights = defaultdict(Fraction)
    row_count = 0
    for chip_id, rows in by_chip.items():
        if not ID.fullmatch(chip_id) or type(rows) is not list or not rows:
            raise ValueError("invalid training chip ID or empty interval list")
        row_count += len(rows)
        if row_count > MAX_ROWS:
            raise ValueError("too many training intervals")
        weight = Fraction(1, len(by_chip) * len(rows))
        for interval in rows:
            if type(interval) is not dict or interval.keys() != {"earliest_index", "latest_index"}:
                raise ValueError("expected an explicit first-switch interval")
            lo, hi = interval["earliest_index"], interval["latest_index"]
            if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= len(grid):
                raise ValueError("first-switch interval outside the frozen grid")
            weights[lo, hi] += weight
    cells = sum(hi-lo+1 for lo,hi in weights)
    if cells*(steps+1) > MAX_CELL_UPDATES:
        raise ValueError("declared fit exceeds bounded interval-cell budget")
    intervals = [(lo, hi, float(w)) for (lo, hi), w in sorted(weights.items())]
    return grid, steps, float(tolerance), intervals, len(by_chip), row_count


def _eval(p, intervals):
    terms = []
    gradients = [[] for _ in p]
    for lo, hi, w in intervals:
        mass = math.fsum(p[lo:hi+1])
        if mass <= 0:
            raise ValueError("nonpositive observed interval probability during fit")
        terms.append(w*math.log(mass))
        g = w/mass
        for j in range(lo, hi+1):
            gradients[j].append(g)
    grad = tuple(map(math.fsum, gradients))
    # Exact identity in real arithmetic: p.grad = sum weights = 1.
    # Concavity gives f(optimum)-f(p) <= max(grad)-p.grad. This is
    # a floating-point estimate of that certificate, not an exact interval.
    gap = max(0., max(grad)-math.fsum(x*g for x,g in zip(p, grad)))
    return math.fsum(terms), grad, gap


def portable_pmf(p):
    """Preserve numeric support on a deterministic, exact deployment grid."""
    grid = 10**15
    q = [Fraction(v) for v in p]
    live = [j for j, value in enumerate(q) if value > 0]
    total = sum(q)
    free = grid - len(live)
    quotas = [free*v/total for v in q]
    floor = [v.numerator//v.denominator for v in quotas]
    ticks = [v+int(j in live) for j,v in enumerate(floor)]
    order = sorted(live, key=lambda j: (floor[j]-quotas[j],j))
    for j in order[:grid-sum(ticks)]:
        ticks[j] += 1
    out = [Fraction(k,grid) for k in ticks]
    return list(map(str,out)), str(max(abs(a-b/total) for a,b in zip(out,q)))


def audit(raw_bytes, expected_sha256):
    grid, steps, tolerance, intervals, n_chips, n_rows = _receipt(raw_bytes, expected_sha256)
    p = [1/(len(grid)+1)]*(len(grid)+1)
    initial, grad, gap = _eval(p, intervals)
    prev = initial
    movement = 0.
    smallest_change = 0.
    iteration = 0
    while gap > tolerance and iteration < steps:
        new = [x*g for x,g in zip(p,grad)]
        total = math.fsum(new)
        new = [x/total for x in new]
        movement = max(abs(x-y) for x,y in zip(new,p))
        loglik, grad, gap = _eval(new, intervals)
        change = loglik-prev
        smallest_change = min(smallest_change, change)
        if change < -1e-12:
            raise ValueError("numerical EM likelihood materially decreased")
        p, prev = new, loglik
        iteration += 1
    portable, perturbation = portable_pmf(p)
    return {
        "scope": "DECLARED_TRAIN_ONLY_WEIGHTED_FINITE_GRID_INTERVAL_EM",
        "training_receipt_sha256": expected_sha256,
        "status": ("APPROX_OBJECTIVE_GAP_WITHIN_TOLERANCE" if gap <= tolerance
                   else "ITERATION_LIMIT_NO_CONVERGENCE_CERTIFICATE"),
        "fit_artifact": {"horizons": list(map(str,grid)), "pmf": p,
                         "portable_rational_pmf": portable,
                         "cdf": [min(1.,math.fsum(p[:j+1])) for j in range(len(grid))]},
        "diagnostics": {
            "training_chips": n_chips, "training_intervals": n_rows,
            "em_iterations": iteration, "initial_mean_log_likelihood": initial,
            "final_mean_log_likelihood": prev, "most_negative_log_likelihood_step": smallest_change,
            "objective_gap_upper_bound_estimate": gap, "requested_tolerance": tolerance,
            "last_max_pmf_change": movement,
            "portable_pmf_max_delta_from_normalized_float_exact": perturbation
        }
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            result = audit(f.read(MAX_BYTES+1), args.expected_sha256)
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        parser.exit(2, f"switch interval fitting unavailable: {exc}\n")
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    return int(result["status"] != "APPROX_OBJECTIVE_GAP_WITHIN_TOLERANCE")


if __name__ == "__main__":
    raise SystemExit(main())
