"""Fit ordered empirical onset probabilities at frozen scalar feature anchors.

All thresholds use identical device weights at every anchor. This preserves
stochastic ordering under the common first-attainment estimand. The detached
model contains fitted histograms, not device records or identities.
"""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
import math

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .compose_iv_physics_residual import _num
else:
    from build_predictive_iv_folds import _canonical
    from compose_iv_physics_residual import _num

_MAX_ANCHORS = 64
_MAX_BINS = 1025
_MAX_THRESHOLDS = 32
_MAX_DEVICES = 4096
_FIELDS = {"anchors", "bandwidth", "n_bins", "histograms"}
_ROW = {"device_id", "group_id", "feature", "labels"}
_TOL = 2e-12


def _spec(anchors, bandwidth, n_bins):
    if type(anchors) is not list or not 1 <= len(anchors) <= _MAX_ANCHORS:
        raise ValueError("expected a bounded list of public onset anchors")
    aa = [_num(a) for a in anchors]
    if any(a >= b for a, b in zip(aa, aa[1:])):
        raise ValueError("public onset anchors must be strictly increasing")
    h = _num(bandwidth)
    if h <= 0 or type(n_bins) is not int or not 3 <= n_bins <= _MAX_BINS:
        raise ValueError("invalid onset bandwidth or bin count")
    return aa, h


def fit_anchor_histograms(rows, anchors, bandwidth, n_bins):
    """Fit equal-group-weighted Gaussian histograms of fully observed paths.

    Each complete device first has weight 1/(G*n_g), then receives the same
    kernel multiplier for every threshold. Normalization is global at each
    anchor, not per group after applying the kernel. If any enrolled group
    lacks a complete path, do not release a reduced-population model.
    """
    aa, h = _spec(anchors, bandwidth, n_bins)
    if type(rows) is not list or not 1 <= len(rows) <= _MAX_DEVICES:
        raise ValueError("expected a bounded nonempty onset training roster")
    target_width = None
    devices, groups, complete = set(), set(), []
    for row in rows:
        if type(row) is not dict or row.keys() != _ROW:
            raise ValueError("unexpected onset training fields")
        d, g, labels = row["device_id"], row["group_id"], row["labels"]
        if not _canonical(d) or not _canonical(g) or d in devices:
            raise ValueError("expected unique onset physical-device identifiers")
        devices.add(d)
        groups.add(g)
        x = _num(row["feature"])
        if (type(labels) is not list or not 1 <= len(labels) <= _MAX_THRESHOLDS or
                target_width is not None and len(labels) != target_width):
            raise ValueError("inconsistent ordered threshold label dimensions")
        target_width = len(labels)
        known = [v for v in labels if v is not None]
        if (any(type(v) is not int or not 0 <= v < n_bins for v in known) or
                any(a > b for a, b in zip(known, known[1:]))):
            raise ValueError("invalid or cross-threshold-incoherent onset bins")
        if len(known) == target_width:
            complete.append((d, g, Fraction(x), tuple(known)))
    counts = Counter(g for _, g, _, _ in complete)
    if len(groups) < 2 or counts.keys() != groups:
        return None
    if len(aa) * target_width * max(n_bins, len(complete)) > 2_000_000:
        raise ValueError("onset histogram exceeds deterministic work budget")
    complete.sort()
    h2 = 2 * Fraction(h) ** 2
    histograms = []
    for a in aa:
        anchor = Fraction(a)
        distances = [abs(x - anchor) for _, _, x, _ in complete]
        closest = min(distances)
        weights = []
        for (_, g, _, _), dx in zip(complete, distances, strict=True):
            # Shift relative to the nearest device before exponentiation.
            # Factoring the difference of squares avoids overflow and
            # preserves symmetric ties even at extreme binary64 values.
            delta = (dx - closest) * (dx + closest) / h2
            weights.append((0.0 if delta > 750 else math.exp(-float(delta))) / counts[g])
        total = math.fsum(weights)
        members = [[[] for _ in range(n_bins)] for _ in range(target_width)]
        for (_, _, _, labels), wt in zip(complete, weights, strict=True):
            if wt:
                for index, label in enumerate(labels):
                    members[index][label].append(wt)
        histograms.append([[math.fsum(bin_weights) / total for bin_weights in threshold]
                           for threshold in members])
    return validate_anchor_histograms(dict(anchors=aa, bandwidth=h, n_bins=n_bins,
                                           histograms=histograms))


def validate_anchor_histograms(model):
    """Validate decoded fitted state, including cross-threshold CDF ordering."""
    if type(model) is not dict or model.keys() != _FIELDS:
        raise ValueError("unexpected fitted onset histogram fields")
    aa, _ = _spec(model["anchors"], model["bandwidth"], model["n_bins"])
    histograms = model["histograms"]
    if type(histograms) is not list or len(histograms) != len(aa):
        raise ValueError("onset histogram/anchor count mismatch")
    width = None
    for mat in histograms:
        if (type(mat) is not list or not 1 <= len(mat) <= _MAX_THRESHOLDS or
                width is not None and len(mat) != width):
            raise ValueError("inconsistent fitted threshold dimensions")
        width = len(mat)
        prev = None
        for row in mat:
            if type(row) is not list or len(row) != model["n_bins"]:
                raise ValueError("inconsistent fitted onset bin dimensions")
            p = [_num(x) for x in row]
            if any(not 0 <= v <= 1 for v in p) or abs(math.fsum(p) - 1) > _TOL:
                raise ValueError("invalid onset probabilities")
            cdf = []
            acc = 0.0
            for v in p:
                acc += v
                cdf.append(acc)
            if prev is not None and any(now > old + _TOL for now, old in zip(cdf, prev)):
                raise ValueError("fitted onset distributions violate threshold order")
            prev = cdf
    return model


def query_anchor_histograms(model, feature):
    """Interpolate fitted probability matrices; clamp outside public anchors."""
    validate_anchor_histograms(model)
    x = _num(feature)
    aa, h = model["anchors"], model["histograms"]
    k = bisect_left(aa, x)
    if k == len(aa):
        return [row[:] for row in h[-1]]
    if k == 0 or x == aa[k]:
        return [row[:] for row in h[k]]
    t = float((Fraction(x) - Fraction(aa[k - 1])) /
              (Fraction(aa[k]) - Fraction(aa[k - 1])))
    return [[math.fsum(((1 - t) * l, t * r)) for l, r in zip(left, right, strict=True)]
            for left, right in zip(h[k - 1], h[k], strict=True)]
