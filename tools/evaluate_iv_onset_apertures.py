"""Group-macro scoring bounds for first sampled attainment with finite support.

The observation specifies feasible truth bins, not a probability over those
bins. Extremes are attained over the Cartesian product of device supports;
if devices share additional constraints these are enclosing bounds and need
not be sharp. This is not a sampling confidence interval. An abstention is
not a possible hard-decision hit and is not silently assigned a proper loss.
"""
from collections import defaultdict
from math import fsum

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .evaluate_iv_onset_distributions import _bin, _mass, _state, STATES
else:
    from build_predictive_iv_folds import _canonical
    from evaluate_iv_onset_distributions import _bin, _mass, _state, STATES

_FIELDS = {"device_id", "group_id", "observed_bins", "probabilities", "predicted_bin"}


def _support(value, n):
    if value is None:
        return range(n)
    if (type(value) is not list or not 1 <= len(value) <= n
            or any(type(x) is not int or not 0 <= x < n for x in value)
            or any(a >= b for a, b in zip(value, value[1:]))):
        raise ValueError("expected nonempty strictly increasing feasible onset bins")
    return value


def _rps_vector(p):
    # RPS(y) = (sum_{k<y} F(k)^2 + sum_{k>=y} (1-F(k))^2) / (n-1).
    # Accumulate each nonnegative sum separately, avoiding cancellation when
    # a nearly deterministic forecast places its mass near the truth bin.
    cdf = []
    acc = 0.0
    for mass in p[:-1]:
        acc += mass
        cdf.append(min(1.0, acc))
    suffix = [0.0] * len(p)
    for k in range(len(cdf) - 1, -1, -1):
        suffix[k] = suffix[k + 1] + (1.0 - cdf[k]) ** 2
    prefix, values = 0.0, []
    for k, total in enumerate(suffix):
        values.append((prefix + total) / len(cdf))
        if k < len(cdf):
            prefix += cdf[k] ** 2
    return values


def _proper_bounds(p, bins, states):
    values = _rps_vector(p)
    rps = [values[y] for y in bins]
    weights = (p[0], fsum(p[1:-1]), p[-1])
    brier = [fsum((mass - (state == label)) ** 2
                  for label, mass in zip(STATES, weights)) for state in states]
    return (min(rps), max(rps)), (min(brier), max(brier))


def _macro(groups, field, count):
    scored = [g for g in groups if g[count]]
    if not scored:
        return None
    return [fsum(fsum(r[k] for r in g[field]) / g[count]
                 for g in scored) / len(scored) for k in range(2)]


def score_onset_apertures(rows, n_bins):
    """Return proper-score and hard accuracy bounds on an explicit roster.

    Pass one row per device for a fixed branch and threshold. `observed_bins`
    is the exact set (or a conservative enclosure) of feasible truth bins;
    null leaves *all* bins feasible. An issued-only proper average weights
    available groups equally after weighting their issued devices equally.
    The all-enrolled proper bound is unavailable if any forecast abstains;
    all-enrolled hard accuracy treats abstentions as misses.
    """
    if type(n_bins) is not int or not 3 <= n_bins <= 4097:
        raise ValueError("expected 3 to 4097 ordered onset bins")
    if type(rows) is not list or not 1 <= len(rows) <= 4096:
        raise ValueError("expected a bounded nonempty enrolled roster")
    if len(rows) * n_bins > 4_000_000:
        raise ValueError("onset aperture scoring exceeds deterministic work budget")
    groups = defaultdict(lambda: dict(planned=0, issued=0, singleton_observed=0,
                                      partially_observed=0, unknown_observed=0,
                                      exact=[], state=[], rps=[], brier=[]))
    seen = set()
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected onset aperture scoring fields")
        device, group = row["device_id"], row["group_id"]
        if not _canonical(device) or not _canonical(group) or device in seen:
            raise ValueError("expected unique canonical enrolled devices and groups")
        seen.add(device)
        observed = row["observed_bins"]
        bins = _support(observed, n_bins)
        pred = _bin(row["predicted_bin"], n_bins)
        raw = row["probabilities"]
        if (raw is None) != (pred is None):
            raise ValueError("point bin and probability distribution must be jointly issued")
        g = groups[group]
        g["planned"] += 1
        g["unknown_observed" if observed is None else
          "singleton_observed" if len(bins) == 1 else "partially_observed"] += 1
        if raw is None:
            g["exact"].append((0, 0))
            g["state"].append((0, 0))
            continue
        p = _mass(raw, n_bins)
        g["issued"] += 1
        states = {_state(y, n_bins, None) for y in bins}
        pred_state = _state(pred, n_bins, None)
        g["exact"].append((len(bins) == 1 and bins[0] == pred, pred in bins))
        g["state"].append((states == {pred_state}, pred_state in states))
        rps, brier = _proper_bounds(p, bins, states)
        g["rps"].append(rps)
        g["brier"].append(brier)
    values = tuple(groups[g] for g in sorted(groups))
    counts = {k: sum(g[k] for g in values) for k in
              ("planned", "issued", "singleton_observed", "partially_observed", "unknown_observed")}
    rps = _macro(values, "rps", "issued")
    brier = _macro(values, "brier", "issued")
    fully_issued = counts["issued"] == counts["planned"]
    return dict(counts, planned_groups=len(values),
                issued_groups=sum(g["issued"] > 0 for g in values),
                macro_rps_bounds_all_enrolled=rps if fully_issued else None,
                macro_state_brier_bounds_all_enrolled=brier if fully_issued else None,
                macro_rps_bounds_issued_only=rps,
                macro_state_brier_bounds_issued_only=brier,
                macro_exact_bin_accuracy_bounds_all_enrolled=_macro(values, "exact", "planned"),
                macro_state_accuracy_bounds_all_enrolled=_macro(values, "state", "planned"))
