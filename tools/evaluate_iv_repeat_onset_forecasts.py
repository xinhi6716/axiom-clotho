"""Paired scored compatibility and partially identified repeat-level losses.

A common feasible set is used for both forecasts; bounds do not subtract
two separately extremized scores. The compatible-mass diagnostic describes
the sampled aperture and is not a proper score for latent threshold voltage.
Weighting is equal groups, equal devices in each group, then equal eligible
repeats within each device. Conditional scores explicitly exclude missing
predictions and, for compatible mass only, uninformative truth.
"""
from collections import defaultdict
import math

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .compose_iv_physics_residual import _num
else:
    from build_predictive_iv_folds import _canonical
    from compose_iv_physics_residual import _num

_FIELDS = {"device_id", "group_id", "repeat_id", "possible_bins", "reference", "candidate"}


def _support(raw, n):
    if raw is None:
        return range(n)
    if (type(raw) is not list or not 1 <= len(raw) <= n
            or any(type(k) is not int or not 0 <= k < n for k in raw)
            or any(a >= b for a, b in zip(raw, raw[1:]))):
        raise ValueError("expected nonempty ordered feasible onset bins")
    return raw


def _pmf(raw, n):
    if type(raw) is not list or len(raw) != n:
        raise ValueError("expected one probability for every common bin")
    p = [_num(x) for x in raw]
    total = math.fsum(p)
    if any(not 0 <= x <= 1 for x in p) or abs(total - 1) > 1e-12:
        raise ValueError("invalid fitted common-bin probabilities")
    return [v / total for v in p]


def _paired_rps(ref, cand, support):
    dr, dc = 0.0, 0.0
    # Ref/candidate CDF differences, factored across squared terms.
    cuts = []
    for a, b in zip(ref[:-1], cand[:-1], strict=True):
        dr = min(1.0, dr + a)
        dc = min(1.0, dc + b)
        cuts.append((dc-dr, dc+dr))
    start = math.fsum(d*(s-2) for d,s in cuts)
    lo, hi = math.inf, -math.inf
    feasible = set(support)
    step = 0.0
    for y in range(len(ref)):
        if y in feasible:
            d = (start + step) / (len(ref)-1)
            lo, hi = min(lo,d), max(hi,d)
        if y < len(cuts):
            step += 2*cuts[y][0]
    return lo, hi


def _macro(v):
    if not v:
        return None
    def mean(a):
        return math.fsum(a) / len(a)
    return mean([mean([mean(xs) for xs in dev.values()]) for dev in v.values()])


def compare_repeat_onset_forecasts(rows, n_bins):
    """Return candidate minus reference; smaller scores are better."""
    if type(n_bins) is not int or not 2 <= n_bins <= 1025:
        raise ValueError("invalid common-bin count")
    if (type(rows) is not list or not 1 <= len(rows) <= 20_000
            or len(rows)*n_bins > 4_000_000):
        raise ValueError("invalid repeat comparison size")
    pairs, owners = set(), {}
    issued = informative = informative_issued = singleton = 0
    nll, lower, upper = [defaultdict(lambda: defaultdict(list)) for _ in range(3)]
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected paired repeat forecast fields")
        d,g,r = (row[k] for k in ("device_id","group_id","repeat_id"))
        if (not all(_canonical(x) for x in (d,g,r)) or (d,r) in pairs
                or owners.setdefault(d,g) != g):
            raise ValueError("duplicate physical repeat or inconsistent grouping")
        pairs.add((d,r))
        truth = _support(row["possible_bins"], n_bins)
        informative += len(truth) < n_bins
        singleton += len(truth) == 1
        a,b = row["reference"],row["candidate"]
        if (a is None) != (b is None):
            raise ValueError("unequal issuance cannot be a paired comparison")
        if a is None:
            continue
        issued += 1
        a,b = _pmf(a,n_bins),_pmf(b,n_bins)
        if len(truth) < n_bins:
            informative_issued += 1
            ma,mb = (math.fsum(p[i] for i in truth) for p in (a,b))
            if min(ma,mb) <= 0:
                raise ValueError("both forecasts must give positive mass to informative truth support")
            nll[g][d].append(math.log(ma)-math.log(mb))
        l,h = _paired_rps(a,b,truth)
        lower[g][d].append(l)
        upper[g][d].append(h)
    pair = [_macro(lower),_macro(upper)] if issued else None
    return dict(planned_groups=len(set(owners.values())),planned_devices=len(owners),
                planned_repeats=len(rows),issued_groups=len(lower),issued_repeats=issued,
                informative_repeats=informative,informative_issued_repeats=informative_issued,
                singleton_repeats=singleton,unknown_repeats=len(rows)-informative,
                paired_nll_delta_informative=_macro(nll),
                paired_rps_delta_bounds_all_enrolled=pair if issued==len(rows) else None,
                paired_rps_delta_bounds_issued=pair)
