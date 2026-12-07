"""Score predeclared first-attainment distributions at one branch and threshold.

Bin zero denotes already at threshold on the first knot, the final bin denotes
no sampled attainment, and interior bins denote sampled onset intervals.
Unknown observations and abstentions remain in the planned denominator.
Proper scores are conditional on an issued prediction and a known observation;
they do not certify performance on unsupported or absent measurements.
"""
from collections import Counter, defaultdict
from math import fsum, isclose

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .compose_iv_physics_residual import _num
else:
    from build_predictive_iv_folds import _canonical
    from compose_iv_physics_residual import _num

STATES = ("INITIAL_AT_OR_ABOVE", "LATER_ON_GRID", "NO_ATTAINMENT_ON_GRID")
FIELDS = {"device_id", "group_id", "observed_bin", "probabilities", "predicted_bin"}


def _bin(value, n):
    if value is not None and (type(value) is not int or not 0 <= value < n):
        raise ValueError("onset bin must be an enrolled integer index or null")
    return value


def _state(i, n, missing):
    if i is None:
        return missing
    return STATES[0] if i == 0 else STATES[-1] if i == n - 1 else STATES[1]


def _mass(raw, n):
    if type(raw) is not list or len(raw) != n:
        raise ValueError("wrong number of onset probability bins")
    p = [_num(v) for v in raw]
    if any(not 0 <= v <= 1 for v in p):
        raise ValueError("onset probability outside [0,1]")
    total = fsum(p)
    if not isclose(total, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("onset probabilities do not sum to one")
    return [v / total for v in p]


def _proper(p, y):
    cdf = 0.0
    squared = []
    for i, mass in enumerate(p[:-1]):
        cdf += mass
        squared.append((cdf - (y <= i)) ** 2)
    state = _state(y, len(p), None)
    weights = (p[0], fsum(p[1:-1]), p[-1])
    return (fsum(squared) / (len(p) - 1),
            fsum((mass - (s == state)) ** 2 for s, mass in zip(STATES, weights)))


def _mean(items):
    return fsum(items) / len(items) if items else None


def _by_group(groups, field):
    group_means = [_mean(g[field]) for g in groups]
    retained = [v for v in group_means if v is not None]
    return _mean(retained), len(retained)


def score_onset_distributions(rows, n_bins):
    """Score one explicit roster (one row per device, including missing rows).

    Group-macro scores give each group with comparable observations equal
    weight, then average eligible devices within group. The planned accuracy
    bounds include every enrolled group and device. Abstention is a failure to
    issue, not a possible hit; unknown truth can raise only the upper bound
    for issued forecasts. This API cannot certify independence or grouping.
    """
    if type(n_bins) is not int or not 3 <= n_bins <= 4097:
        raise ValueError("expected 3 to 4097 ordered onset bins")
    if type(rows) is not list or not 1 <= len(rows) <= 4096:
        raise ValueError("expected a bounded nonempty enrolled roster")
    groups = defaultdict(lambda: dict(planned=0, observed=0, issued=0, paired=0, rps=[],
                                     brier=[], exact=[], state=[], later_error=[]))
    seen = set()
    joint = Counter()
    for row in rows:
        if type(row) is not dict or row.keys() != FIELDS:
            raise ValueError("unexpected onset scoring fields")
        d, g = row["device_id"], row["group_id"]
        if not _canonical(d) or not _canonical(g) or d in seen:
            raise ValueError("expected unique canonical enrolled devices and groups")
        seen.add(d)
        y, pred = (_bin(row[k], n_bins) for k in ("observed_bin", "predicted_bin"))
        p = row["probabilities"]
        if (p is None) != (pred is None):
            raise ValueError("point bin and probability distribution must be jointly issued")
        if p is not None:
            p = _mass(p, n_bins)
        obs_s, pred_s = (_state(y, n_bins, "UNKNOWN"), _state(pred, n_bins, "ABSTAIN"))
        joint[obs_s, pred_s] += 1
        q = groups[g]
        q["planned"] += 1
        q["observed"] += y is not None
        q["issued"] += p is not None
        if p is None or y is None:
            continue
        q["paired"] += 1
        rps, brier = _proper(p, y)
        q["rps"].append(rps)
        q["brier"].append(brier)
        q["exact"].append(pred == y)
        q["state"].append(pred_s == obs_s)
        if obs_s == pred_s == STATES[1]:
            q["later_error"].append(abs(y - pred))
    values = tuple(groups[g] for g in sorted(groups))
    counts = {k: sum(v[k] for v in values) for k in ("planned", "observed", "issued", "paired")}
    exact = sum(sum(v["exact"]) for v in values)
    state = sum(sum(v["state"]) for v in values)
    later = sum(len(v["later_error"]) for v in values)
    metric = dict(zip(("macro_rps", "macro_state_brier", "macro_paired_later_mae_bins"),
                      (_by_group(values, k)[0] for k in ("rps","brier","later_error"))))
    def accuracy_bounds(field):
        lower = [sum(g[field]) / g["planned"] for g in values]
        upper = [(sum(g[field]) + g["issued"] - g["paired"]) / g["planned"] for g in values]
        return [_mean(lower), _mean(upper)]
    return dict(counts, **metric, planned_groups=len(values),
                scored_groups=_by_group(values, "rps")[1], later_paired=later,
                later_paired_groups=_by_group(values, "later_error")[1],
                exact_bin_hits=exact, state_hits=state,
                macro_exact_bin_accuracy_bounds_all_enrolled=accuracy_bounds("exact"),
                macro_state_accuracy_bounds_all_enrolled=accuracy_bounds("state"),
                confusion={a:{b:joint[a,b] for b in (*STATES, "ABSTAIN")}
                           for a in (*STATES, "UNKNOWN")})
