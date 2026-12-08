"""Prepare complete-device repeat-history folds without current-query outcomes."""
from dataclasses import dataclass

from tools.iv_repeat_history import CompletedSweep, ProspectiveSweep, previous_sweep_features

@dataclass(frozen=True)
class Sweep:
    device: str
    group: str
    ordinal: int
    clock: str
    starts: int | None
    completed: int | None
    observed: int

def _cohort(rows, n_bins):
    if type(n_bins) is not int or n_bins < 3:
        raise ValueError("invalid declared class count")
    groups, records = {}, {}
    for row in rows:
        if not all(type(v) is str and v.strip() for v in (row.device,row.group,row.clock)):
            raise ValueError("empty or invalid identity")
        if type(row.ordinal) is not int or row.ordinal < 1:
            raise ValueError("invalid ordinal")
        if type(row.observed) is not int or not 0 <= row.observed < n_bins:
            raise ValueError("observed bin outside frozen class roster")
        key = row.device,row.ordinal
        if key in records or groups.setdefault(row.device,row.group) != row.group:
            raise ValueError("duplicate repeat or ambiguous physical-device genealogy")
        records[key] = row
    if len(groups) < 2:
        raise ValueError("at least two physical devices are required")
    keys = sorted(records)
    completed = [CompletedSweep(r.device,r.ordinal,
                 r.completed if type(r.completed) is int and type(r.starts) is int and r.completed > r.starts else None,
                 r.observed,r.clock) for r in records.values()]
    queries = [ProspectiveSweep(r.device,r.ordinal,r.starts,r.clock) for r in (records[k] for k in keys)]
    features = previous_sweep_features(completed, queries)
    return keys, groups, records, dict(zip(keys,[f.signed_endpoint_bin for f in features]))

def prepare_history_folds(rows, *, axis, n_bins=22):
    """Produce separable train, query, and truth for an out-of-device benchmark.

    For a held device, previously completed observations can be used only as
    the live lag feature at a later query; none enter fitted training pairs.
    A score is post-observation continuation, not a virgin-device forecast.
    Callers must physically separate query and truth before invoking predict.
    """
    if axis not in ("device","group"):
        raise ValueError("axis must be device or group")
    keys, groups, records, prev = _cohort(rows,n_bins)
    owners = (lambda key:key[0]) if axis=="device" else (lambda key:groups[key[0]])
    helds = sorted(set(map(owners,keys)))
    if len(helds) < 2:
        raise ValueError("axis must have at least two independent holdout units")
    folds = {}
    for held in helds:
        tr = [k for k in keys if owners(k)!=held]
        te = [k for k in keys if owners(k)==held]
        folds[held] = {
            "train":[[prev[k],records[k].observed] for k in tr],
            "queries":[prev[k] for k in te],
            "truth":[[k[0],k[1],groups[k[0]],records[k].observed] for k in te],
        }
    return folds
