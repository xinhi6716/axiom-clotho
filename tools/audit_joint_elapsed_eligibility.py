#!/usr/bin/env python3
"""Audit joint elapsed-window eligibility of two identified read records.

Integer tick model: elapsed = displayed read tick - displayed program tick
+ program epoch offset - read epoch offset + per-read residual. Shared
epoch IDs share one offset in the independently qualified model; distinct
epochs and both residuals use rectangular interval support. Inputs do not
authenticate epoch linkage. Elapsed is nonnegative and the window is
inclusive. When epoch linkage is ambiguous, an independently certified
exhaustive lineage model can supply several fixed record-to-epoch assignments
and their offset boxes. We union whole scenarios, never mix epochs between
hypotheses or choose the first plausible one. This neither identifies the
intended read nor permits replacing it. An optional independent primary-read
receipt binds the planned attempt and active revision to one record, then
reports that record's timing projection even when the two-record answer is
ambiguous. It does not infer that an eligible retry is a substitute.
"""

import argparse
from itertools import product
import json
from pathlib import Path

try:
    from .audit_late_stratum_success_contrast import _count, _fields, _identity, _unique_fields
except ImportError:
    from audit_late_stratum_success_contrast import _count, _fields, _identity, _unique_fields


MAX_BYTES = 64_000
MAX_TICK = 10**12
MAX_HYPOTHESES = 16


class _NoElapsedSupport(ValueError):
    pass


def _interval(obj, minimum=-MAX_TICK):
    if type(obj) is not list or len(obj) != 2:
        raise ValueError("expected an inclusive two-tick interval")
    lo = _count(obj[0], minimum, MAX_TICK)
    return lo, _count(obj[1], lo, MAX_TICK)


def _solution(n, edges):
    """Return integer potentials satisfying the difference constraints, or None."""
    x = [0]*n
    for _ in range(n):
        changed = False
        for left, right, upper in edges:  # x[right] - x[left] <= upper
            trial = x[left]+upper
            if trial < x[right]:
                x[right] = trial
                changed = True
        if not changed:
            return [v-x[0] for v in x]
    return None


def _audit_fixed(data):
    _fields(data, ("scope_id", "tick_unit", "timing_source_id", "window_inclusive",
                   "program", "candidates", "clock_model"))
    scope, unit, timing = (_identity(data[k]) for k in ("scope_id", "tick_unit",
                                                       "timing_source_id"))
    w0, w1 = _interval(data["window_inclusive"], 0)
    program = data["program"]
    event_fields = ("record_id", "epoch_id", "reported_tick")
    _fields(program, event_fields)
    program_id, program_epoch = (_identity(program[k]) for k in ("record_id", "epoch_id"))
    pt = _count(program["reported_tick"], -MAX_TICK, MAX_TICK)
    candidates = data["candidates"]
    if type(candidates) is not list or len(candidates) != 2:
        raise ValueError("require exactly two frozen read candidates")
    epochs = {program_epoch}
    ids, records = [], []
    for c in candidates:
        _fields(c, (*event_fields, "residual_interval"))
        ids.append(_identity(c["record_id"]))
        epoch = _identity(c["epoch_id"])
        epochs.add(epoch)
        records.append((epoch, _count(c["reported_tick"], -MAX_TICK, MAX_TICK)-pt,
                        _interval(c["residual_interval"])))
    if len({program_id, *ids}) != 3:
        raise ValueError("program and read records must be distinct")
    model = data["clock_model"]
    _fields(model, ("scope_id", "tick_unit", "source_id", "independently_certified",
                    "cross_epoch_cartesian", "offset_intervals"))
    src = _identity(model["source_id"])
    if (_identity(model["scope_id"]) != scope or _identity(model["tick_unit"]) != unit
            or src == timing or model["independently_certified"] is not True
            or model["cross_epoch_cartesian"] is not True):
        raise ValueError("require separately qualified same-scope clock intervals")
    offsets = model["offset_intervals"]
    _fields(offsets, epochs)
    index = {name: i for i,name in enumerate(sorted(epochs),1)}
    base_edges = []
    for epoch, i in index.items():
        lo, hi = _interval(offsets[epoch])
        base_edges.extend(((0,i,hi),(i,0,-lo)))
    options = [(1,w0,w1),(0,w1+1,None)]
    if w0:
        options.append((0,0,w0-1))
    witnesses = {}
    p = index[program_epoch]
    for choice in product(options, repeat=2):
        mask = choice[0][0]+2*choice[1][0]
        if mask in witnesses:
            continue
        edges = base_edges.copy()
        for (_, low, high), (epoch, d, (rlo,rhi)) in zip(choice,records):
            r = index[epoch]
            # Eliminate the residual from low <= d+P-R+residual <= high.
            edges.append((p,r,-(low-d-rhi)))
            if high is not None:
                edges.append((r,p,high-d-rlo))
        values = _solution(len(index)+1,edges)
        if values is None:
            continue
        residuals, elapsed_ticks = [], []
        for (_, low, _), (epoch, d, (rlo,_)) in zip(choice,records):
            correction = d+values[p]-values[index[epoch]]
            residual = max(rlo,low-correction)
            residuals.append(residual)
            elapsed_ticks.append(correction+residual)
        witnesses[mask] = dict(epoch_offsets={e:values[i] for e,i in index.items()},
                               residuals=residuals, elapsed_ticks=elapsed_ticks)
    masks = sorted(witnesses)
    if not masks:
        raise _NoElapsedSupport("clock evidence conflicts with nonnegative elapsed time")
    unique = ids[0] if masks == [1] else ids[1] if masks == [2] else None
    return dict(scope_id=scope, tick_unit=unit, clock_source_id=src, program_record_id=program_id,
                candidate_record_ids=ids, window_inclusive=[w0,w1], eligible_masks=masks,
                witnesses={str(m):witnesses[m] for m in masks}, unique_eligible_record_id=unique)


def _audit_hypotheses(data):
    key_fields = ("scope_id", "tick_unit", "timing_source_id", "window_inclusive")
    _fields(data, (*key_fields, "program", "candidates", "lineage_model"))
    scope, unit, timing = (_identity(data[k]) for k in key_fields[:3])
    model = data["lineage_model"]
    _fields(model, ("scope_id", "tick_unit", "source_id", "independently_certified",
                    "exhaustive", "hypotheses"))
    lineage_source = _identity(model["source_id"])
    if (_identity(model["scope_id"]) != scope or _identity(model["tick_unit"]) != unit
            or lineage_source == timing or model["independently_certified"] is not True
            or model["exhaustive"] is not True):
        raise ValueError("require separate certified exhaustive same-scope epoch lineage")
    program, reads = data["program"], data["candidates"]
    efields = ("record_id", "reported_tick")
    _fields(program, efields)
    if type(reads) is not list or len(reads) != 2:
        raise ValueError("require exactly two frozen read candidates")
    for row in reads:
        _fields(row, (*efields, "residual_interval"))
    pid = _identity(program["record_id"])
    ids = [_identity(row["record_id"]) for row in reads]
    if len({pid,*ids}) != 3:
        raise ValueError("program and read records must be distinct")
    raw = model["hypotheses"]
    if type(raw) is not list or not 1 <= len(raw) <= MAX_HYPOTHESES:
        raise ValueError("expected a nonempty bounded hypothesis list")
    hypotheses = {}
    for row in raw:
        _fields(row, ("hypothesis_id", "record_to_epoch", "clock_model"))
        key = _identity(row["hypothesis_id"])
        if key in hypotheses:
            raise ValueError("duplicate epoch hypothesis identifier")
        epochs = row["record_to_epoch"]
        _fields(epochs, {pid, *ids})
        for epoch in epochs.values():
            _identity(epoch)
        clock = row["clock_model"]
        if type(clock) is not dict or _identity(clock.get("source_id")) == lineage_source:
            raise ValueError("offset certificate must be separate from the lineage source")
        hypotheses[key] = dict(**{k:data[k] for k in key_fields},
                               program=dict(program, epoch_id=epochs[pid]),
                               candidates=[dict(r,epoch_id=epochs[i]) for r,i in zip(reads,ids)],
                               clock_model=clock)
    feasible, incompatible, witnesses = [], [], {}
    for key,d in sorted(hypotheses.items()):
        try:
            result = _audit_fixed(d)
        except _NoElapsedSupport:
            incompatible.append(key)
            continue
        feasible.append(dict(hypothesis_id=key, eligible_masks=result["eligible_masks"]))
        for mask,w in result["witnesses"].items():
            witnesses.setdefault(mask,dict(hypothesis_id=key, **w))
    if not witnesses:
        raise _NoElapsedSupport("all certified hypotheses conflict with nonnegative elapsed time")
    masks = sorted(int(key) for key in witnesses)
    unique = ids[0] if masks == [1] else ids[1] if masks == [2] else None
    return dict(scope_id=scope, tick_unit=unit, lineage_source_id=lineage_source,
                program_record_id=pid,candidate_record_ids=ids,
                window_inclusive=data["window_inclusive"], eligible_masks=masks,
                feasible_hypotheses=feasible, incompatible_hypotheses=incompatible,
                witnesses={str(m):witnesses[str(m)] for m in masks}, unique_eligible_record_id=unique)


def _primary_timing(data, receipt, out):
    required = ("scope_id", "tick_unit", "source_id", "program_record_id", "primary_record_id",
                "attempt_id", "active_revision_id", "independently_certified")
    _fields(receipt, required)
    source = _identity(receipt["source_id"])
    certified = {data["timing_source_id"]}
    if "lineage_model" in data:
        model = data["lineage_model"]
        certified.add(model["source_id"])
        certified.update(h["clock_model"]["source_id"] for h in model["hypotheses"])
    else:
        certified.add(data["clock_model"]["source_id"])
    if (receipt["independently_certified"] is not True or source in certified
            or _identity(receipt["scope_id"]) != out["scope_id"]
            or _identity(receipt["tick_unit"]) != out["tick_unit"]
            or _identity(receipt["program_record_id"]) != out["program_record_id"]):
        raise ValueError("require a separate qualified same-scope primary-read receipt")
    record = _identity(receipt["primary_record_id"])
    if record not in out["candidate_record_ids"]:
        raise ValueError("primary-read receipt does not identify a supplied candidate")
    attempt = _identity(receipt["attempt_id"])
    revision = _identity(receipt["active_revision_id"])
    bit = 1 << out["candidate_record_ids"].index(record)
    examples = {"in_window": None, "outside_window": None}
    for mask in out["eligible_masks"]:
        key = "in_window" if mask & bit else "outside_window"
        if examples[key] is None:
            examples[key] = dict(mask=mask, **out["witnesses"][str(mask)])
    status = ("OUTSIDE_WINDOW_ALL" if examples["in_window"] is None else
              "IN_WINDOW_ALL" if examples["outside_window"] is None else "AMBIGUOUS")
    return dict(source_id=source, primary_record_id=record, attempt_id=attempt,
                active_revision_id=revision, status=status,
                substitution_allowed=False, witnesses=examples)


def audit(data):
    primary_present = type(data) is dict and "primary_receipt" in data
    if primary_present:
        receipt = data["primary_receipt"]
        data = {k:v for k,v in data.items() if k != "primary_receipt"}
    out = (_audit_hypotheses(data) if type(data) is dict and "lineage_model" in data
           else _audit_fixed(data))
    if primary_present:
        out["primary_timing"] = _primary_timing(data, receipt, out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.input.open("rb") as f:
            raw = f.read(MAX_BYTES+1)
        if len(raw) > MAX_BYTES:
            raise ValueError("input exceeds receipt byte limit")
        out = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
