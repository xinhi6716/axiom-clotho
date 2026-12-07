#!/usr/bin/env python3
"""Audit equal-lot and all-lot late-success contrasts for a frozen roster.

Each cell has two preassigned, defined binary outcomes under A and B; null
means that *original* outcome was not observed. Never encode a replacement
retry as the primary. Without additional qualified constraints the support
allows all binary completions. Keep every enrolled cell, weight lots equally
in the main average, and report all-lot strict direction separately. Neither
an unweighted finite roster nor independent logical completion implies
independent sampling or generalization to new lots. Receipt assertions
declare provenance; they cannot independently authenticate it.
An optional separately scoped pooled signed primary total constrains rather
than replaces the equal-lot estimand. An inclusive integer total range is
uncertainty over possible original totals, not a statistical confidence claim.
A qualified-but-wrong total or range can exclude
truth without making the receipt algebraically inconsistent.
 The discrete
equal-lot tie diagnostic is separate from direction: when zero is unattainable
but both signs are possible, no strict direction is supported. Large discrete
searches can be unassessed without changing the existing exact bounds. If a
straddling interval has no attainable tie, a separately bounded search can
give the nearest actually attainable value and witness on each side.
"""

import argparse
from fractions import Fraction
import json
from math import lcm
from pathlib import Path

try:
    from .audit_late_stratum_success_contrast import _fields, _identity, _unique_fields
except ImportError:
    from audit_late_stratum_success_contrast import _fields, _identity, _unique_fields


MAX_BYTES = 1_000_000
MAX_LOTS = 128
MAX_CELLS = 4096
MAX_ZERO_WORK = 200_000
MAX_CONDITIONAL_ZERO_WORK = 200_000
MAX_NEAREST_WORK = 200_000
MAX_CONDITIONAL_NEAREST_WORK = 200_000


def _id(raw):
    value = _identity(raw)
    if value != value.strip() or not value.isprintable():
        raise ValueError("noncanonical identity")
    return value


def _binary(x):
    if x is not None and (type(x) is not int or x not in (0, 1)):
        raise ValueError("primary outcomes must be 0, 1, or null")
    return x


def _direction(lo, hi):
    if lo > 0:
        return "A_GREATER"
    if hi < 0:
        return "B_GREATER"
    if lo == hi == 0:
        return "TIE"
    return None


def _bounds(lo, hi):
    return [str(lo), str(hi)]


def _zero_attainability(lots, lower, upper, lower_witness, upper_witness):
    """Find a discrete tie without treating an extremal interval as filled."""
    if not lower <= 0 <= upper:
        return dict(status="UNATTAINABLE", witness=None)
    if lower == 0 or upper == 0:
        witness = lower_witness if lower == 0 else upper_witness
        return dict(status="ATTAINABLE", witness=witness)

    # Raising one missing A from 0 to 1 or lowering a missing B from
    # 1 to 0 increments the lower lot numerator by exactly one. Thus
    # each lot may add any integer from 0 through its missing count.
    scale = lcm(*(size for size, _ in lots))
    target = int(-lower * len(lots) * scale)
    active = [(scale // size, count) for size, count in lots if count]
    remaining = sum(step * count for step, count in active)
    states = {0: (None, 0)}
    layers = []
    work = 0
    for step, count in active:
        remaining -= step * count
        next_states = {}
        for total in states:
            low = max(0, (target - remaining - total + step - 1) // step)
            high = min(count, (target - total) // step)
            work += 1 + max(0, high - low + 1)
            if work > MAX_ZERO_WORK:
                return dict(status="UNASSESSED_WORK_LIMIT", witness=None)
            for delta in range(low, high + 1):
                next_states.setdefault(total + delta * step, (total, delta))
        if not next_states:
            return dict(status="UNATTAINABLE", witness=None)
        layers.append(next_states)
        states = next_states

    return dict(status="ATTAINABLE", witness=_replay_assignment(
        active, layers, target, lower_witness, upper_witness))


def _replay_assignment(active, layers, total, lower_witness, upper_witness):
    deltas = []
    for layer in reversed(layers):
        total, delta = layer[total]
        deltas.append(delta)
    deltas.reverse()

    witness, pos = [], 0
    for (_, count), delta in zip(active, deltas, strict=True):
        witness.extend(upper_witness[pos:pos+delta])
        witness.extend(lower_witness[pos+delta:pos+count])
        pos += count
    return witness


def _nearest_signed(lots, lower, lower_witness, upper_witness):
    # Unlike a tie-only DP, cannot discard every state that cannot reach
    # zero: some of those states may be needed by the closest neighbors.
    scale = lcm(*(size for size, _ in lots))
    denominator = len(lots) * scale
    target = int(-lower * denominator)
    active = [(scale // size, count) for size, count in lots if count]
    states = {0: (None, 0)}
    layers = []
    work = 0
    for step, count in active:
        work += len(states) * (count + 1)
        if work > MAX_NEAREST_WORK:
            return dict(status="UNASSESSED_WORK_LIMIT", negative=None, positive=None)
        next_states = {}
        for total in states:
            for delta in range(count + 1):
                next_states.setdefault(total + delta * step, (total, delta))
        layers.append(next_states)
        states = next_states

    def side(total):
        return dict(contrast=str(Fraction(total - target, denominator)),
                    witness=_replay_assignment(active, layers, total,
                                               lower_witness, upper_witness))
    return dict(status="ATTAINABLE_ON_BOTH_SIDES",
                negative=side(max(total for total in states if total < target)),
                positive=side(min(total for total in states if total > target)))


def _conditional_zero(sizes, base, needs, lower_witness, upper_witness):
    """Find a replayable zero among assignments consistent with the pooled total band."""
    scale = lcm(*(size for size, _ in sizes))
    target = int(-base*scale)
    active = [(scale//size, count) for size,count in sizes if count]
    remaining_count = sum(count for _,count in active)
    remaining_weight = sum(step*count for step,count in active)
    need_min, need_max = needs
    states = {(0,0): (None,0)}
    layers = []
    work = 0
    for step,count in active:
        remaining_count -= count
        remaining_weight -= count*step
        next_states = {}
        for (qty,weight) in states:
            lo = max(0, need_min-remaining_count-qty,
                     (target-remaining_weight-weight+step-1)//step)
            hi = min(count, need_max-qty, (target-weight)//step)
            work += 1+max(0,hi-lo+1)
            if work > MAX_CONDITIONAL_ZERO_WORK:
                return "UNASSESSED_WORK_LIMIT", None, None
            for dx in range(lo,hi+1):
                next_states.setdefault((qty+dx, weight+dx*step), ((qty,weight),dx))
        if not next_states:
            return "UNATTAINABLE", None, None
        layers.append(next_states)
        states = next_states
    end = min((key for key in states if key[1]==target and need_min<=key[0]<=need_max),
              default=None)
    if end is None:
        return "UNATTAINABLE", None, None
    return ("ATTAINABLE", end[0],
            _replay_assignment(active,layers,end,lower_witness,upper_witness))


def _conditional_nearest_signed(sizes, base, needs, low_total,
                                lower_witness, upper_witness):
    """Find closest nonzero contrasts in qualified completions, not the hull."""
    scale = lcm(*(size for size,_ in sizes))
    target = int(-base*scale)
    denominator = len(sizes)*scale
    active = [(scale//size,count) for size,count in sizes if count]
    remaining = sum(count for _,count in active)
    need_min, need_max = needs
    states = {(0,0): (None,0)}
    layers = []
    work = 0
    for weight,count in active:
        remaining -= count
        next_states = {}
        for qty,weighted in states:
            lower = max(0,need_min-qty-remaining)
            upper = min(count,need_max-qty)
            work += 1+max(0,upper-lower+1)
            if work > MAX_CONDITIONAL_NEAREST_WORK:
                return dict(status="UNASSESSED_WORK_LIMIT", negative=None, positive=None)
            for moved in range(lower,upper+1):
                key = (qty+moved,weighted+moved*weight)
                next_states.setdefault(key, ((qty,weighted),moved))
        layers.append(next_states)
        states = next_states

    negative = max((key for key in states if key[1]<target),
                   key=lambda key: (key[1],-key[0]))
    positive = min((key for key in states if key[1]>target),
                   key=lambda key: (key[1],key[0]))

    def report(key):
        return dict(contrast=str(Fraction(key[1]-target,denominator)),
                    witness_signed_pooled_total=low_total+key[0],
                    witness=_replay_assignment(active,layers,key,lower_witness,upper_witness))

    return dict(status="ATTAINABLE_ON_BOTH_SIDES",
                negative=report(negative),positive=report(positive))


def _conditional_total(raw, scopes, sizes, intervals, low_total, high_total,
                       lower_witness, upper_witness):
    """Constrain the finite completion set by a separately declared original total."""
    is_range = type(raw) is dict and "signed_primary_total_range" in raw
    key = "signed_primary_total_range" if is_range else "signed_primary_total"
    _fields(raw, (*scopes, "same_frozen_roster_primary_outcomes", key))
    if any(_id(raw[k]) != v for k, v in scopes.items()):
        raise ValueError("pooled signed total scope differs from frozen roster or conditions")
    if raw["same_frozen_roster_primary_outcomes"] is not True:
        raise ValueError("pooled signed total requires the same original primary roster")
    declared = raw[key] if is_range else [raw[key], raw[key]]
    if (type(declared) is not list or len(declared) != 2 or
            any(type(x) is not int or abs(x) > MAX_CELLS for x in declared) or
            declared[0] > declared[1]):
        raise ValueError("expected a bounded ordered signed primary total or inclusive range")
    a, b = max(declared[0],low_total), min(declared[1],high_total)
    if a > b:
        raise ValueError("pooled signed total incompatible with original primary receipts")
    need_min, need_max = a-low_total, b-low_total
    starts, offset = [], 0
    for size, missing in sizes:
        starts.append(offset)
        offset += missing
    base = sum(lo for lo, _ in intervals)
    def completion(flips):
        witness = []
        for i, (_, count) in enumerate(sizes):
            start = starts[i]
            change = flips[i]
            witness.extend(upper_witness[start:start+change])
            witness.extend(lower_witness[start+change:start+count])
        return witness

    numerators = [int(baseline*size) for (size,_),(baseline,_) in
                  zip(sizes, intervals, strict=True)]

    def sign_limits(i, positive):
        missing = sizes[i][1]
        n = numerators[i]
        return ((max(0,1-n), missing) if positive else
                (0,min(missing,-1-n)))

    def sign_witness(limits):
        absent = {"possible":False, "witness":None,
                  "witness_signed_pooled_total":None}
        if any(lo > hi for lo,hi in limits):
            return absent
        lo, hi = sum(u for u,_ in limits), sum(v for _,v in limits)
        target = max(lo,need_min)
        if target > min(hi,need_max):
            return absent
        remainder = target-lo
        flips = []
        for u,v in limits:
            extra = min(remainder,v-u)
            flips.append(u+extra)
            remainder -= extra
        return {"possible":True, "witness":completion(flips),
                "witness_signed_pooled_total":low_total+target}

    def common_sign(positive):
        return sign_witness([sign_limits(i,positive) for i in range(len(sizes))])

    def opposing_signs():
        # A and B can each be marginally possible in separate completions.
        # They coexist only if the two strict restrictions and the remaining
        # lot capacities can meet the very same pooled total in one world.
        capacity = high_total-low_total
        for a_lot, (_,a_count) in enumerate(sizes):
            a_lo,a_hi = sign_limits(a_lot,True)
            if a_lo > a_hi:
                continue
            for b_lot, (_,b_count) in enumerate(sizes):
                if a_lot == b_lot:
                    continue
                b_lo,b_hi = sign_limits(b_lot,False)
                if (b_lo > b_hi or a_lo+b_lo > need_max or
                        a_hi+b_hi+capacity-a_count-b_count < need_min):
                    continue
                limits = [(0,m) for _,m in sizes]
                limits[a_lot] = a_lo,a_hi
                limits[b_lot] = b_lo,b_hi
                return {**sign_witness(limits),
                        "a_lot_input_index":a_lot, "b_lot_input_index":b_lot}
        return {"possible":False, "witness":None,
                "witness_signed_pooled_total":None,
                "a_lot_input_index":None, "b_lot_input_index":None}

    def extremum(maximize, need):
        # All unit adjustments have positive equal-lot value, so the
        # least/greatest feasible totals carry global min/max, respectively.
        # With total fixed, greedy allocation by 1/size is exact.
        left, shift = need, Fraction(0)
        flips = {}
        for i in sorted(range(len(sizes)), key=lambda j: sizes[j][0],
                        reverse=not maximize):
            size, missing = sizes[i]
            take = min(left, missing)
            shift += Fraction(take, size)
            left -= take
            flips[i] = take
        return (base+shift)/len(sizes), completion(flips)
    lo, lw = extremum(False, need_min)
    hi, hw = extremum(True, need_max)
    per_lot = []
    for (size, missing), (baseline, _) in zip(sizes, intervals, strict=True):
        least = max(0, need_min - (high_total-low_total-missing))
        most = min(missing, need_max)
        per_lot.append((baseline+Fraction(least,size), baseline+Fraction(most,size)))
    uniform = ("A_GREATER" if all(a > 0 for a,_ in per_lot) else
               "B_GREATER" if all(b < 0 for _,b in per_lot) else None)
    total_report = ({"status": "CONDITIONAL_ON_DECLARED_PRIMARY_TOTAL_RANGE",
                     "declared_signed_pooled_total_range": declared,
                     "feasible_signed_pooled_total_range": [a,b]}
                    if is_range else
                    {"status": "CONDITIONAL_ON_DECLARED_EXACT_PRIMARY_TOTAL",
                     "signed_pooled_total": a})
    if lo == 0 or hi == 0:
        tie_status, tie_count, tie_witness = ("ATTAINABLE", a, lw) if lo == 0 else ("ATTAINABLE", b, hw)
    elif lo < 0 < hi:
        tie_status, used, tie_witness = _conditional_zero(
            sizes, base, (need_min,need_max), lower_witness,upper_witness)
        tie_count = None if used is None else low_total+used
    else:
        tie_status, tie_count, tie_witness = "UNATTAINABLE", None, None
    tie = {"status": tie_status,
           "witness_signed_pooled_total": tie_count, "witness": tie_witness}
    if lo < 0 < hi and tie_status == "UNATTAINABLE":
        tie["nearest_signed"] = _conditional_nearest_signed(
            sizes,base,(need_min,need_max),low_total,lower_witness,upper_witness)
    return {**total_report, "equal_lot_bounds": _bounds(lo, hi),
            "equal_lot_direction": _direction(lo, hi), "all_lots_strict_direction": uniform,
            "all_lots_common_sign_feasibility": {
                "a_greater": common_sign(True), "b_greater": common_sign(False)},
            "opposing_strict_lot_signs_feasibility": opposing_signs(),
            "equal_lot_zero_attainability": tie,
            "per_lot_bounds_in_input_order": [_bounds(a,b) for a,b in per_lot],
            "endpoint_witnesses": {"lower": lw, "upper": hw}}


def audit(data):
    required = ("roster_id", "endpoint_scope_id", "a_condition_id", "b_condition_id",
                "frozen_disjoint_exhaustive_lots", "primary_outcomes_defined_binary", "lots")
    has_total = type(data) is dict and "pooled_primary_total" in data
    _fields(data, required+("pooled_primary_total",) if has_total else required)
    scopes = {k: _id(data[k]) for k in ("roster_id", "endpoint_scope_id",
                                      "a_condition_id", "b_condition_id")}
    if scopes["a_condition_id"] == scopes["b_condition_id"]:
        raise ValueError("A and B conditions must differ")
    if data["frozen_disjoint_exhaustive_lots"] is not True:
        raise ValueError("require frozen, disjoint, exhaustive lot membership")
    if data["primary_outcomes_defined_binary"] is not True:
        raise ValueError("require defined binary primary outcomes")
    lots = data["lots"]
    if type(lots) is not list or not 1 <= len(lots) <= MAX_LOTS:
        raise ValueError("invalid number of enrolled lots")
    lot_ids, cell_ids = set(), set()
    summaries, lower_witness, upper_witness = [], [], []
    intervals, lot_sizes_and_missing = [], []
    low_total = high_total = 0
    for lot in lots:
        _fields(lot, ("lot_id", "cells"))
        lid = _id(lot["lot_id"])
        if lid in lot_ids:
            raise ValueError("duplicate lot identity")
        lot_ids.add(lid)
        cells = lot["cells"]
        if type(cells) is not list or not 1 <= len(cells) <= MAX_CELLS-len(cell_ids):
            raise ValueError("invalid enrolled cell count")
        lo_sum = hi_sum = missing = 0
        for cell in cells:
            _fields(cell, ("cell_id", "a_primary", "b_primary"))
            cid = _id(cell["cell_id"])
            if cid in cell_ids:
                raise ValueError("duplicate physical cell identity")
            cell_ids.add(cid)
            a, b = _binary(cell["a_primary"]), _binary(cell["b_primary"])
            lo_a, hi_a = (0, 1) if a is None else (a, a)
            lo_b, hi_b = (0, 1) if b is None else (b, b)
            lo_sum += lo_a-hi_b
            hi_sum += hi_a-lo_b
            # Only assignments absent from the receipt appear in witnesses.
            for arm, value, low, high in (("A", a, lo_a, hi_a), ("B", b, hi_b, lo_b)):
                if value is None:
                    missing += 1
                    lower_witness.append(dict(cell_id=cid, arm=arm, value=low))
                    upper_witness.append(dict(cell_id=cid, arm=arm, value=high))
        lo, hi = Fraction(lo_sum, len(cells)), Fraction(hi_sum, len(cells))
        intervals.append((lo, hi))
        lot_sizes_and_missing.append((len(cells), missing))
        summaries.append(dict(lot_id=lid, enrolled_cells=len(cells),
                              missing_primary_outcomes=missing, bounds=_bounds(lo, hi),
                              direction=_direction(lo, hi)))
        low_total += lo_sum
        high_total += hi_sum

    lows, highs = zip(*intervals)
    equal_lo, equal_hi = sum(lows)/len(lots), sum(highs)/len(lots)
    tie = _zero_attainability(lot_sizes_and_missing, equal_lo, equal_hi,
                              lower_witness, upper_witness)
    if tie["status"] == "UNATTAINABLE" and equal_lo < 0 < equal_hi:
        tie["nearest_signed"] = _nearest_signed(
            lot_sizes_and_missing, equal_lo, lower_witness, upper_witness)
    n = len(cell_ids)
    pooled_lo, pooled_hi = Fraction(low_total, n), Fraction(high_total, n)
    # All adverse (favorable) assignments attain every lower (upper) lot
    # bound simultaneously, including the earliest limiting lot.
    uniform = ("A_GREATER" if min(lows) > 0 else
               "B_GREATER" if max(highs) < 0 else None)
    result = dict(
        **scopes, enrolled_cells=n, lot_results=summaries,
        equal_lot=dict(bounds=_bounds(equal_lo, equal_hi),
                       direction=_direction(equal_lo, equal_hi)),
        equal_lot_zero_attainability=tie,
        pooled_cell=dict(bounds=_bounds(pooled_lo, pooled_hi),
                         direction=_direction(pooled_lo, pooled_hi)),
        all_lots=dict(strict_direction=uniform,
                      all_a_greater_possible=min(highs) > 0,
                      all_b_greater_possible=max(lows) < 0,
                      minimum_lot_bounds=_bounds(min(lows), min(highs)),
                      maximum_lot_bounds=_bounds(max(lows), max(highs))),
        endpoint_witnesses=dict(lower=lower_witness, upper=upper_witness),
    )
    if has_total:
        result["given_pooled_primary_total"] = _conditional_total(
            data["pooled_primary_total"], scopes, lot_sizes_and_missing, intervals,
            low_total, high_total, lower_witness, upper_witness)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            payload = stream.read(MAX_BYTES+1)
        if len(payload) > MAX_BYTES:
            raise ValueError("receipt exceeds byte limit")
        data = json.loads(payload, object_pairs_hook=_unique_fields)
        result = audit(data)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"receipt rejected: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
