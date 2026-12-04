#!/usr/bin/env python3
"""Qualify a predeclared passive-load matrix before any device-history test.

The plan fixes each run, selected event IDs, clock bounds, resistance bands, sign and
tolerances; the separate receipt provides attained DUT voltage envelopes and
signed return-current events. An admitted voltage enclosure must already
include low-node and fixture uncertainty. Piecewise-linear bounds here are
conditional on that declaration, not proof of analog behavior between samples.
A complete event aperture must be inside the same qualified plateau for
every admitted clock offset. Use an extrema bound, not a point evaluation
or an assumption about the instrument's averaging kernel. This tool does
not read native files, establish clock equivalence or qualify active DUTs.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
    from . import (audit_wgfmu_aperture_containment as aperture,
                   audit_wgfmu_attained_plateau as plateau,
                   audit_wgfmu_passive_load as passive)
else:
    from audit_paired_current_dwell import number, unique_fields
    import audit_wgfmu_aperture_containment as aperture
    import audit_wgfmu_attained_plateau as plateau
    import audit_wgfmu_passive_load as passive

MAX_BYTES = 3_000_000
SHA = re.compile(r"[a-f0-9]{64}\Z")
IDENT = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")


def _verified(raw, pin):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("receipt must be bounded, nonempty bytes")
    if type(pin) is not str or not SHA.fullmatch(pin) or sha256(raw).hexdigest() != pin:
        raise ValueError("external SHA-256 mismatch")
    return json.loads(raw.decode(), object_pairs_hook=unique_fields)


def _rows(rows, key, fields, limit):
    if type(rows) is not list or not 1 <= len(rows) <= limit:
        raise ValueError("invalid or excessive roster")
    index = {}
    for row in rows:
        if type(row) is not dict or row.keys() != fields:
            raise ValueError("unexpected roster fields")
        name = row[key]
        if type(name) is not str or not IDENT.fullmatch(name) or name in index:
            raise ValueError("invalid or duplicate roster ID")
        index[name] = row
    return index


def _pair(values):
    if type(values) is not list or len(values) != 2:
        raise ValueError("expected closed interval")
    lo, hi = map(number, values)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


def _delay_envelope(event, role, offset):
    t, a = number(event["time_s"]), number(event["aperture_s"])
    if a <= 0:
        raise ValueError("positive event aperture required")
    if type(role) is not str or role not in ("START", "CENTER", "END"):
        raise ValueError("unverified event timestamp role")
    first = {"START": t, "CENTER": t-a/2, "END": t-a}[role]
    dl, dh = _pair(offset)
    return first + dl, first + a + dh


def _linear_extrema(points, ts, lo, hi):
    # Called only after coverage in one admitted connected window. Avoid
    # extending a segment outside its original trace or crossing masked gaps.
    if lo < ts[0] or hi > ts[-1]:
        raise ValueError("event hull extends outside measured support")
    def at(x):
        j = bisect_left(ts, x)
        if ts[j] == x:
            return points[j]
        f = (x-ts[j-1])/(ts[j]-ts[j-1])
        return tuple(a+(b-a)*f for a, b in zip(points[j-1], points[j]))
    values = [at(lo), at(hi)] + points[bisect_right(ts, lo):bisect_left(ts, hi)]
    return [str(min(x[0] for x in values)), str(max(x[1] for x in values))]


def _run(plan, run, cfg, load):
    specs = {"event_id", "time_s", "aperture_s", "return_current_a"}
    raw_events = _rows(run["events"], "event_id", specs, 256)
    planned_ids = cfg["event_ids"]
    if (type(planned_ids) is not list or any(type(x) is not str for x in planned_ids)
            or len(planned_ids) != len(raw_events) or set(planned_ids) != raw_events.keys()):
        raise ValueError("return-current events differ from the frozen event roster")
    events = [raw_events[key] for key in planned_ids]
    for e in events:
        _pair(e["return_current_a"])
    minima = [number(e["time_s"]) for e in events]
    if any(b <= a for a,b in zip(minima,minima[1:])):
        raise ValueError("planned event order differs from chronological readback")
    samples = run["samples"]
    scope = plateau.audit({"target_v": plan["target_v"], "samples": samples,
                           "max_adjacent_gap_s": plan["max_adjacent_gap_s"]})
    hulls = [_delay_envelope(e, plan["time_role"], cfg["common_offset_s"]) for e in events]
    attrs = [{k: e[k] for k in ("event_id","time_s","aperture_s")} for e in events]
    window = None
    verdicts = []
    for w in scope["qualified_windows_s"]:
        a = aperture.audit({"time_role": plan["time_role"], "attained_plateau_s": w,
                            "common_offset_s": cfg["common_offset_s"], "events": attrs})
        verdicts.append(a["status"])
        if a["status"] == "PASS":
            window = w
            break
    if window is None:
        return {"run_id": run["run_id"], "status": "HOLD",
                "reason": "NO_ROBUST_FULL_APERTURE_IN_ATTAINED_PLATEAU",
                "window_statuses": verdicts}
    ts = [number(row["t_s"]) for row in samples]
    points = [_pair(row["dut_voltage_v"]) for row in samples]
    tests = []
    for e, (lo, hi) in zip(events, hulls):
        v = _linear_extrema(points, ts, lo, hi)
        verdict = passive.audit({"drive_v": v, "return_v": ["0","0"],
                                 "path_drop_v": ["0","0"], "resistance_ohm": load["resistance_ohm"],
                                 "return_current_a": e["return_current_a"],
                                 "return_to_dut_sign": plan["return_to_dut_sign"],
                                 "absolute_allowance_a": plan["absolute_allowance_a"]})
        tests.append({"event_id": e["event_id"], "aperture_envelope_s": list(map(str,(lo,hi))),
                      **verdict})
    statuses = {x["status"] for x in tests}
    status = "FAIL" if "FAIL" in statuses else "PASS" if statuses == {"PASS"} else "HOLD"
    return {"run_id": run["run_id"], "status": status, "qualified_window_s": window,
            "events": tests}


def audit(raw_plan, plan_sha, raw_receipt, receipt_sha):
    plan = _verified(raw_plan, plan_sha)
    receipt = _verified(raw_receipt, receipt_sha)
    fields = {"target_v","max_adjacent_gap_s","time_role","return_to_dut_sign",
              "absolute_allowance_a","loads","runs"}
    if type(plan) is not dict or plan.keys() != fields:
        raise ValueError("unexpected plan fields")
    if type(receipt) is not dict or receipt.keys() != {"runs"}:
        raise ValueError("expected a complete passive fixture run receipt")
    loads = _rows(plan["loads"], "load_id", {"load_id","resistance_ohm"}, 16)
    bands = sorted(_pair(row["resistance_ohm"]) for row in loads.values())
    if (len(bands)<2 or bands[0][0]<=0
            or any(b[0]<=a[1] for a,b in zip(bands,bands[1:]))):
        raise ValueError("at least two positive, nonoverlapping resistance bands required")
    if type(plan["return_to_dut_sign"]) is not int or plan["return_to_dut_sign"] not in (-1, 1):
        raise ValueError("a predeclared current sign is required")
    if number(plan["absolute_allowance_a"]) < 0:
        raise ValueError("absolute allowance must be nonnegative")
    cfg = _rows(plan["runs"], "run_id", {"run_id","load_id","event_ids","common_offset_s"}, 64)
    count = Counter(v["load_id"] for v in cfg.values())
    if count.keys() != loads.keys() or min(count.values()) < 2:
        raise ValueError("every load requires at least two distinct planned repeats")
    runs = _rows(receipt["runs"], "run_id", {"run_id","samples","events",
                                          "source_trace_sha256"}, 64)
    if cfg.keys() != runs.keys():
        raise ValueError("observed runs must equal the complete independently frozen roster")
    pins = [row["source_trace_sha256"] for row in runs.values()]
    if any(type(x) is not str or not SHA.fullmatch(x) for x in pins) or len(set(pins)) != len(pins):
        raise ValueError("missing or repeated claimed source-trace digests")
    rows = [_run(plan, runs[k], cfg[k], loads[cfg[k]["load_id"]]) for k in sorted(cfg)]
    statuses = {x["status"] for x in rows}
    status = "FAIL" if "FAIL" in statuses else "PASS" if statuses == {"PASS"} else "HOLD"
    return {"status": status, "scope":"DECLARED_PASSIVE_FIXTURE_ONLY",
            "plan_sha256":plan_sha, "receipt_sha256":receipt_sha, "runs":rows}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-receipt-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.plan.open("rb") as a, args.receipt.open("rb") as b:
            out = audit(a.read(MAX_BYTES+1), args.expected_plan_sha256,
                        b.read(MAX_BYTES+1), args.expected_receipt_sha256)
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as error:
        out = {"status":"HOLD","reason":str(error)}
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
