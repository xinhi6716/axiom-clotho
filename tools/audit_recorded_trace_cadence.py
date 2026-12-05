#!/usr/bin/env python3
"""Audit stored t/V/I cadence and exact aliases, including re-zeroed time.

An identical sequence modulo a constant timestamp shift is a provenance
review trigger, not proof of duplicate acquisition or shared device identity.
Neither this fingerprint nor a recorded gap establishes physical aperture.
The optional required window checks capture coverage in the supplied time
origin; it cannot infer or reconcile clock epochs across files.
Opt in to reporting equal-time and backward-time transitions in intact
stored row order. Such a trace remains HOLD; gap statistics and window
coverage are withheld, not repaired by sorting, thinning or rebasing.
Use --require-pass when admitting traces: HOLD exits 1 after printing the
audit receipt, whereas malformed or mismatched evidence exits 2 without it.
"""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import re

if __package__:
    from .audit_trace_phase_decimation import HEADERS, DECIMAL
else:
    from audit_trace_phase_decimation import HEADERS, DECIMAL

MAX_BYTES = 12_000_000
MAX_ROWS = 100_000
MAX_TRACES = 16
HEX = re.compile(r"[a-f0-9]{64}")
LABEL = re.compile(r"[A-Za-z0-9._-]{1,80}")


def parse_number(x):
    if not DECIMAL.fullmatch(x):
        raise ValueError("expected bounded decimal")
    return Fraction(x)


def summarize(raw, *, report_time_anomalies=False):
    if len(raw) > MAX_BYTES:
        raise ValueError("trace too large")
    rdr = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(rdr, ())) not in HEADERS:
        raise ValueError("explicit seconds, volts and amperes required")
    canonical = sha256(b"clotho-tvi-s-v-a-fraction-v1\n")
    relative = sha256(b"clotho-relative-tvi-s-v-a-fraction-v1\n")
    origin = None
    previous, smallest, largest = None, None, None
    n = ties = decreases = 0
    for row in rdr:
        n += 1
        if n > MAX_ROWS or len(row) != 3:
            raise ValueError("invalid trace row width or count")
        values = tuple(map(parse_number, row))
        t = values[0]
        if origin is None:
            origin = t
        if previous is not None:
            gap = t - previous
            if gap <= 0:
                if not report_time_anomalies:
                    raise ValueError("non-increasing time; never sort or bridge timestamp resets")
                ties += gap == 0
                decreases += gap < 0
            else:
                smallest = gap if smallest is None else min(smallest, gap)
                largest = gap if largest is None else max(largest, gap)
        previous = t
        canonical.update((",".join(map(str,values))+"\n").encode("ascii"))
        relative.update((",".join(map(str, (t - origin, *values[1:]))) + "\n").encode("ascii"))
    if n < 2:
        raise ValueError("need two recorded samples")
    ordered = not (ties or decreases)
    out = {"rows": n, "first_recorded_s":str(origin), "last_recorded_s":str(previous),
           "gap_count":n-1, "gap_min_s":str(smallest) if ordered else None,
           "gap_max_s":str(largest) if ordered else None,
           "uniform_stored_gap":smallest == largest if ordered else None,
           "canonical_trace_sha256":canonical.hexdigest(),
           "relative_time_trace_sha256":relative.hexdigest()}
    if report_time_anomalies:
        out["equal_time_transitions"] = ties
        out["backward_time_transitions"] = decreases
    return out, largest if ordered else None


def audit(inputs, gap_limit, nominal_resolution=None, *, required_window=None,
          report_time_anomalies=False):
    if not 1 <= len(inputs) <= MAX_TRACES or gap_limit <= 0:
        raise ValueError("require bounded trace list and positive stored gap limit")
    if nominal_resolution is not None and nominal_resolution <= 0:
        raise ValueError("nominal resolution must be positive")
    if required_window is not None and required_window[0] >= required_window[1]:
        raise ValueError("required window start must precede its end")
    reports, groups, relative_groups = {}, {}, {}
    for name, expected, raw in inputs:
        if not LABEL.fullmatch(name) or name in reports:
            raise ValueError("invalid or repeated trace ID")
        if not HEX.fullmatch(expected) or sha256(raw).hexdigest() != expected:
            raise ValueError("pinned trace SHA-256 mismatch")
        summary, maximum = summarize(raw, report_time_anomalies=report_time_anomalies)
        canonical = summary["canonical_trace_sha256"]
        groups.setdefault(canonical, []).append(name)
        relative_groups.setdefault(summary["relative_time_trace_sha256"], []).append(name)
        summary["byte_sha256"] = expected
        summary["gap_limit_met"] = maximum <= gap_limit if maximum is not None else None
        if required_window is not None and maximum is not None:
            need_start, need_end = required_window
            summary["required_window_covered"] = (
                Fraction(summary["first_recorded_s"]) <= need_start
                and Fraction(summary["last_recorded_s"]) >= need_end
            )
        else:
            summary["required_window_covered"] = None
        if nominal_resolution is not None:
            summary["largest_gap_divided_by_nominal_resolution"] = str(maximum/nominal_resolution) if maximum is not None else None
        reports[name] = summary
    aliases = sorted(sorted(ids) for ids in groups.values() if len(ids) > 1)
    rebased = sorted(sorted(ids) for ids in relative_groups.values()
                     if len({reports[name]["canonical_trace_sha256"] for name in ids}) > 1)
    holds = {}
    if aliases:
        holds["EXACT_CANONICAL_ALIAS"] = aliases
    if rebased:
        holds["TIME_ORIGIN_ALIAS"] = rebased
    gap_failures = sorted(name for name, report in reports.items() if report["gap_limit_met"] is False)
    uncovered = sorted(name for name, report in reports.items() if report["required_window_covered"] is False)
    if gap_failures:
        holds["RECORDED_GAP_EXCEEDS_LIMIT"] = gap_failures
    if uncovered:
        holds["REQUIRED_WINDOW_NOT_COVERED"] = uncovered
    for field, reason in (("equal_time_transitions", "RECORDED_TIMESTAMP_TIES"),
                          ("backward_time_transitions", "RECORDED_TIMESTAMP_REVERSALS")):
        affected = sorted(name for name, report in reports.items() if report.get(field))
        if affected:
            holds[reason] = affected
    return {"scope":"STORED_TIMESTAMP_GAPS_AND_EXACT_TVI_ALIASES_NOT_APERTURE_OR_INDEPENDENCE",
            "status":"HOLD" if holds else "RECORDED_CADENCE_OK",
            "hold_reasons": holds,
            "declared_max_gap_s":str(gap_limit),
            "required_window_s":None if required_window is None else list(map(str, required_window)),
            "nominal_instrument_resolution_s":None if nominal_resolution is None else str(nominal_resolution),
            "files":len(reports),"distinct_canonical_traces":len(groups),
            "alias_groups":aliases,"time_origin_alias_groups":rebased,"traces":reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", nargs=3, action="append", metavar=("ID","PATH","SHA256"), required=True)
    p.add_argument("--max-recorded-gap-s",required=True)
    p.add_argument("--nominal-resolution-s")
    p.add_argument("--required-time-window-s", nargs=2, metavar=("START", "END"),
                   help="required recorded coverage in the declared timestamp origin")
    p.add_argument("--report-time-anomalies", action="store_true",
                   help="report, but do not admit, traces with stored time ties or reversals")
    p.add_argument("--require-pass", action="store_true",
                   help="exit 1 on HOLD after emitting the audit receipt (default: report only)")
    a = p.parse_args()
    try:
        if len(a.trace)>MAX_TRACES:
            raise ValueError("too many traces")
        items=[]
        for name,path,digest in a.trace:
            with Path(path).open("rb") as f:
                b=f.read(MAX_BYTES+1)
            if len(b)>MAX_BYTES:
                raise ValueError("trace too large")
            items.append((name,digest,b))
        window = (None if a.required_time_window_s is None else
                  tuple(map(parse_number, a.required_time_window_s)))
        result=audit(items,parse_number(a.max_recorded_gap_s),
                     parse_number(a.nominal_resolution_s) if a.nominal_resolution_s is not None else None,
                     required_window=window, report_time_anomalies=a.report_time_anomalies)
    except (ValueError,OSError,csv.Error) as exc:
        p.exit(2,f"{p.prog}: {exc}\n")
    print(json.dumps(result,indent=2,sort_keys=True))
    return int(a.require_pass and result["status"] != "RECORDED_CADENCE_OK")


if __name__ == "__main__":
    raise SystemExit(main())
