#!/usr/bin/env python3
"""Reconcile declared V/I sample identities and normalize recorded values to SI.

A complete join establishes file/identity agreement, not calibrated clocks,
physical simultaneity, or settled apertures. Recorded skew is I-tag minus V-tag;
it is not a correction and does not license subsequent time alignment.
Explicit unit spelling follows the single-CSV T/V/I scan receipt's whitelist;
keep the source unit strings verbatim and never infer a unit from a value.
If the plan attests chronological sample order, the strict tag policy
rejects resets/ties within an event/trigger/mode without sorting the capture
or comparing epochs across different strata. It still does not attest clocks.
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
    from .prepare_tvi_csv_scan_receipt import UNITS as SCAN_UNITS
    from .audit_trace_split_digests import read_bounded
    from .audit_weighted_mean_power import unique_pairs
else:
    from prepare_tvi_csv_scan_receipt import UNITS as SCAN_UNITS
    from audit_trace_split_digests import read_bounded
    from audit_weighted_mean_power import unique_pairs

SHA = re.compile(r"[0-9a-f]{64}")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
DECIMAL = re.compile(
    r"[+-]?(?:[0-9]{1,22}(?:\.[0-9]{0,22})?|\.[0-9]{1,22})(?:[eE][+-]?[0-9]{1,2})?"
)
KEYS = ("sample_id", "event_id", "trigger_id", "mode")
HEADER = (*KEYS, "channel", "time", "time_unit", "value", "unit")
# The scan receipt expresses units as powers of ten. Convert each prefix to
# an exact rational scale and keep dimensions separate (no Unicode folding).
TIME = {unit: Fraction(10) ** prefix for unit, prefix in SCAN_UNITS["time"].items()}
VALUE = {
    role: {unit: Fraction(10) ** prefix for unit, prefix in SCAN_UNITS[role].items()}
    for role in ("voltage", "current")
}
MAX_ROWS = 10_000


def require_fields(obj, keys):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ValueError("invalid frozen plan fields")


def matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def parse_plan(plan):
    base = {"voltage", "current", "samples"}
    if type(plan) is not dict or not base <= plan.keys() <= base | {"tag_order"}:
        raise ValueError("invalid frozen plan fields")
    if "tag_order" in plan and plan["tag_order"] != "STRICT_INCREASING_WITHIN_EVENT_TRIGGER_MODE":
        raise ValueError("unknown frozen tag order policy")
    for role in VALUE:
        channel = plan[role]
        require_fields(channel, ("channel", "orientation", "sha256"))
        if (not matches(ID, channel["channel"])
            or not matches(SHA, channel["sha256"])
            or type(channel["orientation"]) is not int
            or channel["orientation"] not in (-1, 1)):
            raise ValueError("invalid channel identity, orientation, or SHA-256")
    if plan["voltage"]["channel"] == plan["current"]["channel"]:
        raise ValueError("voltage and current channel identities must differ")
    samples = plan["samples"]
    if type(samples) is not list or not 1 <= len(samples) <= MAX_ROWS:
        raise ValueError("invalid frozen sample count")
    roster = {}
    for sample in samples:
        require_fields(sample, KEYS)
        if any(not matches(ID, sample[name]) for name in KEYS):
            raise ValueError("invalid frozen sample identity")
        key = sample["sample_id"]
        if key in roster:
            raise ValueError("duplicate frozen sample identity")
        roster[key] = sample
    return roster


def parse_stream(raw, role, spec, roster):
    if sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"{role} bytes differ from frozen plan SHA-256")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if tuple(next(reader, [])) != HEADER:
        raise ValueError(f"invalid {role} CSV header")
    out = {}
    for row in reader:
        if len(row) != len(HEADER):
            raise ValueError(f"invalid {role} CSV row width")
        sid, event, trigger, mode, channel, tag, time_unit, value, unit = row
        if sid not in roster or sid in out:
            raise ValueError(f"unknown or duplicate {role} sample identity: {sid!r}")
        if ((event, trigger, mode) != tuple(roster[sid][field] for field in KEYS[1:])
            or channel != spec["channel"]):
            raise ValueError(f"{role} event/trigger/mode/channel mismatch at {sid!r}")
        if time_unit not in TIME or unit not in VALUE[role]:
            raise ValueError(f"unsupported or wrong-dimension {role} unit at {sid!r}")
        if not (matches(DECIMAL, tag) and matches(DECIMAL, value)):
            raise ValueError(f"invalid finite decimal {role} number at {sid!r}")
        out[sid] = (Fraction(tag) * TIME[time_unit],
                    Fraction(value) * VALUE[role][unit] * spec["orientation"],
                    time_unit, unit)
    return out


def tag_order_violations(rows):
    previous, violations = {}, []
    for row in rows:
        sid = row["sample_id"]
        stratum = tuple(row[k] for k in KEYS[1:])
        for role in ("voltage", "current"):
            side = row[role]
            if side is None:
                continue
            tag = Fraction(side["tag_s"])
            key = (role, *stratum)
            if key in previous:
                previous_sid, previous_tag = previous[key]
                if tag <= previous_tag:
                    violations.append({"role": role, "previous_sample_id": previous_sid,
                                       "sample_id": sid, "reason": "NON_INCREASING_RECORDED_TAG"})
            previous[key] = (sid, tag)
    return violations


def normalize(plan, voltage_raw, current_raw):
    roster = parse_plan(plan)
    v_rows = parse_stream(voltage_raw, "voltage", plan["voltage"], roster)
    i_rows = parse_stream(current_raw, "current", plan["current"], roster)

    def side(parts):
        if parts is None:
            return None
        tag, value, time_unit, unit = parts
        return {"tag_s": str(tag), "value_si": str(value),
                "source_time_unit": time_unit, "source_value_unit": unit}

    rows = []
    enforce_order = "tag_order" in plan
    for sid, identity in roster.items():
        v, i = v_rows.get(sid), i_rows.get(sid)
        rows.append({
            **identity, "voltage": side(v), "current": side(i),
            "status": ("MATCHED_IDS" if v is not None and i is not None else
                       "MISSING_BOTH" if v is None and i is None else
                       "MISSING_VOLTAGE" if v is None else "MISSING_CURRENT"),
            "current_minus_voltage_tag_s": None if v is None or i is None else str(i[0] - v[0]),
        })
    matched = sum(row["status"] == "MATCHED_IDS" for row in rows)
    violations = tag_order_violations(rows) if enforce_order else []
    result = {
        "scope": "FROZEN_IDS_AND_RECORDED_TAGS_NOT_PHYSICAL_SIMULTANEITY",
        "status": "MATCHED" if matched == len(rows) and not violations else "HOLD",
        "expected_samples": len(rows), "matched_samples": matched,
        "channels": {role: {**plan[role], "unit_si": unit}
                     for role, unit in (("voltage", "V"), ("current", "A"))},
        "samples": rows,
    }
    if enforce_order:
        result.update(tag_order_status=("HOLD_NONINCREASING" if violations else
                                        "HOLD_MISSING_SAMPLES" if matched != len(rows) else
                                        "MATCHED_RECORDED_ORDER"),
                      tag_order_violations=violations)
    return result


def pinned(path, expected):
    data = read_bounded(path)
    if not matches(SHA, expected) or sha256(data).hexdigest() != expected:
        raise ValueError("external SHA-256 mismatch")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("plan", "voltage", "current"):
        parser.add_argument(role, type=Path)
        parser.add_argument(f"--expected-{role}-sha256", required=True)
    args = parser.parse_args()
    try:
        plan = json.loads(pinned(args.plan, args.expected_plan_sha256),
                          object_pairs_hook=unique_pairs)
        result = normalize(plan, pinned(args.voltage, args.expected_voltage_sha256),
                           pinned(args.current, args.expected_current_sha256))
    except (OSError, ValueError, csv.Error, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"dual-channel SI join unavailable: {exc}\n")
    print(json.dumps({**result, "plan_sha256": args.expected_plan_sha256},
                     sort_keys=True, separators=(",", ":")))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
