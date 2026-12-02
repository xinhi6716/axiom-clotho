"""Audit recorded Tracer-to-Quick-Test sweep settings, not waveforms.

Keysight EasyEXPERT User's Guide Vol. 1, Edition 5, printed pp. 1-57,
1-58, 1-73, and 2-11 (PDF pp. 72–74, 89, and 185):
https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=89

Use one JSON evidence file, with source and recalled values transcribed from
the saved setups. All quantities are decimal strings, in source units (same
unit for both endpoint pairs) and seconds (holds). Use null for source VAR2
hold only when it is inapplicable, e.g. in VAR2 short mode. The recalled
object describes one recalled, unmodified Multi Channel I/V Sweep setup.
Optional root field `secondary_sweep` contains `source` and `recalled`
observations of the VAR2 schedule: null if confirmed inactive, otherwise an
object with `channel_id` (one common physical-channel naming scheme),
`unit` ("V" or "A"), `start`/`stop` decimal strings, and integer
`steps` (the displayed No. of Steps setting, not observed samples).
Omit the field if either setup has unknown VAR2 settings. The guide describes
VAR2 Start/Stop/No. of Steps as effective even in short mode. This comparison
does not assume Quick Test necessarily preserves these settings, infer a
point sequence, or test the achieved waveform.

Optional root field `primary_grid` contains paired metadata. Both sides use
`channel_id` (common physical naming), `unit` ("V" or "A"), and `steps`
(displayed No. of Steps). Source also uses `sweep_mode` (LIN-SGL, LIN-DBL,
LOG-SGL, LOG-DBL) and `interlacing` (effective positive integer); recalled
uses `direction` (single or double) and `spacing` (LINEAR, LOG10, LOG25,
LOG50). Step counts are compared only for non-interlaced linear source and
linear recall. A documented change is classified NOT_PRESERVED; otherwise
an interlaced or log comparison with incomplete grid comparability is
CHECKED_SUBSET_UNVERIFIED (exit 1). No commanded samples are reconstructed.
Omit the entire field if either setup lacks independently observed settings.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re

CAP = 16_384
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")


def strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def fields(value, expected):
    if type(value) is not dict or value.keys() != set(expected.split()):
        raise ValueError(f"expected object with fields: {expected}")


def quantity(value, hold=False):
    if type(value) is not str or len(value) > 40 or not NUMBER.fullmatch(value):
        raise ValueError("quantity must be a bounded decimal string")
    out = Fraction(Decimal(value))
    if hold and out < 0:
        raise ValueError("hold cannot be negative")
    return out


def pair(start_stop):
    return {key: str(value) for key, value in zip(("start", "stop"), start_stop)}


def checked_channel(value):
    if (type(value) is not str or not value or len(value) > 64
            or value != value.strip() or not value.isprintable()):
        raise ValueError("channel_id must be a bounded physical-channel name")
    return value


def primary_comparison(section):
    fields(section, "source recalled")
    src, dst = section["source"], section["recalled"]
    fields(src, "channel_id unit sweep_mode steps interlacing")
    fields(dst, "channel_id unit direction spacing steps")
    modes = {"LIN-SGL": ("linear", "single"), "LIN-DBL": ("linear", "double"),
             "LOG-SGL": ("log", "single"), "LOG-DBL": ("log", "double")}
    if type(src["sweep_mode"]) is not str or src["sweep_mode"] not in modes:
        raise ValueError("invalid source VAR1 sweep_mode")
    if dst["direction"] not in ("single", "double"):
        raise ValueError("invalid recalled VAR1 direction")
    if dst["spacing"] not in ("LINEAR", "LOG10", "LOG25", "LOG50"):
        raise ValueError("invalid recalled VAR1 spacing")
    for value, maximum in ((src["steps"], 2500), (dst["steps"], None), (src["interlacing"], 100)):
        if type(value) is not int or value < 1 or (maximum is not None and value > maximum):
            raise ValueError("invalid VAR1 No. of Steps or interlacing count")
    for side in (src, dst):
        checked_channel(side["channel_id"])
        if side["unit"] not in ("V", "A"):
            raise ValueError("VAR1 unit must be V or A")
    spacing, direction = modes[src["sweep_mode"]]
    dst_spacing = "linear" if dst["spacing"] == "LINEAR" else "log"
    differences = [key for key in ("channel_id", "unit") if src[key] != dst[key]]
    if direction != dst["direction"]:
        differences.append("direction")
    if spacing != dst_spacing:
        differences.append("spacing_family")
    unverified = []
    if spacing != "linear" or dst_spacing != "linear":
        unverified.append("nonlinear_point_grid_not_compared")
    if src["interlacing"] != 1:
        unverified.append("interlaced_point_grid_not_compared")
    if not unverified and src["steps"] != dst["steps"]:
        differences.append("steps")
    return {
        "source": src,
        "recalled": dst,
        "differing_fields": differences,
        "step_count_compared": not unverified,
        "unverified": unverified,
    }


def secondary_schedule(value, *, source):
    if value is None:
        return None
    fields(value, "channel_id unit start stop steps")
    channel = checked_channel(value["channel_id"])
    steps = value["steps"]
    if type(steps) is not int or steps < 1 or (source and steps > 101):
        raise ValueError("invalid VAR2 No. of Steps")
    if value["unit"] not in ("V", "A"):
        raise ValueError("VAR2 unit must be V or A")
    return {
        "channel_id": channel,
        "unit": value["unit"],
        "start": str(quantity(value["start"])),
        "stop": str(quantity(value["stop"])),
        "steps": steps,
    }


def audit(record):
    secondary_declared = type(record) is dict and "secondary_sweep" in record
    primary_declared = type(record) is dict and "primary_grid" in record
    fields(record, "source recalled"
           + (" secondary_sweep" if secondary_declared else "")
           + (" primary_grid" if primary_declared else ""))
    source, recalled = record["source"], record["recalled"]
    fields(source, "var1_start var1_stop dual_polarity var1_hold_s effective_var2_hold_s")
    fields(recalled, "mode var1_start var1_stop hold_s")
    if type(source["dual_polarity"]) is not bool:
        raise ValueError("dual_polarity must be boolean")
    forward = tuple(quantity(source[key]) for key in ("var1_start", "var1_stop"))
    observed = tuple(quantity(recalled[key]) for key in ("var1_start", "var1_stop"))
    var1 = quantity(source["var1_hold_s"], hold=True)
    raw_var2 = source["effective_var2_hold_s"]
    var2 = None if raw_var2 is None else quantity(raw_var2, hold=True)
    first = var1 if var2 is None else max(var1, var2)
    observed_hold = quantity(recalled["hold_s"], hold=True)
    mirrored = tuple(-value for value in forward) if source["dual_polarity"] else None
    reasons = []
    if recalled["mode"] != "multi_channel_iv_sweep":
        reasons.append("unexpected_recalled_mode")
    if observed != forward:
        reasons.append("recalled_var1_endpoints_differ_from_expected")
    if observed_hold != var1:
        reasons.append("recalled_hold_differs_from_expected_var1")
    if mirrored is not None:
        reasons.append("mirrored_var1_leg_not_converted")
    if observed_hold != first:
        reasons.append("first_step_hold_changed")
    scope = "setup metadata: VAR1 endpoint order, mirrored leg, and first-step hold only"
    secondary_comparison = None
    if secondary_declared:
        secondary = record["secondary_sweep"]
        fields(secondary, "source recalled")
        source_var2 = secondary_schedule(secondary["source"], source=True)
        recalled_var2 = secondary_schedule(secondary["recalled"], source=False)
        if source_var2 is None or recalled_var2 is None:
            differences = [] if source_var2 is recalled_var2 else ["active"]
        else:
            differences = [key for key in source_var2 if source_var2[key] != recalled_var2[key]]
        if differences:
            reasons.append("recalled_var2_schedule_differs_from_source")
        secondary_comparison = {
            "source": source_var2,
            "recalled": recalled_var2,
            "differing_fields": differences,
        }
        scope = scope.removesuffix(" only") + ", and declared VAR2 schedule settings only"
    primary = primary_comparison(record["primary_grid"]) if primary_declared else None
    if primary is not None:
        scope = scope.removesuffix(" only") + ", and declared VAR1 grid settings only"
        if primary["differing_fields"]:
            reasons.append("recalled_var1_grid_differs_from_source")
    status = "NOT_PRESERVED" if reasons else "CHECKED_SUBSET_PRESERVED"
    if not reasons and primary is not None and primary["unverified"]:
        status = "CHECKED_SUBSET_UNVERIFIED"
    result = {
        "status": status,
        "scope": scope,
        "full_protocol_equivalence_assessed": False,
        "reasons": reasons,
        "source_var1_first_leg": pair(forward),
        "source_var1_mirrored_leg": None if mirrored is None else pair(mirrored),
        "recalled_var1_leg": pair(observed),
        "source_first_step_hold_s": str(first),
        "expected_recalled_hold_s": str(var1),
        "observed_recalled_hold_s": str(observed_hold),
        "observed_minus_source_first_step_hold_s": str(observed_hold - first),
    }
    if secondary_declared:
        result["var2_schedule_comparison"] = secondary_comparison
    if primary is not None:
        result["var1_grid_comparison"] = primary
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.receipt.open("rb") as stream:
            data = stream.read(CAP + 1)
        if len(data) > CAP:
            raise ValueError("receipt too large")
        result = audit(json.loads(data.decode("utf-8"), object_pairs_hook=strict_object))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"invalid Tracer recall receipt: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "CHECKED_SUBSET_PRESERVED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
