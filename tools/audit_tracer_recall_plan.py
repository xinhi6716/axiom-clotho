"""Audit only documented Tracer-to-Quick-Test VAR1 polarity and first hold.

Keysight EasyEXPERT User's Guide Vol. 1, Edition 5, printed pp. 1-57,
1-58 and 1-73 (PDF pp. 73, 74 and 89):
https://www.keysight.com/bw/en/assets/9018-05908/user-manuals/9018-05908.pdf#page=89

Use one JSON evidence file, with source and recalled values transcribed from
the saved setups. All quantities are decimal strings, in source units (same
unit for both endpoint pairs) and seconds (holds). Use null for source VAR2
hold only when it is inapplicable, e.g. in VAR2 short mode. The recalled
object describes one recalled, unmodified Multi Channel I/V Sweep setup.
No instrument calls or claims about achieved waveforms are made.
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


def audit(record):
    fields(record, "source recalled")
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
    return {
        "status": "NOT_PRESERVED" if reasons else "CHECKED_SUBSET_PRESERVED",
        "scope": "setup metadata: VAR1 endpoint order, mirrored leg, and first-step hold only",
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
