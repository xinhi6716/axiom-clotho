#!/usr/bin/env python3
"""Compare frozen per-chip event-voltage predictions on common closed brackets.

The same unknown physical endpoint is used for both recipes on a chip.
Distinct chips may choose any endpoint in their own bracket support (a
Cartesian-product assumption). No endpoint is inferred or fitted. A missing
or unbounded chip prevents an aggregate conclusion on the full roster.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .audit_paired_curve_quadratic_margin import (
        MAX_BYTES, MAX_ROWS, ROW_ID, _bands, _fields, decimal, unique_pairs,
    )
    from .audit_paired_current_dwell import budget
else:
    from audit_paired_curve_quadratic_margin import (
        MAX_BYTES, MAX_ROWS, ROW_ID, _bands, _fields, decimal, unique_pairs,
    )
    from audit_paired_current_dwell import budget


def _read(raw, pin, label):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError(f"{label} must contain bounded receipt bytes")
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"{label} differs from its external SHA-256 pin")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs)
    _fields(data, {"chips"})
    chips = data["chips"]
    if (type(chips) is not dict or not 1 <= len(chips) <= MAX_ROWS
            or any(ROW_ID.fullmatch(name) is None for name in chips)):
        raise ValueError("expected bounded nonempty named chip roster")
    return chips


def _loss(a, b, bands):
    # The contrast is constant outside the two predictions and monotonic
    # between them. Each connected bracket maps to a closed interval.
    def margin(t):
        return abs(b-t)-abs(a-t)

    images = []
    low = high = None
    for u, v in bands:
        left, right = sorted(((margin(u), u), (margin(v), v)))
        images.append((left[0], right[0]))
        low = left if low is None else min(low, left)
        # Prefer smaller endpoint when the worst margin occurs at a tie.
        rank = (right[0], -min(t for m, t in (left, right) if m == right[0]))
        high = rank if high is None else max(high, rank)
    union = []
    for l, h in sorted(images):
        if union and l <= union[-1][1]:
            union[-1] = union[-1][0], max(h, union[-1][1])
        else:
            union.append((l, h))
    return low, (high[0], -high[1]), union


def audit(design_raw, evidence_raw, *, expected_design_sha256, expected_evidence_sha256):
    design = _read(design_raw, expected_design_sha256, "design")
    evidence = _read(evidence_raw, expected_evidence_sha256, "evidence")
    if design.keys() != evidence.keys():
        raise ValueError("evidence must contain exactly the frozen chips; declare missing")
    rows, withheld = [], []
    total_l = total_h = Fraction()
    for chip in sorted(design):
        d, e = design[chip], evidence[chip]
        _fields(d, {"prediction_a_v", "prediction_b_v"})
        a, b = map(decimal, (d["prediction_a_v"], d["prediction_b_v"]))
        _fields(e, {"status", "bands_v"})
        status, bands = e["status"], e["bands_v"]
        row = {"chip": chip, "status": status}
        if status in ("MISSING", "UNBOUNDED"):
            if bands != []:
                raise ValueError("missing or unbounded chips must not supply finite bands")
            withheld.append(chip)
        elif status == "BOUNDED":
            (lo, tlo), (hi, thi), support = _loss(a, b, _bands(bands))
            total_l += lo
            total_h += hi
            budget(total_l, total_h)
            row.update(
                b_minus_a_attained_margin_bands_v=[[str(l), str(h)] for l, h in support],
                minimum_witness_true_v=str(tlo), maximum_witness_true_v=str(thi),
            )
        else:
            raise ValueError("status must be BOUNDED, MISSING, or UNBOUNDED")
        rows.append(row)
    result = {
        "scope": "FROZEN_ABSOLUTE_EVENT_ERROR_COMMON_ENDPOINT_PER_CHIP",
        "design_sha256": expected_design_sha256, "evidence_sha256": expected_evidence_sha256,
        "chips": rows, "frozen_chip_count": len(design), "withheld_chips": withheld,
        "b_minus_a_equal_chip_margin_extrema_v": None, "robust_ordering": None,
        "status": "HOLD" if withheld else "BOUNDED",
    }
    if not withheld:
        low, high = total_l/len(design), total_h/len(design)
        budget(low, high)
        order = ("A_STRICTLY_LOWER_ERROR" if low > 0 else "B_STRICTLY_LOWER_ERROR" if high < 0
                 else "ALWAYS_EQUAL" if low == high == 0 else "NO_STRICT_UNIFORM_ORDER")
        # Aggregate extrema are both sharp; the interior can have holes.
        result.update(b_minus_a_equal_chip_margin_extrema_v=[str(low), str(high)],
                      robust_ordering=order)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "evidence"):
        p.add_argument(name, type=Path)
        p.add_argument("--expected-" + name + "-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.design.open("rb") as d, args.evidence.open("rb") as e:
            result = audit(d.read(MAX_BYTES+1), e.read(MAX_BYTES+1),
                           expected_design_sha256=args.expected_design_sha256,
                           expected_evidence_sha256=args.expected_evidence_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        print(f"event bracket loss unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] == "HOLD")


if __name__ == "__main__":
    raise SystemExit(main())
