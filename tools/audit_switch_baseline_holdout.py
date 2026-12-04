#!/usr/bin/env python3
"""Score frozen switch PMFs on separately pinned, declared disjoint held chips.

The unit scored is an equal-weight chip, averaging its registered interval
observations. This is a descriptive mean log score for a common coarsening
protocol, not a joint likelihood for correlated repeated observations. Rosters
detect only declared identity overlap, not hidden ancestry or reused evidence.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
import json
from math import lcm
from pathlib import Path
import re

if __package__:
    from . import audit_paired_current_dwell as exact
else:
    import audit_paired_current_dwell as exact

ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
MAX_ROSTER = 4096
MAX_HELD = 128
MAX_INTERVALS = 32
MAX_HORIZONS = 128


def _load(raw, pin, fields, label):
    if type(raw) is not bytes or not 0 < len(raw) <= exact.MAX_BYTES:
        raise ValueError(f"{label} receipt exceeds byte limits")
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"{label} SHA-256 mismatch")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=exact.unique_fields)
    if type(data) is not dict or data.keys() != fields:
        raise ValueError(f"invalid {label} receipt fields")
    return data


def _id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("expected a declared nonblank physical ID")
    return value


def _roster(data, limit):
    if type(data) is not dict or not 1 <= len(data) <= limit:
        raise ValueError("missing or excessive chip roster")
    for chip in data:
        _id(chip)
    return data


def _prefix(pmf, n):
    if type(pmf) is not list or len(pmf) != n + 1:
        raise ValueError("PMF must include every frozen bin and the beyond-horizon bin")
    probs = [exact.number(x) for x in pmf]
    if min(probs) < 0 or sum(probs) != 1:
        raise ValueError("PMF must be nonnegative and sum exactly to 1")
    return [Fraction(), *accumulate(probs)]


def audit(artifact_raw, train_raw, held_raw, *, expected_artifact_sha256,
          expected_train_sha256, expected_held_sha256):
    art = _load(artifact_raw, expected_artifact_sha256,
                {"train_roster_sha256", "horizons", "pmf_a", "pmf_b"}, "artifact")
    if art["train_roster_sha256"] != expected_train_sha256:
        raise ValueError("frozen artifact is not bound to the supplied training roster")
    train = _roster(_load(train_raw, expected_train_sha256, {"chips"}, "train")["chips"],
                    MAX_ROSTER)
    held = _roster(_load(held_raw, expected_held_sha256, {"chips"}, "held")["chips"],
                   MAX_HELD)
    train_wafers = {_id(wafer) for wafer in train.values()}
    if train.keys() & held.keys():
        raise ValueError("declared physical chip overlaps between train and holdout")
    horizons = art["horizons"]
    if type(horizons) is not list or not 1 <= len(horizons) <= MAX_HORIZONS:
        raise ValueError("invalid frozen horizon grid length")
    hs = list(map(exact.number, horizons))
    if hs[0] < 0 or any(a >= b for a, b in zip(hs, hs[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    n = len(hs)
    prefix_a, prefix_b = (_prefix(art[key], n) for key in ("pmf_a", "pmf_b"))
    counts, finite_products = [], []
    zeros_a = zeros_b = missing = 0
    wafers = set()
    for chip, row in sorted(held.items()):
        if type(row) is not dict or row.keys() != {"wafer_id", "intervals"}:
            raise ValueError("held chips require exactly wafer_id and registered intervals")
        wafer = _id(row["wafer_id"])
        if wafer in train_wafers:
            raise ValueError("declared physical wafer overlaps between train and holdout")
        wafers.add(wafer)
        intervals = row["intervals"]
        if type(intervals) is not list or not 1 <= len(intervals) <= MAX_INTERVALS:
            raise ValueError("missing or excessive registered observations per held chip")
        counts.append(len(intervals))
        product = Fraction(1)
        for interval in intervals:
            if interval is None:
                missing += 1
                continue
            if type(interval) is not list or len(interval) != 2:
                raise ValueError("each observation must be an inclusive index pair or explicit null")
            lo, hi = interval
            if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= n:
                raise ValueError("observed interval is outside the frozen horizon grid")
            pa, pb = (x[hi+1] - x[lo] for x in (prefix_a, prefix_b))
            zeros_a += pa == 0
            zeros_b += pb == 0
            if pa and pb:
                product *= pa / pb
                exact.budget(product)
        finite_products.append(product)

    status, winner, argument, divisor = "COMPARABLE", None, None, None
    if missing:
        status = "HOLD_MISSING_REGISTERED_OBSERVATIONS"
    elif zeros_a and zeros_b:
        status = "HOLD_BOTH_MODELS_INFINITE_MEAN_LOG_LOSS"
    elif zeros_a:
        winner, argument, divisor = "B", "0", 1
    elif zeros_b:
        winner, argument, divisor = "A", "+INF", 1
    else:
        common = lcm(*counts)
        total = Fraction(1)
        for count, product in zip(counts, finite_products):
            power = common // count
            # The mathematical expression is exact but can exceed the
            # output budget for unequal repeat counts. Fail closed.
            if product != 1 and power * max(product.numerator.bit_length(),
                                           product.denominator.bit_length()) > exact.MAX_BITS:
                raise ValueError("equal-chip exact exponent exceeds arithmetic budget")
            total *= product ** power
            exact.budget(total)
        winner = "A" if total > 1 else "B" if total < 1 else "TIE"
        argument, divisor = str(total), common * len(held)
    return {
        "scope": "FROZEN_HOLDOUT_EQUAL_CHIP_MEAN_LOG_LOSS_COMMON_COARSENING_DECLARED_IDS_ONLY",
        "fits_performed": 0,
        "status": status, "winner": winner,
        "artifact_sha256": expected_artifact_sha256, "train_sha256": expected_train_sha256,
        "held_sha256": expected_held_sha256, "held_chip_count": len(held),
        "held_wafer_count": len(wafers), "registered_observations": sum(counts),
        "missing_observations": missing, "zero_mass_a_observations": zeros_a,
        "zero_mass_b_observations": zeros_b,
        "held_mean_b_minus_a_log_loss": {
            "log_argument": argument, "divide_log_by": divisor
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("artifact", "train", "held"):
        parser.add_argument(key, type=Path)
        parser.add_argument(f"--expected-{key}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        blobs = []
        for key in ("artifact", "train", "held"):
            with getattr(args, key).open("rb") as file:
                blobs.append(file.read(exact.MAX_BYTES + 1))
        result = audit(*blobs, expected_artifact_sha256=args.expected_artifact_sha256,
                       expected_train_sha256=args.expected_train_sha256,
                       expected_held_sha256=args.expected_held_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"frozen holdout evaluation unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] != "COMPARABLE")


if __name__ == "__main__":
    raise SystemExit(main())
