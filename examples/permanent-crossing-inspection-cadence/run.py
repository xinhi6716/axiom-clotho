"""Exact finite-roster contrast under unequal inspection cadence."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

HORIZON = 10
# (last qualified stable read, first qualified failed read; None if stable
# through HORIZON). Reads bracket a permanent, not recoverable, transition.
ARM_A = ((0, 8), (10, None))
ARM_B = ((4, 6), (10, None))


def restricted_rows(roster, horizon):
    """Return supports of min(T, horizon); nondegenerate supports are (a,b]."""
    if type(horizon) is not int or horizon < 1 or not roster:
        raise ValueError("Require a positive integer horizon and complete roster")
    result = []
    for stable, failed in roster:
        if type(stable) is not int or not 0 <= stable <= horizon:
            raise ValueError("Require a qualified last stable tick on the horizon")
        if failed is None and stable == horizon:
            result.append((stable, stable))
        elif type(failed) is int and stable < failed <= horizon:
            result.append((stable, failed))
        else:
            raise ValueError("Require a failure bracket or stability through the horizon")
    return result


def summarize(arm_a, arm_b, horizon=HORIZON):
    """Describe A minus B on this finite roster, not a sampling interval."""
    a, b = restricted_rows(arm_a, horizon), restricted_rows(arm_b, horizon)
    al, au = (Fraction(sum(row[i] for row in a), len(a)) for i in (0, 1))
    bl, bu = (Fraction(sum(row[i] for row in b), len(b)) for i in (0, 1))
    return {
        "first_detection_difference": au - bu,
        "midpoint_difference": ((al + au) - (bl + bu)) / 2,
        "lower": al - bu,
        "upper": au - bl,
        "lower_included": all(lo == hi for lo, hi in a),
        "upper_included": all(lo == hi for lo, hi in b),
    }


def paired_restricted_order_bounds(pairs, horizon=HORIZON):
    """Sharp separate bounds for order of restricted times on a frozen roster.

    Each row is (unique pair ID, A bracket, B bracket). A bracket gives
    (last stable, first failed); None means stable through the common horizon.
    Pairing and completeness are supplied, not inferred. An open lower bound
    for a latently failed row must not be treated as an attainable value.
    """
    if type(horizon) is not int or not 1 <= horizon <= 2**63 - 1:
        raise ValueError("Require a positive signed-64-bit horizon")
    order = ("a_earlier", "tie", "a_later")
    bounds = {name: [0, 0] for name in order}
    seen = set()
    for pair_id, a, b in pairs:
        if (type(pair_id) is not str or not pair_id or len(pair_id) > 256
                or pair_id != pair_id.strip()
                or any(ord(c) < 32 or 0x7f <= ord(c) < 0xa0
                       or 0xd800 <= ord(c) <= 0xdfff for c in pair_id)
                or pair_id in seen
                or len(seen) >= 20_000):
            raise ValueError("Require distinct and bounded paired roster identifiers")
        seen.add(pair_id)
        (al, au), (bl, bu) = restricted_rows((a, b), horizon)
        low, high = max(al, bl), min(au, bu)

        def contains(x, left, right):
            return x == left if left == right else left < x <= right

        can_tie = low < high or (low == high and contains(low, al, au)
                                 and contains(low, bl, bu))
        possible = (bu > al, can_tie, au > bl)
        for name, allowed in zip(order, possible):
            if allowed:
                bounds[name][1] += 1
                if sum(possible) == 1:
                    bounds[name][0] += 1
    n = len(seen)
    if not n:
        raise ValueError("Require a nonempty complete matched roster")
    return {"pairs": n, **{name: {"counts": (low, high),
                                  "fractions": (Fraction(low, n), Fraction(high, n))}
                        for name, (low, high) in bounds.items()}}


def _pair_manifest(path):
    def distinct(items):
        output = {}
        for key, value in items:
            if key in output:
                raise ValueError("duplicate manifest field")
            output[key] = value
        return output

    with Path(path).open("rb") as handle:
        body = handle.read(1_048_577)
    if len(body) > 1_048_576:
        raise ValueError("paired manifest exceeds 1 MiB")
    value = json.loads(body, object_pairs_hook=distinct)
    if type(value) is not dict or set(value) != {"horizon", "pairs"}:
        raise ValueError("expected horizon and pairs")
    rows = value["pairs"]
    if type(rows) is not list or not 1 <= len(rows) <= 20_000:
        raise ValueError("expected a nonempty bounded pair roster")
    if any(type(row) is not list or len(row) != 3 or
           any(type(bracket) is not list or len(bracket) != 2 for bracket in row[1:])
           for row in rows):
        raise ValueError("expected pair_id and two [stable, failed-or-null] brackets")
    return rows, value["horizon"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-order-json", help="complete matched roster on one horizon")
    args = parser.parse_args()
    if args.paired_order_json:
        try:
            pairs, horizon = _pair_manifest(args.paired_order_json)
            result = paired_restricted_order_bounds(pairs, horizon)
        except (ValueError, OSError, RecursionError) as error:
            parser.error(str(error))
        print(json.dumps(result, default=str, indent=2))
        return


    result = summarize(ARM_A, ARM_B)
    print("A minus B: first-detection =", result["first_detection_difference"],
          "; bracket midpoint =", result["midpoint_difference"])
    left = "[" if result["lower_included"] else "("
    right = "]" if result["upper_included"] else ")"
    print(f"Latent restricted time contrast: {left}{result['lower']}, {result['upper']}{right}")


if __name__ == "__main__":
    main()
