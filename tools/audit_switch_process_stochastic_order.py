#!/usr/bin/env python3
"""Check exact first-order ordering of frozen first-switch forecasts.

A greater CDF is earlier switching in distribution, not necessarily at
every individual chip. Bin H lies after the final horizon, not 'never'.
Adjacent checks characterize the same directional order for linear CDF/PMF
interpolation on these anchors, but do not authorize bridging support gaps,
extrapolating, or treating the forecast property as a physical mechanism.
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import number, unique_fields, budget, EXACT
else:
    from audit_paired_current_dwell import number, unique_fields, budget, EXACT


MAX_BYTES = 1_000_000
MAX_HORIZONS = 128
MAX_ANCHORS = 128


def _load(raw, pin, keys):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("expected bounded receipt bytes")
    if sha256(raw).hexdigest() != pin:
        raise ValueError("receipt SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(doc) is not dict or (keys is not None and doc.keys() != keys):
        raise ValueError("unexpected receipt fields")
    return doc


def audit(artifact_raw, policy_raw, *, expected_artifact_sha256, expected_policy_sha256):
    policy = _load(policy_raw, expected_policy_sha256, {"horizons", "expected_direction"})
    direction = policy["expected_direction"]
    if direction not in ("EARLIER", "LATER"):
        raise ValueError("expected_direction must be EARLIER or LATER as process value increases")
    h = policy["horizons"]
    if type(h) is not list or not 1 <= len(h) <= MAX_HORIZONS:
        raise ValueError("expected a nonempty bounded horizon grid")
    h = tuple(map(number, h))
    if h[0] < 0 or any(a >= b for a, b in zip(h, h[1:])):
        raise ValueError("horizons must be nonnegative and strictly increasing")
    doc = _load(artifact_raw, expected_artifact_sha256, None)
    full = {"anchors", "horizons", "process_unit", "pooled_pmf", "fallback",
            "max_anchor_gap", "training_roster_canonical_sha256"}
    if doc.keys() != {"anchors"} and doc.keys() != full:
        raise ValueError("expected minimal or full frozen interpolation artifact")
    unit = None
    max_gap = None
    if doc.keys() == full:
        if not isinstance(doc["horizons"], list) or tuple(map(number, doc["horizons"])) != h:
            raise ValueError("ordering policy and full artifact horizon grids differ")
        unit = doc["process_unit"]
        if not isinstance(unit, str) or not unit.strip() or len(unit) > 32:
            raise ValueError("missing bounded process unit")
        if doc["max_anchor_gap"] is not None:
            max_gap = number(doc["max_anchor_gap"])
            if max_gap <= 0:
                raise ValueError("maximum anchor gap must be positive")

    def generated_number(v):
        if isinstance(v, str) and len(v) <= 64 and EXACT.fullmatch(v):
            return Fraction(v)
        return number(v)

    rows = doc["anchors"]
    if type(rows) is not list or not 2 <= len(rows) <= MAX_ANCHORS:
        raise ValueError("expected at least two and at most 128 anchors")
    anchors = []
    for row in rows:
        if type(row) is not dict or row.keys() != {"process_value", "pmf"}:
            raise ValueError("expected a process value and fully declared PMF")
        x = number(row["process_value"])
        if anchors and x <= anchors[-1][0]:
            raise ValueError("process values must be strictly increasing")
        p = row["pmf"]
        if p is None:
            anchors.append((x, None))
            continue
        if type(p) is not list or len(p) != len(h) + 1:
            raise ValueError("PMF must span all declared bins including the tail")
        p = tuple(map(generated_number, p))
        cdf = []
        for total in accumulate(p):
            budget(total)
            cdf.append(total)
        if min(p) < 0 or cdf[-1] != 1:
            raise ValueError("PMF must be nonnegative and sum exactly to one")
        anchors.append((x, cdf[:-1]))
    checks = []
    for (x, a), (y, b) in zip(anchors, anchors[1:]):
        if a is None or b is None or (max_gap is not None and y-x > max_gap):
            checks.append({"process_interval": [str(x), str(y)],
                           "observed_order": "UNSUPPORTED_ADJACENCY",
                           "satisfies_declared_direction": None,
                           "cdf_right_minus_left": None, "positive_witness": None,
                           "negative_witness": None})
            continue
        g = [v-u for u, v in zip(a, b)]
        budget(*g)
        positive = next((j for j, v in enumerate(g) if v > 0), None)
        negative = next((j for j, v in enumerate(g) if v < 0), None)
        if positive is not None and negative is not None:
            order = "CDF_CROSSING"
        elif positive is not None:
            order = "RIGHT_EARLIER"
        elif negative is not None:
            order = "RIGHT_LATER"
        else:
            order = "EXACT_TIE"

        def witness(index):
            return None if index is None else {
                "horizon_index": index, "horizon": str(h[index]),
                "cdf_right_minus_left": str(g[index]),
            }

        checks.append({
            "process_interval": [str(x), str(y)],
            "observed_order": order,
            "satisfies_declared_direction": order in ("EXACT_TIE", "RIGHT_" + direction),
            "cdf_right_minus_left": list(map(str, g)),
            "positive_witness": witness(positive),
            "negative_witness": witness(negative),
        })
    verdicts = [pair["satisfies_declared_direction"] for pair in checks]
    status = ("ORDER_CONTRADICTED" if False in verdicts else
              "HOLD_UNSUPPORTED_ADJACENCY" if None in verdicts else "ORDER_CERTIFIED")
    return {
        "scope": "FROZEN_ANCHOR_PMF_ORDER_ON_DECLARED_GRID_NOT_PHYSICAL_MONOTONICITY",
        "artifact_sha256": expected_artifact_sha256,
        "policy_sha256": expected_policy_sha256,
        "expected_direction": direction,
        "status": status,
        "process_unit": unit,
        "all_adjacent_pairs_tied": all(pair["observed_order"] == "EXACT_TIE" for pair in checks),
        "anchors": len(anchors),
        "adjacent_checks": checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifact", "policy"):
        parser.add_argument(name, type=Path)
        parser.add_argument("--expected-" + name + "-sha256", required=True)
    a = parser.parse_args(argv)
    try:
        blobs = []
        for path in (a.artifact, a.policy):
            with path.open("rb") as f:
                blobs.append(f.read(MAX_BYTES + 1))
        data = audit(*blobs, expected_artifact_sha256=a.expected_artifact_sha256,
                     expected_policy_sha256=a.expected_policy_sha256)
    except (ValueError, OSError, RecursionError) as exc:
        parser.exit(2, f"switch process ordering unavailable: {exc}\n")
    print(json.dumps(data, sort_keys=True))
    return int(data["status"] != "ORDER_CERTIFIED")


if __name__ == "__main__":
    raise SystemExit(main())
