#!/usr/bin/env python3
"""Audit the largest initialization ambiguity of a noiseless bounded-state read plan.

This is a design diagnostic for abstract state reads, not a model of measured
current, quantization, observation noise, or state-dependent command effects.
"""

import argparse
import hashlib
import json
import os
import stat
import sys

from rram_saturating_prefix import describe


SCHEMA = "rram-initial-observability-v1"
_MAX_BYTES = 1024 * 1024


def _packed_worst(rail_lo, rail_hi, intervals):
    endpoint = rail_lo
    width, witness = 0, [rail_lo, rail_lo]

    def consider(start, stop):
        nonlocal width, witness
        if stop - start > width:
            width, witness = stop - start, [start, stop]

    for left, right in sorted(intervals):
        consider(endpoint, left)
        endpoint = max(endpoint, right)
    consider(endpoint, rail_hi)
    return {"max_unresolved_initial_width": width, "earliest_witness": witness}


def audit(document):
    """Report a sharp ambiguity bound before any observations are available.

    Each prefix map increases with slope one on exactly its active interval
    (lower_image-shift, upper_image-shift), clipped to the initial domain.
    Two initial values give the same vector iff the whole segment joining them
    avoids the interior of every active interval. Thus the longest remaining
    gap is attained at its endpoints. Coincident intervals provide redundancy
    against a missing read, but do not improve the noiseless resolution.
    """
    if type(document) is not dict or set(document) != {"schema", "sequence", "anchors"}:
        raise ValueError("supply exactly schema, sequence, and anchors")
    if document["schema"] != SCHEMA:
        raise ValueError("unsupported observability schema")
    path = describe(document["sequence"])
    low, high = path["rails"]
    prefixes = path["prefix_maps"]
    anchors = document["anchors"]
    if (type(anchors) is not list or len(anchors) > 128
            or any(type(i) is not int or not 0 <= i < len(prefixes) for i in anchors)
            or len(anchors) != len(set(anchors))):
        raise ValueError("anchors must be distinct valid prefixes, at most 128")
    active = {}
    for i in sorted(anchors):
        row = prefixes[i]
        shift = int(row["shift"])
        left = max(low, row["lower_image"] - shift)
        right = min(high, row["upper_image"] - shift)
        active[i] = (left, right) if left < right else None
    intervals = [item for item in active.values() if item is not None]
    return {
        "schema": SCHEMA,
        "scope": "noiseless direct observations of an abstract clipped state",
        "rails": [low, high],
        "complete": _packed_worst(low, high, intervals),
        "anchors": [{"prefix": i, "strict_increase_interval": item}
                    for i, item in active.items()],
        "single_read_outages": [
            {"omitted_prefix": omit, **_packed_worst(low, high, [
                item for i, item in active.items() if i != omit and item is not None
            ])} for omit in active
        ],
    }


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    args = parser.parse_args()
    try:
        fd = os.open(args.plan, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ValueError("plan must be a regular file")
            raw = handle.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("plan exceeds 1 MiB")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
        result["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RecursionError) as exc:
        print(f"rram-anchor-observability: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
