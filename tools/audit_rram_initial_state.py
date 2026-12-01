#!/usr/bin/env python3
"""Invert declared state-domain read bands for an exogenous saturating prefix.

Input is a JSON object with schema "rram-initial-state-audit-v1", integer
tick rails and increments, an initial_state band, and ordered observations
with applied_steps and state_band. Bands are closed. Each endpoint is an
integer tick or an exact decimal-integer/fraction string (e.g. "7/2").
This is an interval-feasibility calculation, not a current-to-state
calibration: raw electrical current is not a state-band input.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import os
import re
import stat
import sys

from rram_saturating_prefix import describe

_SCHEMA = "rram-initial-state-audit-v1"
_MAX_BYTES = 4 * 1024 * 1024
_RATIONAL = re.compile(r"-?(?:0|[1-9][0-9]{0,39})(?:/[1-9][0-9]{0,39})?\Z")


def _number(value):
    if type(value) is int and abs(value) < 2**53:
        return Fraction(value)
    if isinstance(value, str) and _RATIONAL.fullmatch(value):
        return Fraction(value)
    raise ValueError("band endpoint must be a safe integer or bounded exact fraction string")


def _band(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("a state band must have two endpoints")
    lo, hi = map(_number, value)
    if lo > hi:
        raise ValueError("state band lower endpoint exceeds upper")
    return lo, hi


def _intersect(left, right):
    if left is None or right is None:
        return None
    lo = max(left[0], right[0])
    hi = min(left[1], right[1])
    return (lo, hi) if lo <= hi else None


def _invert(p, observed, rails):
    shift = int(p["shift"])
    low, high = p["lower_image"], p["upper_image"]
    a, b = observed
    if b < low or a > high:
        return None
    lo = rails[0] if a <= low else a - shift
    hi = rails[1] if b >= high else b - shift
    return _intersect(rails, (lo, hi))


def _image(p, initial):
    if initial is None:
        return None
    lo, hi = p["lower_image"], p["upper_image"]
    shift = int(p["shift"])
    return tuple(min(hi, max(lo, x + shift)) for x in initial)


def _wire(band):
    return None if band is None else [str(endpoint) for endpoint in band]


def _summarize(p, posterior):
    current = _image(p, posterior)
    return {
        "applied_steps": p["applied_steps"],
        "feasible_initial_band": _wire(posterior),
        "initial_band_width": None if posterior is None else str(posterior[1] - posterior[0]),
        "compatible_state_band": _wire(current),
        "compatible_state_width": None if current is None else str(current[1] - current[0]),
        "unique_initial_state": posterior is not None and posterior[0] == posterior[1],
        "unique_current_state": current is not None and current[0] == current[1],
    }


def audit(value):
    fields = {"schema", "rails", "increments", "initial_state", "observations"}
    if not isinstance(value, dict) or set(value) != fields or value["schema"] != _SCHEMA:
        raise ValueError("expected the exact rram-initial-state-audit-v1 schema")
    forward = describe({
        "schema": "rram-saturating-prefix-v1",
        "rails": value["rails"],
        "increments": value["increments"],
    })
    rails = tuple(map(Fraction, forward["rails"]))
    initial = posterior = _band(value["initial_state"])
    if _intersect(rails, posterior) != posterior:
        raise ValueError("initial_state must lie inside the rails")
    maps = forward["prefix_maps"]
    observations = value["observations"]
    if not isinstance(observations, list) or len(observations) > len(maps):
        raise ValueError("observations must be a list with at most one band per prefix")
    prev = -1
    checkpoints = []
    first_conflict = None
    for row in observations:
        if not isinstance(row, dict) or set(row) != {"applied_steps", "state_band"}:
            raise ValueError("observations must contain applied_steps and state_band only")
        n = row["applied_steps"]
        if type(n) is not int or not prev < n < len(maps):
            raise ValueError("observation prefixes must be strictly increasing and in range")
        prev = n
        band = _band(row["state_band"])
        before = posterior
        posterior = _intersect(posterior, _invert(maps[n], band, rails))
        if before is not None and posterior is None:
            first_conflict = n
        checkpoints.append({
            **_summarize(maps[n], posterior),
            "declared_state_band": _wire(band),
            "prior_compatible_state_band": _wire(_image(maps[n], before)),
        })
    return {
        "schema": _SCHEMA,
        "initial_state": _wire(initial),
        "first_inconsistent_prefix": first_conflict,
        "checkpoints": checkpoints,
        "final": _summarize(maps[-1], posterior),
    }


def _unique(pairs):
    values = {}
    for key, item in pairs:
        if key in values:
            raise ValueError("duplicate JSON key")
        values[key] = item
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence")
    args = parser.parse_args()
    try:
        fd = os.open(args.sequence, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("sequence input must be a regular file")
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("sequence input exceeds 4 MiB")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique))
        result["sequence_sha256"] = hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RecursionError) as exc:
        print(f"audit-rram-initial-state: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
