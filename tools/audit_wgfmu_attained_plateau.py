#!/usr/bin/env python3
"""Clip an externally reconstructed terminal-voltage envelope to a frozen band.

Input: {"target_v":[lo,hi], "max_adjacent_gap_s":q,
        "samples":[{"t_s":t,"dut_voltage_v":[lo,hi]}, ...]}.
All times share an externally established clock. Bounds at each observation
must already include differential node and path-drop uncertainty. Model the
lower and upper sample envelopes separately as piecewise linear only across
original admitted neighboring pairs. A reported interval is where the entire
constructed envelope stays in-band; it is not an analog between-sample
guarantee or evidence that unstated voltage/clock error is absent. Isolated
contacts of zero duration do not qualify. No range or window is tuned from
current observations; no current data is accepted.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_paired_current_dwell import MAX_BYTES, MAX_ROWS, budget, number, unique_fields
else:
    from audit_paired_current_dwell import MAX_BYTES, MAX_ROWS, budget, number, unique_fields


def _band(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError("expected [lower,upper] voltage bounds")
    lo, hi = map(number, value)
    if lo > hi:
        raise ValueError("reversed voltage bounds")
    return lo, hi


def _clip(lo, hi, value_at_start, value_at_end):
    """Keep u in [lo,hi] satisfying the linear margin >= 0."""
    if value_at_start >= 0 and value_at_end >= 0:
        return lo, hi
    if value_at_start < 0 and value_at_end < 0:
        return None
    root = -value_at_start / (value_at_end - value_at_start)
    if value_at_start < 0:
        lo = max(lo, root)
    else:
        hi = min(hi, root)
    return (lo, hi) if lo < hi else None


def audit(payload):
    if type(payload) is not dict or payload.keys() != {
        "target_v", "max_adjacent_gap_s", "samples"
    }:
        raise ValueError("expected a voltage band, gap cap and measured voltage envelope")
    target_low, target_high = _band(payload["target_v"])
    cap = number(payload["max_adjacent_gap_s"])
    rows = payload["samples"]
    if cap <= 0 or type(rows) is not list or not 2 <= len(rows) <= MAX_ROWS:
        raise ValueError("need positive gap cap and two or more bounded samples")
    points = []
    for row in rows:
        if type(row) is not dict or row.keys() != {"t_s", "dut_voltage_v"}:
            raise ValueError("expected measured t_s and dut_voltage_v")
        t = number(row["t_s"])
        if points and t <= points[-1][0]:
            raise ValueError("measured times must strictly increase")
        points.append((t, *_band(row["dut_voltage_v"])))

    windows = []
    skipped = 0
    admitted = 0
    for (t0, lo0, hi0), (t1, lo1, hi1) in zip(points, points[1:]):
        if t1-t0 > cap:
            skipped += 1
            continue
        admitted += 1
        clip = _clip(0, 1, lo0-target_low, lo1-target_low)
        if clip is not None:
            clip = _clip(*clip, target_high-hi0, target_high-hi1)
        if clip is None:
            continue
        a, b = (t0 + u*(t1-t0) for u in clip)
        budget(a, b, b-a)
        if windows and windows[-1][1] == a:
            windows[-1] = (windows[-1][0], b)
        else:
            windows.append((a, b))

    # Earliest interval breaks equal-duration ties.
    longest = max(windows, key=lambda w: w[1]-w[0]) if windows else None
    duration = longest[1]-longest[0] if longest else 0
    return {
        "scope": "EXTERNALLY_RECONSTRUCTED_TERMINAL_VOLTAGE_PWL_ENVELOPE_ONLY",
        "status": "QUALIFIED" if windows else "NO_QUALIFIED_WINDOW",
        "qualified_windows_s": [list(map(str, w)) for w in windows],
        "longest_window_s": list(map(str, longest)) if longest else None,
        "longest_duration_s": str(duration),
        "admitted_segment_count": admitted,
        "skipped_gap_count": skipped,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-sha256", required=True)
    args = p.parse_args(argv)
    try:
        with args.receipt.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
        if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != args.expected_sha256:
            raise ValueError("receipt length or pinned SHA-256 mismatch")
        result = audit(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields))
    except (OSError, ValueError, RecursionError) as e:
        print(json.dumps({"status": "HOLD", "reason": str(e)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
