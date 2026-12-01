"""Frozen hard linkage of two calibration epoch offsets."""

import hashlib
import io
from itertools import islice

if __package__:
    from .calibrate_device_max import DIGEST, exact_decimal, keyed_rows
else:
    from calibrate_device_max import DIGEST, exact_decimal, keyed_rows


def read_epoch_linkage(domains, raw, digest):
    """Read one hash-pinned, feasible hard difference bound for two epochs."""
    if not DIGEST.fullmatch(digest) or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("links SHA-256 mismatch")
    if len(domains) != 2:
        raise ValueError("linked mode requires exactly two epochs")
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    rows = list(islice(keyed_rows(stream, ("epoch_a", "epoch_b", "max_difference"), "links"), 2))
    if len(rows) != 1 or set(rows[0][1]) != set(domains):
        raise ValueError("links must contain one row naming the two distinct roster epochs")
    line, (a, b), (bound,) = rows[0]
    limit = exact_decimal(bound, line)
    if limit < 0:
        raise ValueError("max_difference must be nonnegative")
    if max(domains[a][0] - domains[b][1], domains[b][0] - domains[a][1]) > limit:
        raise ValueError("linked epoch support is empty")
    return a, b, limit
