"""Compare possible orientations using only predeclared grid fiducial metadata."""
import argparse
import json
import os
from pathlib import Path
import stat
import unicodedata

MAX_CELLS = 1_000_000
MAX_BYTES = 8_000_000
# After optional transposition, reverse the target row and/or column axis.
TRANSFORMS = {
    "identity": (False, False, False),
    "flip_rows": (False, True, False),
    "flip_columns": (False, False, True),
    "rotate_180": (False, True, True),
    "transpose": (True, False, False),
    "rotate_90_cw": (True, False, True),
    "rotate_90_ccw": (True, True, False),
    "anti_transpose": (True, True, True),
}


def shape(value):
    if (type(value) is not list or len(value) != 2
            or any(type(n) is not int or not 2 <= n <= MAX_CELLS for n in value)
            or value[0] * value[1] > MAX_CELLS):
        raise ValueError("invalid shape")
    return tuple(value)


def roster(value, grid):
    if type(value) is not list or len(value) > min(MAX_CELLS, grid[0] * grid[1]):
        raise ValueError("invalid fiducial roster")
    found = {}
    occupied = set()
    for row in value:
        if type(row) is not dict or set(row) != {"id", "coordinate"}:
            raise ValueError("invalid fiducial declaration")
        key, coord = row["id"], row["coordinate"]
        if (type(key) is not str or not 1 <= len(key) <= 128 or key != key.strip()
                or key.casefold() in {"unknown", "unreported", "not_reported"}
                or any(unicodedata.category(c) in ("Cc", "Cs") for c in key)
                or key in found or type(coord) is not list or len(coord) != 2
                or any(type(k) is not int or not 0 <= k < size
                       for k, size in zip(coord, grid))):
            raise ValueError("invalid fiducial identity or coordinate")
        coordinate = tuple(coord)
        if coordinate in occupied:
            raise ValueError("fiducials cannot share one declared grid position")
        occupied.add(coordinate)
        found[key] = coordinate
    return found


def image(row, col, transform, target):
    swap, flip_row, flip_col = transform
    if swap:
        row, col = col, row
    return (target[0] - 1 - row if flip_row else row,
            target[1] - 1 - col if flip_col else col)


def check_grid_fiducial_orientation(manifest):
    """Return redacted compatibility counts, not verified physical lineage."""
    fields = {"schema_version", "source_shape", "target_shape", "allowed_transforms",
              "source_fiducials", "target_fiducials"}
    if (type(manifest) is not dict or set(manifest) != fields
            or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1):
        raise ValueError("invalid manifest")
    source, target = shape(manifest["source_shape"]), shape(manifest["target_shape"])
    names = manifest["allowed_transforms"]
    if (type(names) is not list or not 1 <= len(names) <= len(TRANSFORMS)
            or any(type(x) is not str or x not in TRANSFORMS for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("invalid allowed transform roster")
    a = roster(manifest["source_fiducials"], source)
    b = roster(manifest["target_fiducials"], target)
    if a.keys() != b.keys():
        raise ValueError("fiducial identities must pair exactly")
    dimension_candidates = [TRANSFORMS[name] for name in names
                            if (source[::-1] if TRANSFORMS[name][0] else source) == target]
    candidates = [t for t in dimension_candidates
                  if all(image(*coord, t, target) == b[key] for key, coord in a.items())]
    count = len(candidates)
    n_source = source[0] * source[1]
    if count <= 1:
        fixed = n_source if count else 0
    else:
        # Compare image with the first candidate only; no image or anchor ID
        # leaves the diagnostic. Degenerate axes were rejected at intake.
        fixed = 0
        first, *others = candidates
        for row in range(source[0]):
            for col in range(source[1]):
                match = image(row, col, first, target)
                fixed += all(image(row, col, t, target) == match for t in others)
    return {
        "schema_version": 1,
        "orientation_status": "impossible" if not count else "unique" if count == 1 else "ambiguous",
        "evidence_basis": "declared_fiducials" if a else "shape_and_policy_only",
        "matched_fiducials": len(a),
        "dimension_compatible_transforms": len(dimension_candidates),
        "surviving_transforms": count,
        "source_grid_cells": n_source,
        "source_cells_with_same_image": fixed,
    }


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        descriptor = os.open(args.manifest, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                             | getattr(os, "O_BINARY", 0))
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("manifest must be a regular file")
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("manifest too large")
        report = check_grid_fiducial_orientation(json.loads(
            raw.decode("utf-8"), object_pairs_hook=unique_object))
    except (OSError, ValueError, RecursionError):
        parser.exit(2, "error: invalid or unreadable grid fiducial manifest\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if (report["orientation_status"] == "unique" and report["matched_fiducials"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
