from itertools import combinations, permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.check_grid_fiducial_orientation import check_grid_fiducial_orientation

ROOT = Path(__file__).resolve().parents[1]
POLICY = ["identity", "flip_rows", "flip_columns", "rotate_180",
          "transpose", "rotate_90_cw", "rotate_90_ccw", "anti_transpose"]


def manifest(a, b, anchors=(), policy=POLICY):
    return {"schema_version": 1, "source_shape": list(a), "target_shape": list(b),
            "allowed_transforms": list(policy),
            "source_fiducials": [{"id": f"P{i}", "coordinate": list(s)}
                                 for i, (s, _) in enumerate(anchors)],
            "target_fiducials": [{"id": f"P{i}", "coordinate": list(t)}
                                 for i, (_, t) in reversed(list(enumerate(anchors)))]}


def maps_by_corner_distances(a, b):
    ap, bp = (list(product(range(r), range(c))) for r, c in (a, b))
    ac, bc = (list(product((0, r - 1), (0, c - 1))) for r, c in (a, b))
    def distances(point, corners):
        return tuple(sum((x - y) ** 2 for x, y in zip(point, corner)) for corner in corners)

    for corner_image in permutations(bc):
        lookup = {distances(p, corner_image): p for p in bp}
        given = {p: lookup.get(distances(p, ac)) for p in ap}
        if (None not in given.values() and set(given.values()) == set(bp)
                and tuple(given[p] for p in ac) == corner_image):
            yield given


class TestGridFiducialOrientation(unittest.TestCase):
    def test_oracle_all_zero_one_two_nonreusing_anchors(self):
        for a, b in [((2, 2), (2, 2)), ((2, 3), (2, 3)), ((2, 3), (3, 2)),
                     ((3, 3), (3, 3)), ((2, 3), (2, 4))]:
            ap, bp = (list(product(range(r), range(c))) for r, c in (a, b))
            maps = list(maps_by_corner_distances(a, b))
            options = ((),) + tuple(((x, y),) for x, y in product(ap, bp)) + tuple(
                tuple(zip(xs, ys)) for xs in combinations(ap, 2) for ys in permutations(bp, 2))
            for anchors in options:
                possible = [m for m in maps if all(m[s] == t for s, t in anchors)]
                fixed = sum(len({m[s] for m in possible}) == 1 for s in ap)
                got = check_grid_fiducial_orientation(manifest(a, b, anchors))
                self.assertEqual((got["dimension_compatible_transforms"], got["surviving_transforms"],
                                  got["source_cells_with_same_image"]), (len(maps), len(possible), fixed))

    def test_exact_policy_names_and_partial_cell_invariance(self):
        a = (3, 3)
        p = (0, 1)
        expected = [(0, 1), (2, 1), (0, 1), (2, 1),
                    (1, 0), (1, 2), (1, 0), (1, 2)]
        for name, q in zip(POLICY, expected):
            got = check_grid_fiducial_orientation(manifest(a, a, [(p, q)], [name]))
            self.assertEqual(got["orientation_status"], "unique", name)
        got = check_grid_fiducial_orientation(manifest(
            a, a, [((0, 1), (0, 1))], ["identity", "flip_columns"]))
        self.assertEqual(got["orientation_status"], "ambiguous")
        self.assertEqual(got["source_cells_with_same_image"], 3)

    def test_invalid_shapes_rosters_and_foreign_outcomes(self):
        for key, bad in [
            ("source_shape", [1, 3]), ("source_shape", [True, 3]), ("target_shape", [1000, 1001]),
            ("allowed_transforms", ["identity", "identity"]), ("allowed_transforms", ["resize"]),
            ("source_fiducials", [{"id": "missing", "coordinate": [0, 0]}]),
            ("source_fiducials", [{"id": "unknown", "coordinate": [0, 0]}]),
            ("source_fiducials", [{"id": "P0", "coordinate": [True, 0]}]),
            ("source_fiducials", [{"id": "P0", "coordinate": [2, 0]}]),
            ("source_fiducials", [{"id": "P0", "coordinate": [0, 0], "value": 5}]),
            ("source_fiducials", [{"id": "P0", "coordinate": [0, 0]}] * 2),
            ("source_fiducials", [{"id": x, "coordinate": [0, 0]} for x in ("P0", "P1")]),
            ("scored_values", [1, 2, 3]),
        ]:
            m = manifest((2, 2), (2, 2), [((0, 0), (0, 0))])
            m[key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                check_grid_fiducial_orientation(m)

    def test_actual_cli_distinguishes_policy_from_paired_anchor(self):
        tool = ROOT / "tools" / "check_grid_fiducial_orientation.py"
        args = [sys.executable, "-I", str(tool)]
        with tempfile.TemporaryDirectory() as parent:
            path = Path(parent) / "manifest.json"
            examples = [(manifest((2, 2), (2, 2), policy=["identity"]), 1, "unique"),
                        (manifest((2, 2), (2, 2), [((0, 0), (1, 0))]), 1, "ambiguous"),
                        (manifest((2, 3), (3, 2), [((0, 1), (1, 1))], ["rotate_90_cw"]), 0, "unique"),
                        (manifest((2, 3), (2, 4)), 1, "impossible")]
            for m, code, status in examples:
                path.write_text(json.dumps(m), encoding="utf-8")
                received = subprocess.run(args + [str(path)], capture_output=True, text=True)
                self.assertEqual(received.returncode, code)
                self.assertEqual(json.loads(received.stdout)["orientation_status"], status)
                self.assertNotIn("P0", received.stdout)
                self.assertNotIn("rotate_90_cw", received.stdout)
            path.write_text('{"source_shape":[2,2],"source_shape":[3,3]}', encoding="utf-8")
            received = subprocess.run(args + [str(path)], capture_output=True, text=True)
            self.assertEqual((received.returncode, received.stdout), (2, ""))
