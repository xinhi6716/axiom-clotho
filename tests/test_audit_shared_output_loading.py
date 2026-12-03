from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_shared_output_loading import audit


def payload(groups, output_pair=(0, 1)):
    ids = [f"f{i}" for i in range(len(groups[0]))]
    centers = []
    for i, rows in enumerate(groups):
        axes = []
        for col in zip(*rows):
            features = {}
            for name, (lo, hi) in zip(ids, col):
                mid, radius = (F(lo) + F(hi))/2, (F(hi) - F(lo))/2
                features[name] = {"plus": str(mid), "minus": str(-mid),
                                  "error_plus": str(radius), "error_minus": str(radius),
                                  "third_derivative_bound": "0"}
            axes.append([{"h": "1", "features": features}])
        centers.append({"center_id": f"c{i}", "axes": axes})
    return {"protocol_sha256": "1"*64, "feature_ids": ids,
            "output_pair": [ids[i] for i in output_pair], "centers": centers}


def encode(receipt):
    raw = json.dumps(receipt).encode()
    return raw, sha256(raw).hexdigest()


def actual(groups, pair=(0, 1)):
    return audit(*encode(payload(groups, pair)))


def oracle(boxes):
    # A candidate line enters/exits each compact rectangle only at a
    # corner direction, except at the separately checked vertical.
    if all(lo <= 0 <= hi for (lo, hi), _ in boxes):
        return True
    corners = [list(product(a, b)) for a, b in boxes]
    knots = sorted({F(0)} | {F(y)/F(x) for rect in corners for x, y in rect if x != 0})
    candidates = knots + [knots[0]-1, knots[-1]+1]
    candidates += [(a+b)/2 for a, b in zip(knots, knots[1:])]
    for m in candidates:
        if all(min(v := [y - m*x for x, y in rect]) <= 0 <= max(v) for rect in corners):
            return True
    return False


def point(*rows):
    return [[(x, x) for x in row] for row in rows]


class SharedLoading(unittest.TestCase):
    def test_scalar_centers_with_shared_input_slope_can_have_different_output_loading(self):
        a = point((1, 2), (2, 4), (0, 0))
        b = point((1, 2), (3, 6), (0, 0))
        got = actual([a, b])
        self.assertTrue(all(c["rank_one_compatible"] for c in got["centers"]))
        self.assertTrue(got["common_input_direction_compatible"])
        self.assertEqual(got["decision"], "PROJECTED_SHARED_OUTPUT_LOADING_EXCLUDED")
        self.assertIsNone(got["output_rank_witness"])
        self.assertTrue(actual([a, b], (1, 2))["shared_output_loading_compatible"])

    def test_shared_loading_does_not_require_a_single_input_direction_or_full_output(self):
        a = point((1, 2), (2, 4), (0, 0))
        b = point((2, -1), (4, -2), (9, 9))
        got = actual([a, b])
        self.assertEqual([c["rank_one_compatible"] for c in got["centers"]], [True, False])
        self.assertFalse(got["common_input_direction_compatible"])
        self.assertTrue(got["shared_output_loading_compatible"])
        self.assertEqual(got["output_rank_witness"]["second_per_first_feature_slope"], "2")

    def test_vertical_zero_negative_and_closed_touch(self):
        for centers, kind, slope in (
            ([point((0, 0), (1, 2), (0, 0))]*2, "vertical", None),
            ([point((0, 0), (0, 0), (0, 0))]*2, "zero_matrix", None),
            ([point((1, 2), (-2, -4), (0, 0))]*2, "finite_slope", "-2"),
            ([[((1, 1), (0, 0)), ((0, 1), (0, 0)), ((0, 0), (0, 0))],
              [((1, 1), (0, 0)), ((1, 2), (0, 0)), ((0, 0), (0, 0))]], "finite_slope", "1"),
        ):
            wit = actual(centers)["output_rank_witness"]
            self.assertEqual((wit["kind"], wit["second_per_first_feature_slope"]), (kind, slope))

    def test_seeded_oracle_and_witness(self):
        rng = random.Random(20431)
        for case in range(900):
            def box():
                a, b = sorted(rng.randrange(-8, 9) for _ in range(2))
                return F(a, 2), F(b, 2)
            groups = [[[box(), box()] for _ in range(4)] for _ in range(rng.randrange(2, 6))]
            i, j = rng.sample(range(4), 2)
            if case % 3 == 0:
                for rows in groups:
                    rows[j] = [(-2*b, -2*a) for a, b in rows[i]]
            if case % 3 == 1:
                for rows in groups:
                    rows[i] = [(0, 0)]*2
            columns = [(r[i][a], r[j][a]) for r in groups for a in (0, 1)]
            got = actual(groups, (i, j))
            self.assertEqual(got["shared_output_loading_compatible"], oracle(columns))
            w = got["output_rank_witness"]
            if w:
                points = [tuple(F(col["derivative_by_output"][k]) for k in got["output_pair"])
                          for col in w["projected_columns"]]
                self.assertEqual(len(points), len(columns))
                for point_, bounds in zip(points, columns):
                    self.assertTrue(all(l <= v <= h for v, (l, h) in zip(point_, bounds)))
                self.assertTrue(all(x*v == y*u for (x, y), (u, v) in product(points, repeat=2)))

    def test_conflict_invalid_schema_and_cli_hash(self):
        r = payload([point((1, 2), (2, 4), (0, 0))]*2)
        r["centers"][0]["axes"][0].append(
            {"h": "2", "features": r["centers"][0]["axes"][0][0]["features"]})
        raw, pin = encode(r)
        got = audit(raw, pin)
        self.assertEqual(got["decision"], "HOLD_INCONSISTENT_ENTRY_BOUNDS")
        self.assertIsNone(got["shared_output_loading_compatible"])
        script = Path(__file__).resolve().parents[1]/"tools"/"audit_shared_output_loading.py"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"input.json"
            f.write_bytes(raw)
            cmd = [sys.executable, str(script), str(f), "--expected-sha256"]
            self.assertEqual(subprocess.run(cmd+[pin], capture_output=True).returncode, 1)
            self.assertEqual(subprocess.run(cmd+["0"*64], capture_output=True).returncode, 2)
            r["centers"][0]["axes"][0].pop()
            clean, clean_pin = encode(r)
            f.write_bytes(clean)
            self.assertEqual(subprocess.run(cmd+[clean_pin], capture_output=True).returncode, 0)
        r["output_pair"] = ["f0", "f0"]
        with self.assertRaises(ValueError):
            audit(*encode(r))


if __name__ == "__main__":
    unittest.main()
