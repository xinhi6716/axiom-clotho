from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_replicated_response_rank import audit


def payload(groups):
    ids = [f"f{i}" for i in range(len(groups[0]))]
    reps = []
    for i, rows in enumerate(groups):
        axes = []
        for j in range(2):
            features = {}
            for key, entry in zip(ids, rows):
                lo, hi = map(F, entry[j])
                mid, radius = (lo + hi) / 2, (hi - lo) / 2
                features[key] = {"plus": str(mid), "minus": str(-mid), "error_plus": str(radius),
                                 "error_minus": str(radius), "third_derivative_bound": "0"}
            axes.append([{"h": "1", "features": features}])
        reps.append({"repeat_id": f"r{i}", "axes": axes})
    return {"protocol_sha256": "0" * 64, "feature_ids": ids, "repeats": reps}


def encode(r):
    raw = json.dumps(r).encode()
    return raw, sha256(raw).hexdigest()


def evaluate(groups):
    return audit(*encode(payload(groups)))


def feasible(rows):
    if all(x[0] <= 0 <= x[1] for x, _ in rows):
        return True
    vertices = [list(product(x, y)) for x, y in rows]
    boundaries = sorted({F(0)} | {F(y) / F(x) for cs in vertices for x, y in cs if x})
    probes = boundaries + [boundaries[0]-1, boundaries[-1]+1]
    probes += [(a+b)/2 for a, b in zip(boundaries, boundaries[1:])]
    return any(all(min(res := [y-t*x for x, y in corners]) <= 0 <= max(res)
                   for corners in vertices) for t in probes)


class ReplicatedRank(unittest.TestCase):
    def test_shared_direction_relaxation_cannot_establish_common_jacobian(self):
        zero = ((0, 0), (0, 0))
        a = [((1, 1), (0, 1)), ((0, 1), (1, 1)), zero]
        b = [((0, 1), (0, 0)), ((0, 0), (0, 1)), zero]
        got = evaluate([a, b])
        self.assertTrue(all(r["scalar_rank_compatible"] for r in got["repeat_summaries"]))
        self.assertTrue(got["shared_direction_compatible"])
        self.assertEqual(got["common_jacobian_intervals"],
                         {"f0": [["1", "1"], ["0", "0"]], "f1": [["0", "0"], ["1", "1"]],
                          "f2": [["0", "0"], ["0", "0"]]})
        self.assertEqual(got["decision"], "COMMON_SCALAR_JACOBIAN_EXCLUDED")

    def test_reproducibility_conflict_is_not_a_rank_claim(self):
        a = [((1, 1), (2, 2))] * 3
        b = [((2, 2), (4, 4))] * 3
        got = evaluate([a, b])
        self.assertTrue(got["shared_direction_compatible"])
        self.assertEqual(got["decision"], "HOLD_BETWEEN_REPEAT_CONFLICT")
        self.assertEqual(len(got["between_repeat_conflicts"]), 6)
        self.assertEqual(got["between_repeat_conflicts"][0]["lower_limit_repeat_ids"], ["r1"])
        self.assertEqual(got["between_repeat_conflicts"][0]["upper_limit_repeat_ids"], ["r0"])
        self.assertIsNone(got["common_jacobian_intervals"])

    def test_within_repeat_conflict_cannot_be_dropped(self):
        r = payload([[((1, 1), (0, 0))] * 3] * 2)
        levels = r["repeats"][0]["axes"][0]
        levels.append({"h": "2", "features": dict(levels[0]["features"])})
        got = audit(*encode(r))
        self.assertEqual(got["decision"], "HOLD_WITHIN_REPEAT_CONFLICT")
        self.assertEqual(len(got["repeat_summaries"][0]["inconsistent_entries"]), 3)
        self.assertIsNone(got["shared_direction_compatible"])

    def test_seeded_exact_intersection_and_projective_oracle(self):
        rng = random.Random(17842)
        for i in range(1100):
            n, m = rng.randrange(3, 7), rng.randrange(2, 5)
            common_points = [(F(rng.randrange(-7, 8), 2), F(rng.randrange(-7, 8), 2))
                             for _ in range(n)]
            groups = [[tuple((p - F(rng.randrange(4), 2), p + F(rng.randrange(4), 2)) for p in row)
                       for row in common_points] for _ in range(m)]
            if i % 3 == 1:
                idx = rng.randrange(n)
                groups[-1][idx] = tuple((lo+F(4), hi+F(4)) for lo, hi in groups[-1][idx])
            if i % 3 == 2:
                groups = [[((x[0], x[1]), (-2*x[1], -2*x[0])) for x, _ in rows]
                          for rows in groups]
            got = evaluate(groups)
            shared = feasible([row for s in groups for row in s])
            self.assertEqual(got["shared_direction_compatible"], shared)
            self.assertEqual([r["scalar_rank_compatible"] for r in got["repeat_summaries"]],
                             [feasible(s) for s in groups])
            common = [tuple((max(interval[0] for interval in box),
                             min(interval[1] for interval in box))
                            for box in zip(*rows)) for rows in zip(*groups)]
            if any(lo > hi for row in common for lo, hi in row):
                self.assertEqual(got["decision"], "HOLD_BETWEEN_REPEAT_CONFLICT")
                continue
            want = feasible(common)
            self.assertEqual(got["decision"], "COMMON_SCALAR_JACOBIAN_" +
                             ("COMPATIBLE" if want else "EXCLUDED"))
            if want:
                points = [list(map(F, p)) for p in got["witness"]["jacobian_rows"].values()]
                self.assertTrue(all(x*v == y*u for (x, y), (u, v) in combinations(points, 2)))
                for row, point in zip(common, points):
                    self.assertTrue(all(l <= p <= h for (l, h), p in zip(row, point)))

    def test_cli_exact_bytes_and_invalid_schema(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "audit_replicated_response_rank.py"
        cases = [(payload([[((0, 0), (1, 1))]*3]*2), 0),
                 (payload([[((1, 1), (1, 1))]*3, [((0, 0), (1, 1))]*3]), 1)]
        invalid = payload([[((0, 0), (1, 1))]*3]*2)
        invalid["repeats"][1]["repeat_id"] = "r0"
        cases.append((invalid, 2))
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp) / "manifest.json"
            for obj, code in cases:
                raw, pin = encode(obj)
                f.write_bytes(raw)
                cmd = [sys.executable, str(script), str(f), "--expected-sha256", pin]
                run = subprocess.run(cmd, capture_output=True)
                self.assertEqual(run.returncode, code, run.stderr)
                if code == 0:
                    self.assertEqual(json.loads(run.stdout)["witness"]["kind"], "vertical")
                f.write_bytes(raw + b"\n")
                self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
