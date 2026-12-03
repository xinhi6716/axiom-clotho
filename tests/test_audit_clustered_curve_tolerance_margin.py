from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_clustered_curve_tolerance_margin import audit

FILE = Path(__file__).resolve().parents[1]/"tools"/"audit_clustered_curve_tolerance_margin.py"


def row(a, b, u=0, v=0, t=0):
    return dict(zip(("residual_a", "residual_b", "loading_a", "loading_b", "tolerance"),
                    map(str, (a, b, u, v, t))))


def raw(c, support=((-2, 2),)):
    body = json.dumps({"support": [list(map(str, a)) for a in support], "clusters": c}).encode()
    return body, sha256(body).hexdigest()


def score(doc, x):
    deltas = []
    for cluster in doc.values():
        n = 0
        for values in cluster.values():
            a, b, u, v, t = (F(values[k]) for k in
                             ("residual_a", "residual_b", "loading_a", "loading_b", "tolerance"))
            n += int(abs(a+x*u) <= t) - int(abs(b+x*v) <= t)
        deltas.append((n, len(cluster)))
    return (sum(F(n, count) for n, count in deltas)/len(deltas),
            F(sum(n for n, _ in deltas), sum(c for _, c in deltas)))


def margins(result):
    return {(F(p["macro_margin"]), F(p["row_weighted_margin"]))
            for p in result["attained_margin_pairs"]}


class ClusteredTolerance(unittest.TestCase):
    def test_dense_chip_reverses_row_weighted_ranking(self):
        clusters = {"dense": {str(i): row(0, 1) for i in range(8)},
                    "small1": {"0": row(1, 0)}, "small2": {"0": row(1, 0)}}
        report = audit(*raw(clusters))
        self.assertEqual(margins(report), {(F(-1, 3), F(3, 5))})
        self.assertTrue(report["possible"]["strict_rank_reversal"])
        self.assertEqual(report["rows"], 10)

    def test_pinned_closed_point_and_support_hole(self):
        clusters = {"g": {"0": row(0, 2, u=1)}}
        self.assertEqual(margins(audit(*raw(clusters, ((-2, -1), (1, 2))))), {(F(0), F(0))})
        report = audit(*raw(clusters, ((-2, 2),)))
        self.assertEqual(margins(report), {(F(0), F(0)), (F(1), F(1))})
        p = next(p for p in report["attained_margin_pairs"] if p["macro_margin"] == "1")
        self.assertEqual((p["displacement"], p["cell_kind"]), ("0", "CLOSED_POINT"))

    def test_random_exact_partition_oracle(self):
        rng = random.Random(572407)
        for _ in range(800):
            g = {str(i): {str(j): row(rng.randint(-3, 3), rng.randint(-3, 3),
                                      rng.randint(-3, 3), rng.randint(-3, 3),
                                      rng.randint(0, 2)) for j in range(rng.randint(1, 4))}
                 for i in range(rng.randint(1, 4))}
            bands = ((-3, -1), (0, 3))
            # Integer inputs and slope in [-3,3] put all breakpoints on the
            # 1/6 lattice; sample the finer 1/12 lattice to hit open cells too.
            points = [F(x, 12) for l, h in bands for x in range(12*l, 12*h+1)]
            out = audit(*raw(g, bands))
            self.assertEqual(margins(out), {score(g, x) for x in points})
            for p in out["attained_margin_pairs"]:
                self.assertEqual(score(g, F(p["displacement"])),
                                 (F(p["macro_margin"]), F(p["row_weighted_margin"])))

    def test_invalid_roster(self):
        for g in ({}, {"c": {}}, {"bad id": {"0": row(0, 1)}},
                  {"c": {"0": row(0, 1, t=-1)}}):
            with self.assertRaises(ValueError):
                audit(*raw(g))

    def test_cli_exact_external_pin(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"receipt.json"
            body, pin = raw({"chip": {"0": row(0, 1)}})
            path.write_bytes(body)
            args = [sys.executable, str(FILE), str(path), "--expected-sha256", pin]
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout), audit(body, pin))
            path.write_bytes(body+b" ")
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("SHA-256", p.stderr)
            self.assertEqual(p.stdout, "")


if __name__ == "__main__":
    unittest.main()
