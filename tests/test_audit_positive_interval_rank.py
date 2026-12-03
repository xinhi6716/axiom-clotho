import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_positive_interval_rank import audit


def receipt(box):
    data = json.dumps({"matrix_bounds": box}).encode()
    return data, hashlib.sha256(data).hexdigest()


def cycle_oracle(box):
    """Directly enumerate alternating simple cycles of every possible size."""
    m, n = len(box), len(box[0])
    for k in range(2, min(m, n)+1):
        for rr in itertools.permutations(range(m), k):
            for cc in itertools.permutations(range(n), k):
                upper, lower = Fraction(1), Fraction(1)
                for j, c in enumerate(cc):
                    upper *= Fraction(box[rr[j]][c][1])
                    lower *= Fraction(box[rr[(j+1) % k]][c][0])
                if upper < lower:
                    return False
    return True


class PositiveIntervalRankTest(unittest.TestCase):
    @staticmethod
    def verify_certificate(box, result):
        cert = result["certificate"]
        if result["rank_one_feasible"]:
            rows = list(map(Fraction, cert["row_factors"]))
            cols = list(map(Fraction, cert["column_factors"]))
            assert len(rows) == len(box)
            assert len(cols) == len(box[0])
            assert min(rows+cols) > 0
            for rr, row in zip(rows, box):
                for cc, (lo, hi) in zip(cols, row):
                    assert Fraction(lo) <= rr*cc <= Fraction(hi)
        else:
            edges = cert["edges"]
            prod = Fraction(1)
            for edge, nxt in zip(edges, edges[1:]+edges[:1]):
                src, dst = edge["from"], edge["to"]
                assert dst == nxt["from"]
                assert src["kind"] != dst["kind"]
                if src["kind"] == "row":
                    bound = 1/Fraction(box[src["index"]][dst["index"]][0])
                else:
                    bound = Fraction(box[dst["index"]][src["index"]][1])
                assert bound == Fraction(edge["factor_bound"])
                prod *= bound
            assert prod == Fraction(cert["cycle_product"]) < 1

    def test_locally_compatible_minors_can_hide_six_edge_contradiction(self):
        box = [
            [["2", "4"], ["1/4", "1"], ["1/4", "4"]],
            [["1/4", "4"], ["2", "4"], ["1/4", "1"]],
            [["1/4", "1"], ["1/4", "4"], ["2", "4"]],
        ]
        for rr in itertools.combinations(range(3), 2):
            for cc in itertools.combinations(range(3), 2):
                self.assertTrue(audit(*receipt([[box[i][j] for j in cc] for i in rr]))["rank_one_feasible"])
        found = audit(*receipt(box))
        self.assertEqual(found["decision"], "EXCLUDED_RANK_AT_MOST_ONE")
        self.assertEqual(len(found["certificate"]["edges"]), 6)
        self.verify_certificate(box, found)

    def test_exact_boundary_and_rectangles(self):
        for box in ([[["1/3", "1/3"], ["3", "3"]]],
                    [[["1/3", "1/3"]], [["3", "3"]]],
                    [[["1/3", "1/3"], ["1/9", "1/9"]],
                     [["3", "3"], ["1", "1"]]]):
            found = audit(*receipt(box))
            self.assertTrue(found["rank_one_feasible"])
            self.assertFalse(found["rank_zero_feasible"])
            self.verify_certificate(box, found)

    def test_oracle_and_checkable_certificates(self):
        rng = random.Random(8435)
        levels = ["1/5", "1/3", "1/2", "3/4", "1", "5/4", "2", "3", "5"]
        for k in range(600):
            m, n = rng.randrange(1, 5), rng.randrange(1, 5)
            box = [[sorted(rng.choices(levels, k=2), key=Fraction)
                    for _ in range(n)] for _ in range(m)]
            found = audit(*receipt(box))
            with self.subTest(trial=k):
                self.assertEqual(found["rank_one_feasible"], cycle_oracle(box))
                self.verify_certificate(box, found)

    def test_nonpositive_intervals_do_not_produce_rank_one_claim(self):
        found = audit(*receipt([[["-1", "0"], ["0", "1"]]]))
        self.assertTrue(found["rank_zero_feasible"])
        self.assertIsNone(found["rank_one_feasible"])
        found = audit(*receipt([[["-1", "-1"], ["1", "1"]]]))
        self.assertFalse(found["rank_zero_feasible"])
        self.assertIsNone(found["rank_one_feasible"])

    def test_malformed_and_hash_fail_closed(self):
        for bad in ([], [[["1", "2"]], [["2", "3"], ["4", "5"]]],
                    [[["2", "1"]]], [[[1, 2]]], [[["1e0", "2"]]],
                    [[["1", "2"]]*33], [[["1", "9"*61]]]):
            with self.subTest(box=bad), self.assertRaises(ValueError):
                audit(*receipt(bad))
        raw = b'{"matrix_bounds":[],"matrix_bounds":[[["1","1"]]]}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(raw, hashlib.sha256(raw).hexdigest())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit(receipt([[["1", "2"]]])[0], "0"*64)

    def test_cli_exact_file_pin(self):
        tool = Path(__file__).absolute().parents[1]/"tools/audit_positive_interval_rank.py"
        raw, digest = receipt([[["1/5", "1/5"]]])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"box.json"
            p.write_bytes(raw)
            cmd = [sys.executable, str(tool), str(p), "--expected-sha256", digest]
            run = subprocess.run(cmd, capture_output=True, text=True, check=True)
            found = json.loads(run.stdout)
            self.assertEqual(found["receipt_sha256"], digest)
            self.verify_certificate([[["1/5", "1/5"]]], found)
            p.write_bytes(raw+b"\n")
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertFalse(run.stdout)
            self.assertIn("SHA-256", run.stderr)


if __name__ == "__main__":
    unittest.main()
