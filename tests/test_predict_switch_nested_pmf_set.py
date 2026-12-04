from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.predict_switch_nested_pmf_set import audit


TOOL = Path(__file__).resolve().parents[1] / "tools" / "predict_switch_nested_pmf_set.py"


def packet(**fields):
    return {
        "grid": [0, "0.50", 1, "2/1", 3],
        "rows": [{"wafer_id": "W", "cell_id": "A", "pmf": ["1/4", "1/2", "1/4", 0, 0]}],
        **fields,
    }


def run(doc):
    raw = json.dumps(doc).encode()
    return audit(raw, sha256(raw).hexdigest())


class NestedPmfSetTests(unittest.TestCase):
    def test_ties_exact_inclusion_and_explicit_tail(self):
        row = run(packet(threshold="1/2"))["rows"][0]
        self.assertEqual(row["scores"], ["1/2", "0", "1/2", "1", "1"])
        self.assertEqual(row["predicted_set"], ["0", "1/2", "1"])
        self.assertEqual(run(packet(threshold="0.49999"))["rows"][0]["predicted_set"], ["1/2"])
        self.assertEqual(run(packet(threshold=1))["rows"][0]["predicted_set"], ["0", "1/2", "1", "2", "3"])

    def test_modal_ties_and_no_threshold_vs_full_support(self):
        rows = [{"wafer_id": "W", "cell_id": "A", "pmf": ["1/3"] * 3}]
        score_only = run(packet(grid=[0, 1, 2], rows=rows))
        self.assertNotIn("threshold", score_only)
        self.assertNotIn("predicted_set", score_only["rows"][0])
        self.assertEqual(score_only["rows"][0]["scores"], ["0", "0", "0"])
        full = run(packet(threshold=None))
        self.assertIsNone(full["threshold"])
        self.assertEqual(full["rows"][0]["predicted_set"], full["grid"])
        self.assertEqual(full["fits_performed"], 0)

    def test_oracle_with_random_exact_pmf(self):
        rng = random.Random(413)
        for _ in range(300):
            weights = [rng.randrange(8) for _ in range(1 + rng.randrange(18))]
            if sum(weights) == 0:
                weights[0] = 1
            p = [F(w, sum(weights)) for w in weights]
            q0, q1 = sorted([F(rng.randrange(25), 24), F(rng.randrange(25), 24)])
            rows = [{"wafer_id": "W", "cell_id": "A", "pmf": list(map(str, p))}]
            def deploy(q):
                return run(packet(grid=list(range(len(p))), rows=rows, threshold=str(q)))["rows"][0]
            low, high = deploy(q0), deploy(q1)
            scores = [sum([other for other in p if other > value], F()) for value in p]
            self.assertEqual(list(map(F, low["scores"])), scores)
            self.assertEqual(low["scores"], high["scores"])
            for q, row in ((q0, low), (q1, high)):
                self.assertEqual(row["predicted_set"], [str(i) for i, s in enumerate(scores) if s <= q])
            self.assertLessEqual(set(low["predicted_set"]), set(high["predicted_set"]))

    def test_bad_grids_pmfs_thresholds_and_duplicate_observations(self):
        good = packet()["rows"][0]
        bad = [
            packet(grid=[0, 1, "2/2", 3, 4]), packet(grid=[-1, 0, 1, 2, 3]),
            packet(grid=[0, "0." + "0" * 45 + "1", 1, 3, 4]),
            packet(rows=[{**good, "pmf": [1]}]),
            packet(rows=[{**good, "pmf": ["1/2", "49/100", 0, 0, 0]}]),
            packet(rows=[{**good, "pmf": [0.5, "1/2", 0, 0, 0]}]),
            packet(rows=[{**good, "pmf": ["1/2", "3/4", "-1/4", 0, 0]}]),
            packet(rows=[{**good, "cell_id": ""}]), packet(rows=[good, good]),
            packet(threshold="-1/2"), packet(threshold="10001/10000"),
            packet(threshold=True),
        ]
        for doc in bad:
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                run(doc)
        r = run(packet(rows=[good, {**good, "wafer_id": "W2"}]))
        self.assertEqual(len(r["rows"]), 2)

    def test_cli_sha_and_duplicate_json_field_fail_closed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            raw = json.dumps(packet(threshold="1/2")).encode()
            path.write_bytes(raw)
            cli = [sys.executable, str(TOOL), str(path), "--expected-sha256"]
            good = subprocess.run([*cli, sha256(raw).hexdigest()], capture_output=True, check=True)
            self.assertEqual(json.loads(good.stdout)["receipt_sha256"], sha256(raw).hexdigest())
            bad = subprocess.run([*cli, "a" * 64], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(bad.stdout)
            dup = raw[:-1] + b', "grid": [0]}'
            path.write_bytes(dup)
            bad = subprocess.run([*cli, sha256(dup).hexdigest()], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"duplicate JSON field", bad.stderr)


if __name__ == "__main__":
    unittest.main()
