from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.fit_switch_process_anchors import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "fit_switch_process_anchors.py"


def source(rows=None, **overrides):
    if rows is None:
        rows = [("a1", "w1", "left", 0), ("a2", "w2", "left", 0),
                ("b1", "w3", "right", 2), ("b2", "w4", "right", 2),
                ("c1", "w5", "sparse", 1)]
    doc = {"split": "TRAIN_ONLY", "horizons": [1, 2], "max_iterations": 100,
           "tolerance": "1/10000000000", "min_distinct_wafers": 2,
           "shrinkage_to_pooled": 0, "fallback": "ABSTAIN", "process_unit": "degree_C",
           "anchor_coordinates": {"right": 3, "left": "1/2", "sparse": 1, "absent": 2},
           "max_anchor_gap": "3/2",
           "observations": {chip: {"wafer_id": wafer, "stratum": recipe,
                                   "intervals": [{"earliest_index": k, "latest_index": k}]}
                            for chip, wafer, recipe, k in rows}}
    doc.update(overrides)
    raw = json.dumps(doc).encode()
    return raw, sha256(raw).hexdigest()


class TestProcessAnchorFit(unittest.TestCase):
    def test_preserve_sparse_and_unobserved_training_anchor_coordinates(self):
        result = audit(*source())
        a = result["fit_artifact"]
        self.assertEqual(result["status"], "FITTED")
        self.assertEqual(a["process_unit"], "degree_C")
        self.assertEqual(a["max_anchor_gap"], "3/2")
        self.assertEqual(a["anchors"], [
            {"process_value": "1/2", "pmf": ["1", "0", "0"]},
            {"process_value": "1", "pmf": None},
            {"process_value": "2", "pmf": None},
            {"process_value": "3", "pmf": ["0", "0", "1"]},
        ])
        self.assertEqual([d["status"] for d in result["anchor_diagnostics"]][1:3],
                         ["SPARSE_FALLBACK", "UNOBSERVED"])
        self.assertNotIn("w5", json.dumps(result))
        train = b'{"chips":{"a1":"w1","a2":"w2","b1":"w3","b2":"w4","c1":"w5"}}'
        self.assertEqual(a["training_roster_canonical_sha256"], sha256(train).hexdigest())

    def test_exact_alias_and_missing_anchor_fail(self):
        with self.assertRaisesRegex(ValueError, "same exact"):
            audit(*source(anchor_coordinates={"left": "1/2", "right": "0.5"}))
        with self.assertRaisesRegex(ValueError, "declared anchor"):
            audit(*source(anchor_coordinates={"left": 1, "right": 2}))
        with self.assertRaisesRegex(ValueError, "cannot span"):
            audit(*source([("a", "w1", "left", 0), ("b", "w1", "right", 1)]))
        with self.assertRaisesRegex(ValueError, "TRAIN_ONLY"):
            audit(*source(split="HELD"))

    def test_exact_counts_and_hand_weighted_mix(self):
        rng = random.Random(411)
        for _ in range(350):
            rows = [(f"c{i}", f"w{i}", ("left", "right")[i % 2], rng.randrange(3))
                    for i in range(rng.randrange(4, 14))]
            shrink = F(rng.randrange(11), 10)
            fit = audit(*source(rows, shrinkage_to_pooled=str(shrink),
                                anchor_coordinates={"left": 9, "right": -2},
                                max_anchor_gap=None))["fit_artifact"]
            self.assertIsNone(fit["max_anchor_gap"])
            for output, group in zip(fit["anchors"], ("right", "left")):
                local = [k for _, _, r, k in rows if r == group]
                actual = list(map(F, output["pmf"]))
                want = [
                    shrink * F(sum(k == j for _, _, _, k in rows), len(rows)) +
                    (1-shrink) * F(local.count(j), len(local))
                    for j in range(3)
                ]
                self.assertEqual(sum(actual), 1)
                self.assertTrue(all(abs(a-b) <= F(3,10**15) for a, b in zip(actual, want)))

    def test_real_cli_and_hash(self):
        raw, pin = source()
        with TemporaryDirectory() as d:
            f = Path(d) / "r.json"
            f.write_bytes(raw)
            args = [sys.executable, str(FILE), str(f), "--expected-sha256", pin]
            ok = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout), audit(raw, pin))
            f.write_bytes(raw+b" ")
            bad = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("SHA-256", bad.stderr)


if __name__ == "__main__":
    unittest.main()
