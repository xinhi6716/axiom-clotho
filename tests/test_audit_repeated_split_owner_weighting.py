from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_repeated_split_owner_weighting import audit


def fixture(data):
    plan = {"layout": "L", "cells": []}
    receipt = {"layout": "L", "cells": []}
    for fold, owner, anchors in data:
        for i, value in enumerate(anchors):
            key = {"fold": fold, "owner": owner, "anchor": str(i)}
            plan["cells"].append(key)
            receipt["cells"].append({**key, "actual": 0, "a": max(0, value), "b": max(0, -value)})
    return plan, receipt


class RepeatedWeightingTest(unittest.TestCase):
    def test_repeat_frequency_reverses_direction(self):
        p, r = fixture([("f1", "a", [-2]), ("f1", "b", [1]),
                        ("f2", "b", [1]), ("f3", "b", [1])])
        result = audit(p, r)
        self.assertEqual(result["summaries"]["equal_physical_owner"], "-1/2")
        self.assertEqual(result["summaries"]["equal_fold_owner_occurrence"], "1/4")
        self.assertTrue(result["strict_reversal"]["through_repeat_frequency"])
        self.assertFalse(result["strict_reversal"]["through_anchor_count"])

    def test_anchor_count_reverses_without_owner_repeat(self):
        p, r = fixture([("f1", "a", [-2]), ("f1", "b", [1, 1, 1])])
        result = audit(p, r)
        self.assertEqual(result["summaries"]["equal_fold_owner_occurrence"], "-1/2")
        self.assertEqual(result["summaries"]["equal_anchor_row"], "1/4")
        self.assertFalse(result["strict_reversal"]["through_repeat_frequency"])
        self.assertTrue(result["strict_reversal"]["through_anchor_count"])

    def test_exhaustive_weighted_oracle_and_permutation(self):
        for a, b, c, d in product(range(-2, 3), repeat=4):
            p, r = fixture([("f1", "a", [a]), ("f1", "b", [b, c]), ("f2", "b", [d])])
            r["cells"].reverse()
            expected = {"equal_physical_owner": (8*a + 2*b + 2*c + 4*d, 16),
                        "equal_fold_owner_occurrence": (2*a+b+c+2*d, 6),
                        "equal_anchor_row": (a+b+c+d, 4)}
            self.assertEqual(audit(p, r)["summaries"],
                             {k: str(Fraction(*v)) for k, v in expected.items()})

    def test_equal_count_substitution_and_null_do_not_score(self):
        p, r = fixture([("f1", "a", [0]), ("f2", "a", [1])])
        self.assertEqual(audit(p, r)["directions"]["equal_anchor_row"], "B_LOWER")
        r["cells"][0]["owner"] = "b"
        r["cells"][1]["actual"] = None
        answer = audit(p, r)
        self.assertEqual(answer["missing"], [("f1", "a", "0")])
        self.assertEqual(answer["unexpected"], [("f1", "b", "0")])
        self.assertEqual(answer["unavailable"], [("f2", "a", "0")])
        self.assertIsNone(answer["summaries"])
        r["cells"] += r["cells"][:1]
        with self.assertRaises(ValueError):
            audit(p, r)

    def test_pinned_cli(self):
        p, r = fixture([("f1", "a", [0])])
        with TemporaryDirectory() as d:
            pp, rr = (Path(d, name) for name in ("plan", "receipt"))
            for path, payload in ((pp, p), (rr, r)):
                path.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [sys.executable, "-m", "tools.audit_repeated_split_owner_weighting", str(pp), str(rr),
                   "--expected-plan-sha256", sha256(pp.read_bytes()).hexdigest(),
                   "--expected-receipt-sha256", sha256(rr.read_bytes()).hexdigest()]
            out = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(set(json.loads(out.stdout)["directions"].values()), {"TIE"})
            rr.write_bytes(rr.read_bytes() + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
