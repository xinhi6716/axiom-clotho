import hashlib
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_binary_transition_order_control import audit


def fixture():
    return {"segments": [{"id": "A", "duration": 2, "set": "1/3", "recover": "1/6"},
                         {"id": "B", "duration": 1, "set": "1/2", "recover": "1/2"}],
            "orders": [{"id": "AB", "sequence": ["A", "B"]},
                       {"id": "BA", "sequence": ["B", "A"]}],
            "tail": {"duration": "1/2", "recover": "1/4"}}


class BinaryOrderTest(unittest.TestCase):
    def test_named_hit_and_final_orders_are_different_quantities(self):
        out = audit(fixture())
        a, b = (out["orders"][k] for k in ("AB", "BA"))
        self.assertEqual(out["ever_hit_invariant"], "2/3")
        self.assertEqual((a["reversible_before_tail"], b["reversible_before_tail"]), ("1/2", "7/12"))
        self.assertEqual((a["reversible_at_read"], b["reversible_at_read"]), ("3/8", "7/16"))
        self.assertEqual((a["read_time"], b["read_time"]), ("7/2", "7/2"))
        self.assertEqual([v["first_hit_mass"] for v in a["first_hits"]], ["1/3", "1/3"])
        self.assertEqual([v["first_hit_mass"] for v in b["first_hits"]], ["1/2", "1/6"])
        self.assertEqual([v["end_time"] for v in b["first_hits"]], ["1", "3"])
        self.assertEqual(out["read_order_witness"]["gap"], "1/16")

    def test_repeated_multiset_and_exhaustive_path_oracle(self):
        p = fixture()
        p["tail"] = None
        p["orders"][0]["sequence"] = ["A", "B", "A"]
        p["orders"][1]["sequence"] = ["B", "A", "A"]
        for a, b, c, d in product((F(0), F(1, 2), F(1)), repeat=4):
            for s, (x, y) in zip(p["segments"], ((a,b),(c,d))):
                s.update(set=str(x), recover=str(y))
            report = audit(p)
            trans = {"A": (a,b), "B": (c,d)}
            for row in p["orders"]:
                got = report["orders"][row["id"]]
                paths = []
                for path in product((False, True), repeat=3):
                    w, old = F(1), False
                    for hit, key in zip(path, row["sequence"]):
                        x, y = trans[key]
                        t = 1-y if old else x
                        w *= t if hit else 1-t
                        old = hit
                    paths.append((path,w))
                self.assertEqual(F(got["ever_hit"]), sum(w for path,w in paths if any(path)))
                self.assertEqual(F(got["reversible_at_read"]), sum(w for path,w in paths if path[-1]))

    def test_reject_wrong_roster_negative_time_invalid_prob_and_duplicate(self):
        seqs = (["A", "C"], ["A", "B", "B"], ["A","B"])
        for seq in seqs:
            p = fixture()
            p["orders"][1]["sequence"] = seq
            with self.assertRaises(ValueError):
                audit(p)
        for k, v in (("duration", 0), ("set", "3/2"), ("recover", "-1/8"), ("id", "B")):
            p = fixture()
            p["segments"][0][k] = v
            with self.assertRaises(ValueError):
                audit(p)
        p = fixture()
        p["tail"]["set"] = 0
        with self.assertRaises(ValueError):
            audit(p)

    def test_tail_can_erase_endpoint_witness_not_first_hit(self):
        p = fixture()
        p["tail"]["recover"] = 1
        out = audit(p)
        self.assertIsNone(out["read_order_witness"])
        self.assertEqual(out["ever_hit_invariant"], "2/3")

    def test_pinned_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "plan.json")
            raw = json.dumps(fixture()).encode()
            p.write_bytes(raw)
            cmd = [sys.executable, "-m", "tools.audit_binary_transition_order_control", str(p),
                   "--expected-plan-sha256", hashlib.sha256(raw).hexdigest()]
            self.assertEqual(json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout)
                             ["ever_hit_invariant"], "2/3")
            p.write_bytes(raw + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
