from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_coherent_layout_paired_mae import audit


def fixture(aa, bb, owners=("d", "e"), yy=None):
    rows = [{"owner": owner, "anchor": str(i)} for i, owner in enumerate(owners)]
    ids = [f"l{i}" for i in range(len(aa))]
    truth = [dict(k, actual=y) for k, y in zip(rows, yy or (0,) * len(rows))]
    layouts = [{"layout_id": ident,
                "predictions": [dict(k, a=a, b=b) for k, a, b in zip(rows, av, bv)]}
               for ident, av, bv in zip(ids, aa, bb)]
    return {"layouts": ids, "anchors": rows}, {"truth": truth, "layouts": layouts}


class LayoutPairedTest(unittest.TestCase):
    def test_no_coherence_breaking(self):
        p, r = fixture([[0, 2], [2, 0]], [["1.5", "1.5"]] * 2)
        out = audit(p, r)
        self.assertEqual(out["status"], "A_STRICTLY_BETTER_IN_EVERY_LAYOUT")
        self.assertEqual(out["mae_a_minus_b"], ["-1/2", "-1/2"])
        self.assertEqual(out["max_layouts"], ["l0", "l1"])
        self.assertEqual(out["min_layouts"], ["l0", "l1"])
        r["layouts"].reverse()
        self.assertEqual(audit(p, r), out)

    def test_macro_owner_and_strict_tie(self):
        p, r = fixture([[0, 2, 2], [0, 4, 4]], [[2, 2, 2]] * 2, ("d", "e", "e"))
        out = audit(p, r)
        self.assertEqual(out["mae_a_minus_b"], ["-1", "0"])
        self.assertEqual(out["min_layouts"], ["l0"])
        self.assertEqual(out["max_layouts"], ["l1"])
        self.assertEqual(out["status"], "NO_STRICT_ORDER_ACROSS_LAYOUTS")

    def test_missing_layout_unknown_owner_impostor_duplicate(self):
        p, r = fixture([[0, 2], [2, 0]], [[1, 1]] * 2)
        r["layouts"].pop()
        out = audit(p, r)
        self.assertIsNone(out["mae_a_minus_b"])
        self.assertEqual(out["missing_layouts"], ["l1"])
        self.assertIn("l0", out["scores"])
        r["layouts"][0]["predictions"][1]["owner"] = "z"
        self.assertEqual(audit(p, r)["layout_issues"]["l0"]["missing"], [("e", "1")])
        r["layouts"][0]["predictions"][0]["b"] = None
        self.assertEqual(audit(p, r)["layout_issues"]["l0"]["unknown"], [("d", "0")])
        r["layouts"].append(r["layouts"][0])
        with self.assertRaises(ValueError):
            audit(p, r)

    def test_truth_is_common_and_missing_truth_blocks(self):
        p, r = fixture([[0, 0], [0, 0]], [[0, 0]] * 2)
        r["truth"][1]["actual"] = None
        out = audit(p, r)
        self.assertEqual(out["truth_issues"]["unknown"], [("e", "1")])
        self.assertEqual(out["scores"], {})
        self.assertIsNone(out["mae_a_minus_b"])

    def test_signed_macro_range_small_lattice(self):
        for vals in product(range(-1, 2), repeat=6):
            p, r = fixture([vals[:3], vals[3:]], [[0, 1, -1]] * 2,
                           ("d", "d", "e"), (0, 1, 0))
            scores = []
            for v in (vals[:3], vals[3:]):
                errors = [abs(x - y) - abs(z - y)
                          for x, y, z in zip(v, (0, 1, 0), (0, 1, -1))]
                scores.append(Fraction(errors[0] + errors[1], 4) + Fraction(errors[2], 2))
            self.assertEqual(audit(p, r)["mae_a_minus_b"], [str(min(scores)), str(max(scores))])

    def test_pinned_cli(self):
        p, r = fixture([[0, 2], [2, 0]], [[1, 1]] * 2)
        with tempfile.TemporaryDirectory() as folder:
            pp, rp = (Path(folder, name) for name in ("p", "r"))
            pp.write_bytes(json.dumps(p).encode())
            rp.write_bytes(json.dumps(r).encode())
            cmd = [sys.executable, "-m", "tools.audit_coherent_layout_paired_mae",
                   str(pp), str(rp), "--expected-plan-sha256", sha256(pp.read_bytes()).hexdigest(),
                   "--expected-receipt-sha256", sha256(rp.read_bytes()).hexdigest()]
            result = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["mae_a_minus_b"], ["0", "0"])
            rp.write_bytes(rp.read_bytes() + b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
