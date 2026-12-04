from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_curve_reference_resolution import audit


def payload(observed, candidate, baseline, levels, cap="1", direction="INCREASING"):
    return {"branch": {"observed": observed, "candidate": candidate, "baseline": baseline,
                       "max_gap_v": cap, "direction": direction}, "ladders": levels}


class CurveReferenceResolutionTests(unittest.TestCase):
    def test_lost_transition_reverses_exact_full_domain_rank(self):
        a = [["0.900", 0], ["1.000", "0.000100"]]
        b = [["0.900", 0], ["0.945", 0], ["0.955", "0.000100"], ["1.000", "0.000100"]]
        data = payload(b, a, b, [[0, 3]], "0.100")
        full, coarse = audit(data)["levels"]
        self.assertEqual(full["common_intervals_v"], [["9/10", "1"]])
        for rung, expected in ((full, (Fraction(45, 2), 0)), (coarse, (0, Fraction(45, 2)))):
            self.assertEqual(rung["common_fraction_of_reference"], "1")
            self.assertEqual(tuple(Fraction(rung[k]) * 10**6 for k in
                                   ("candidate_mae_a", "baseline_mae_a")), expected)
        self.assertEqual(coarse["comparison_to_full"], "SAME_SUPPORT_RANK_FLIP")
        self.assertEqual(coarse["comparison_to_previous"], "SAME_SUPPORT_RANK_FLIP")
        for key in ("observed", "candidate", "baseline"):
            data["branch"][key] = data["branch"][key][::-1]
        data["branch"]["direction"] = "DECREASING"
        self.assertEqual(audit(data)["levels"], [full, coarse])

    def test_mask_cannot_be_crossed_or_silently_removed(self):
        observed = [[0,0],[1,0],[2,0],[3,None],[4,1],[5,1],[6,1]]
        a = [[i,0] for i in range(7)]
        b = [[i,1] for i in range(7)]
        good = payload(observed, a, b, [[0,2,3,4,6]], "2")
        full, coarse = audit(good)["levels"]
        self.assertEqual(coarse["common_intervals_v"], [["0","2"],["4","6"]])
        self.assertEqual(full["common_intervals_v"], coarse["common_intervals_v"])
        self.assertEqual(coarse["comparison_to_full"], "SAME_SUPPORT_RANK_STABLE")
        bad = deepcopy(good)
        bad["ladders"] = [[0,6]]
        with self.assertRaisesRegex(ValueError, "mask"):
            audit(bad)

    def test_gap_loss_makes_sign_unattributable(self):
        observed = [[0,0],[1,0],[2,1],[3,1],[4,1]]
        a = [[i,0] for i in range(5)]
        b = [[i,1] for i in range(5)]
        r = audit(payload(observed, a, b, [[0,1,4],[0,4]], "2"))["levels"]
        self.assertLess(Fraction(r[0]["delta_mae_a"]) * Fraction(r[1]["delta_mae_a"]), 0)
        self.assertEqual(r[1]["common_intervals_v"], [["0", "1"]])
        self.assertEqual(r[1]["comparison_to_full"], "SUPPORT_CHANGED")
        self.assertEqual(r[2]["comparison_to_previous"], "SUPPORT_CHANGED")
        self.assertIsNone(r[2]["delta_mae_a"])

    def test_readding_a_knot_or_omitting_an_endpoint_fails(self):
        rows = [[i,0] for i in range(7)]
        for levels in ([[0,1,3,6],[0,2,6]], [[0,1,5]], [[0,1,2,3,4,5,6]], [[False,6]]):
            with self.subTest(levels=levels):
                with self.assertRaises(ValueError):
                    audit(payload(rows, rows, rows, levels))

    def test_cli_requires_exact_external_pin(self):
        data = payload([[0,0],[1,1],[2,0]], [[0,0],[2,0]], [[0,1],[2,1]], [[0,2]], "2")
        raw = json.dumps(data).encode()
        with TemporaryDirectory() as td:
            source = Path(td, "sample.json")
            source.write_bytes(raw)
            script = Path(__file__).resolve().parents[1] / "tools/audit_curve_reference_resolution.py"
            cmd = [sys.executable, str(script), str(source), "--expected-sha256"]
            digest = hashlib.sha256(raw).hexdigest()
            result = subprocess.run(cmd+[digest], capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["input_sha256"], digest)
            denied = subprocess.run(cmd+["a"*64], capture_output=True)
            self.assertEqual(denied.returncode, 2)
            self.assertEqual(json.loads(denied.stdout)["status"], "HOLD")
