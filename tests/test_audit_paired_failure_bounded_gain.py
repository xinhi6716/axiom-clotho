"""Exact all-enrolled bounds retain paired failures in their planned weights."""
from fractions import Fraction as F
from hashlib import sha256
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_paired_failure_bounded_gain import audit


def packet(candidate=(0, 10), baseline=(0, 10), delta=None):
    return {"candidate": list(candidate), "baseline": list(baseline),
            "delta": None if delta is None else list(delta)}


def obs(c=None, b=None):
    return {"candidate": c, "baseline": b}


def freezing(design, results):
    p, o = (json.dumps(x).encode() for x in (design, results))
    return p, o, dict(expected_policy_sha256=sha256(p).hexdigest(),
                      expected_outcomes_sha256=sha256(o).hexdigest())


def run(devices, outcomes, margin=0):
    p, o, kw = freezing({"effect_margin": margin, "devices": devices}, outcomes)
    return audit(p, o, **kw)


class PairedFailureBounds(unittest.TestCase):
    def test_equal_device_bounds_and_failed_pair_change_conclusion(self):
        devices = {"small": {"a": packet()}, "large": {s: packet() for s in ("a", "b", "c")}}
        results = {"small": {"a": obs(None, 2)}, "large": {s: obs(2, 5) for s in ("a", "b", "c")}}
        report = run(devices, results)
        self.assertEqual(report["candidate_minus_baseline_loss_bounds"], ["-5/2", "5/2"])
        self.assertEqual(report["devices"]["small"]["delta_mean_bounds"], ["-2", "8"])
        self.assertEqual(report["devices"]["large"]["delta_mean_bounds"], ["-3", "-3"])
        self.assertEqual((report["planned_slots"], report["complete_pair_slots"],
                          report["failed_pair_slots"]), (4, 3, 1))
        self.assertEqual(report["decision"], "NO_CERTIFIED_ADVANTAGE")

    def test_externally_bounded_pairing_can_certify_despite_failures(self):
        plan = {"A": {"z": packet((-5, 5), (-5, 5), ("-3/2", "-1/2"))}}
        report = run(plan, {"A": {"z": obs(None, 0)}}, "1/4")
        row = report["devices"]["A"]["slots"]["z"]
        self.assertEqual(row["missing_arms"], ["candidate"])
        self.assertEqual(row["lower_completion"], {"baseline": "0", "candidate": "-3/2"})
        self.assertEqual(row["upper_completion"], {"baseline": "0", "candidate": "-1/2"})
        self.assertTrue(row["lower_tightened_by_delta"])
        self.assertTrue(row["upper_tightened_by_delta"])
        self.assertEqual(report["decision"], "CANDIDATE_BETTER")
        self.assertEqual(run(plan, {"A": {"z": obs(None, 0)}}, "1/2")["decision"],
                         "NO_CERTIFIED_ADVANTAGE")

    def test_baseline_orientation(self):
        plan = {"A": {"x": packet(), "z": packet()}}
        result = run(plan, {"A": {"x": obs(7, None), "z": obs(9, 1)}}, 1)
        self.assertEqual(result["candidate_minus_baseline_loss_bounds"], ["5/2", "15/2"])
        self.assertEqual(result["decision"], "BASELINE_BETTER")

    def test_integer_support_exhaustive_oracle(self):
        intervals = [(i, j) for i in range(-1, 2) for j in range(i, 2)]
        for a, b, joint in itertools.product(intervals, intervals, [None, *intervals]):
            for ca, cb in itertools.product((None, a[0], a[1]), (None, b[0], b[1])):
                allowed = [(x, y) for x in range(a[0], a[1] + 1)
                           for y in range(b[0], b[1] + 1)
                           if (ca is None or x == ca) and (cb is None or y == cb)
                           and (joint is None or joint[0] <= x - y <= joint[1])]
                plan, out = {"d": {"s": packet(a, b, joint)}}, {"d": {"s": obs(ca, cb)}}
                if not allowed:
                    with self.assertRaisesRegex(ValueError, "empty intersection"):
                        run(plan, out)
                    continue
                report = run(plan, out)
                row = report["devices"]["d"]["slots"]["s"]
                extrema = min(x - y for x, y in allowed), max(x - y for x, y in allowed)
                self.assertEqual(tuple(map(F, row["delta_bounds"])), extrema)
                for lab, want in zip(("lower", "upper"), extrema):
                    witness = row[lab + "_completion"]
                    pair = F(witness["candidate"]), F(witness["baseline"])
                    self.assertIn(pair, allowed)
                    self.assertEqual(pair[0] - pair[1], want)

    def test_reject_invalid_receipt_shapes_or_numeric_fields(self):
        invalid = [
            ({"A": {"x": packet()}}, {"A": {}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs(), "extra": obs()}}, 0),
            ({"A": {"x": packet()}}, {"B": {"x": obs()}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": {"candidate": None}}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs(1.25, 1)}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs("NaN", 1)}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs(True, 1)}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs(-1, 1)}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs()}}, -1),
            ({"A": {"x": packet((2, 1))}}, {"A": {"x": obs()}}, 0),
            ({"A": {"x": packet(delta=(2, 1))}}, {"A": {"x": obs()}}, 0),
            ({"A": {"x": packet()}}, {"A": {"x": obs(0, 0)}}, float("inf")),
            ({"bad id": {"x": packet()}}, {"bad id": {"x": obs()}}, 0),
            ({"A": {}}, {"A": {}}, 0),
        ]
        for plan, outcomes, margin in invalid:
            with self.subTest(plan=plan, outcomes=outcomes, margin=margin), self.assertRaises(ValueError):
                run(plan, outcomes, margin)

    def test_reject_duplicate_key_and_changed_receipt(self):
        p, o, kw = freezing({"effect_margin": 0, "devices": {"A": {"x": packet()}}},
                            {"A": {"x": obs()}})
        for i in ("policy", "outcomes"):
            with self.assertRaisesRegex(ValueError, "external SHA-256"):
                audit(p + (b" " if i == "policy" else b""),
                      o + (b" " if i == "outcomes" else b""), **kw)
        dup = b'{"A":{"x":{"candidate":1,"candidate":null,"baseline":1}}}'
        kw["expected_outcomes_sha256"] = sha256(dup).hexdigest()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(p, dup, **kw)

    def test_cli(self):
        p, o, kw = freezing({"effect_margin": 0, "devices": {"A": {"x": packet()}}},
                            {"A": {"x": obs(2, 5)}})
        with tempfile.TemporaryDirectory() as root:
            pp, op = Path(root) / "policy.json", Path(root) / "out.json"
            pp.write_bytes(p)
            op.write_bytes(o)
            command = [sys.executable, "tools/audit_paired_failure_bounded_gain.py",
                       str(pp), str(op), "--expected-policy-sha256", kw["expected_policy_sha256"],
                       "--expected-outcomes-sha256", kw["expected_outcomes_sha256"]]
            proc = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(proc.stdout)["decision"], "CANDIDATE_BETTER")
            op.write_bytes(o + b" ")
            rejected = subprocess.run(command, check=False, capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 2)
            self.assertEqual(rejected.stdout, "")
            self.assertIn("external SHA-256", rejected.stderr)
