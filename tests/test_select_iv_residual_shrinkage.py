from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.select_iv_residual_shrinkage import select


def case():
    # Equal hierarchy, not pooled knots: left group has 2 devices, d0 has 2
    # branches and 3 knots, d1 has one. Right group has one device and knot.
    layout = [("d0", "left", "up", 0), ("d0", "left", "up", 1),
              ("d0", "left", "down", 1), ("d1", "left", "up", 1),
              ("d2", "right", "up", 1)]
    knots = [dict(device_id=d, branch_id=b, voltage_v=v) for d, _, b, v in layout]
    plan = {"lambdas": [0, .25, .5, 1], "min_macro_improvement": .1,
            "max_group_harm": .25, "min_groups": 2,
            "outer_train_roster": [dict(device_id=f"d{i}", process_id=p)
                                  for i, p in enumerate(["left", "left", "right"])],
            "outer_held_device_ids": ["real_held"], "knots": knots}
    rows = [dict(k, baseline_asinh=b, truth_asinh=0, residual_asinh=r, gate=True)
            for k, b, r in zip(knots, [0, 4, 2, 2, 0], [-0.0, -4, -2, -2, 1])]
    return plan, rows


class ResidualSelectionTest(unittest.TestCase):
    def test_hand_macro_and_harm_limit(self):
        p, r = case()
        out = select(p, r)
        self.assertEqual(out["lambda"], .25)
        self.assertEqual(out["status"], "CORRECTION_SELECTED")
        self.assertEqual(out["coverage"]["paired_knots"], 5)
        by = {item["lambda"]: item for item in out["candidates"]}
        # Baseline left group: d0 = ((0+4)/2 + 2)/2 = 2; d1 = 2.
        # Right group = 0. Overall = 1. For lambda=.25, left 1.5
        # and right .25 -> 0.875. Lambda=1 gives a better mean but
        # a worse right group and therefore is ineligible.
        self.assertEqual(by[0]["macro_asinh_mae"], 1)
        self.assertEqual(by[.25]["macro_asinh_mae"], .875)
        self.assertEqual(by[.25]["group_harm"], {"left": -.5, "right": .25})
        self.assertEqual(by[1]["macro_asinh_mae"], .5)
        self.assertFalse(by[1]["qualifies"])

    def test_max_group_harm_rule_avoids_naive_winner(self):
        p, r = case()
        p["max_group_harm"] = 0
        out = select(p, r)
        self.assertEqual(out["status"], "BASELINE_ONLY_NO_QUALIFIED_GAIN")
        self.assertEqual(out["lambda"], 0)

    def test_tie_break_exact_smallest_weight(self):
        p, r = case()
        p["lambdas"] = [0, .5, 1]
        for item in r:
            item.update(baseline_asinh=3, residual_asinh=-4)
        self.assertEqual(select(p, r)["lambda"], .5)

    def test_minimum_improvement_and_no_flat_gain(self):
        p, r = case()
        p["min_macro_improvement"] = .13
        self.assertEqual(select(p, r)["lambda"], 0)
        p["min_macro_improvement"] = 0
        for row in r:
            row["residual_asinh"] = 0
        self.assertEqual(select(p, r)["status"], "BASELINE_ONLY_NO_QUALIFIED_GAIN")

    def test_no_conditioning_on_dropped_hard_rows(self):
        p, r = case()
        o = select(p, r[:-1])
        self.assertEqual(o["status"], "BASELINE_ONLY_INCOMPLETE_SUPPORT")
        self.assertEqual(o["lambda"], 0)
        self.assertEqual(o["candidates"], [])
        self.assertEqual(o["coverage"]["paired_knots"], 4)

    def test_explicit_gate_off_rolls_back_without_dropping_truth(self):
        p, r = case()
        r[-1].update(gate=False, residual_asinh=None)
        # Right group's single observation remains, but selection cannot
        # generalize from one gate-enabled group.
        o = select(p, r)
        self.assertEqual(o["status"], "BASELINE_ONLY_INSUFFICIENT_ENABLED_GROUPS")
        self.assertEqual(o["coverage"]["paired_knots"], 5)
        self.assertEqual(o["coverage"]["enabled_groups"], 1)
        # Disable only one left knot; stay paired and select normally.
        p, r = case()
        r[1].update(gate=False, residual_asinh=None)
        p["min_macro_improvement"] = 0
        o = select(p, r)
        self.assertEqual(o["coverage"]["paired_knots"], 5)
        self.assertEqual(o["coverage"]["enabled_groups"], 2)
        self.assertEqual(o["candidates"][1]["macro_asinh_mae"], .9375)

    def test_insufficient_group_count(self):
        p, r = case()
        p["min_groups"] = 3
        self.assertEqual(select(p, r)["status"], "BASELINE_ONLY_INSUFFICIENT_GROUPS")

    def test_group_equal_not_device_equal_and_order_independent(self):
        p, r = case()
        p["knots"].reverse()
        p["outer_train_roster"].reverse()
        self.assertEqual(select(p, r), select(p, r[::-1]))
        self.assertNotEqual(select(p, r)["candidates"][0]["macro_asinh_mae"], (2+2+0)/3)

    def test_reject_outer_held_target_and_duplicate_provenance(self):
        p, r = case()
        with self.assertRaisesRegex(ValueError, "off-roster"):
            select(p, [*r, {**r[0], "device_id": "real_held"}])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select(p, [*r, r[0]])
        for bad in ("d0", "real_held"):
            q = {**p, "outer_held_device_ids": ["real_held", bad]}
            with self.assertRaisesRegex(ValueError, "outer-held"):
                select(q, r)
        with self.assertRaisesRegex(ValueError, "device must have"):
            select({**p, "knots": p["knots"][:-1]}, r[:-1])

    def test_reject_nonfinite_alias_and_ambiguous_gate(self):
        p, r = case()
        for changes in [
            {"voltage_v": float("inf")}, {"baseline_asinh": float("nan")}, {"gate": 1},
            {"gate": False}, {"residual_asinh": None}, {"outer_held_label": 3},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                select(p, [{**r[0], **changes}, *r[1:]])
        for weights in [[.5], [0, 0], [0, 1, .5], [0, 1.01], [False, .5]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                select({**p, "lambdas": weights}, r)

    def test_cli_exact_bytes_and_reject_duplicate_json_keys(self):
        p, r = case()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path_p, path_r = root/"plan.json", root/"rows.json"
            path_p.write_text(json.dumps(p), encoding="utf-8")
            path_r.write_text(json.dumps(r), encoding="utf-8")
            def run(row_hash):
                return subprocess.run(
                    [sys.executable, "-m", "tools.select_iv_residual_shrinkage",
                     "--plan", str(path_p), "--plan-sha256", sha256(path_p.read_bytes()).hexdigest(),
                     "--rows", str(path_r), "--rows-sha256", row_hash],
                    capture_output=True, check=False)
            expected = sha256(path_r.read_bytes()).hexdigest()
            out = run(expected)
            self.assertEqual(out.returncode, 0)
            self.assertEqual(json.loads(out.stdout)["rows_sha256"], expected)
            self.assertEqual(json.loads(out.stdout)["lambda"], .25)
            path_r.write_bytes(b'[{"gate":true,"gate":false}]')
            self.assertEqual(run(expected).returncode, 2)
            self.assertEqual(run(sha256(path_r.read_bytes()).hexdigest()).returncode, 2)


if __name__ == "__main__":
    unittest.main()
