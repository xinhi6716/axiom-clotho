from fractions import Fraction
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.predict_iv_crossing_bracket import decode

TOOL = Path(__file__).resolve().parents[1] / "tools" / "predict_iv_crossing_bracket.py"


def branch(curr, v=None, trigger="at_or_above", threshold="0"):
    return {"threshold": threshold, "trigger": trigger,
            "branches": [{"branch": "shift", "voltage": v or list(map(str, range(len(curr)))),
                          "current": curr}]}


def one(curr, *args):
    return decode(branch(curr, *args))["branches"][0]


class Crossing(TestCase):
    def test_first_local_exact_point_not_later_overshoot(self):
        r = one(["-1e-3", "2e-3", "-1e-3", "5e-3"], ["1", "2", "3", "4"])
        self.assertEqual((r["kind"], r["scan_pair_indices"]), ("INTERIOR_POINT", [0, 1]))
        self.assertEqual(r["interpolated_voltage_point"], "4/3")

    def test_reverse_scan_and_less_than_trigger(self):
        r = one(["1", ["-2", "-1"]], ["2", "1"], "at_or_below")
        self.assertEqual(r["interpolated_voltage_interval"], ["3/2", "5/3"])
        self.assertEqual(r["sample_voltage_scan_order"], ["2", "1"])
        self.assertEqual(r["voltage_scan"], "DESCENDING")

    def test_exact_node_plateau_only_and_uncertainty_after_crossing(self):
        r = one(["-1", "0", ["0", "0"], None, "0"])
        self.assertEqual(r["kind"], "EXACT_THRESHOLD_NODE")
        self.assertEqual(r["interpolated_voltage_point"], "1")
        self.assertEqual(r["guaranteed_equal_threshold_run_scan_indices"], [1, 2])
        self.assertEqual(one(["-1", ["0", "1"]])["kind"], "ENVELOPE")

    def test_prefix_gaps_or_uncertain_hits_prevent_later_inference(self):
        for seq, code, index in [
            (["-1", None, "-1", "2"], "MISSING_PREFIX", 1),
            ([None, "1"], "MISSING_PREFIX", 0),
            (["-1", ["-2", "0"], "1"], "AMBIGUOUS_PREFIX", 1),
            (["-1", None], "MISSING_PREFIX", 1),
        ]:
            with self.subTest(seq=seq):
                r = one(seq)
                self.assertEqual((r["state"], r["reason"], r["first_unresolved_index"]),
                                 ("HOLD", code, index))
                self.assertNotIn("interpolated_voltage_point", r)

    def test_scan_censors_do_not_claim_inferred_endpoints(self):
        first = one(["0", "1"], ["-1", "-2"])
        last = one(["-1", "-3"], ["2", "1"])
        self.assertEqual((first["state"], first["first_hit_voltage"]), ("LEFT_CENSORED_SCAN", "-1"))
        self.assertEqual((last["state"], last["last_nonhit_voltage"]), ("RIGHT_CENSORED_SCAN", "1"))
        self.assertNotIn("interpolated_voltage_interval", last)

    def test_interval_bounds_exact_against_independent_discrete_enumeration(self):
        for a, b, c, d, reverse, trigger in itertools.product(
            range(1, 4), range(3), range(3), range(3), (False, True),
            ("at_or_above", "at_or_below")
        ):
            previous, current = (-a-b, -a), (c, c+d)
            vv = [3, -2] if reverse else [-2, 3]
            values = [Fraction(vv[0]) + Fraction(-x, z-x) * (vv[1]-vv[0])
                      for x in range(previous[0], previous[1]+1)
                      for z in range(current[0], current[1]+1)]
            if trigger == "at_or_below":
                previous = (-previous[1], -previous[0])
                current = (-current[1], -current[0])
            r = one([list(map(str, previous)), list(map(str, current))], list(map(str, vv)), trigger)
            self.assertEqual(list(map(Fraction, r["interpolated_voltage_interval"])),
                             [min(values), max(values)])

    def test_malformed_and_branch_identity(self):
        for p in [branch(["0", "1"], ["1", "1"]), branch(["0", "1", "2"], ["1", "3", "2"]),
                  branch([["2", "-1"], "1"]), branch([1, "1"]), branch(["NaN", "1"])]:
            with self.assertRaises(ValueError):
                decode(p)
        p = branch(["-1", "2"])
        p["branches"].append({**p["branches"][0], "branch": "return"})
        self.assertEqual([r["branch"] for r in decode(p)["branches"]], ["shift", "return"])
        p["branches"].append(p["branches"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            decode(p)

    def test_cli_decodes_and_rejects_duplicate_keys(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "curve.json"
            path.write_text(json.dumps(branch(["-1", "1"])), encoding="utf-8")
            cmd = [sys.executable, str(TOOL), str(path)]
            r = subprocess.run(cmd, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(r.stdout)["branches"][0]["interpolated_voltage_point"], "1/2")
            path.write_text('{"threshold":"0","threshold":"1"}', encoding="utf-8")
            r = subprocess.run(cmd, text=True, capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("duplicate", r.stderr)

class ExactFractionInterchange(TestCase):
    def test_rational_inputs_require_no_decimal_rounding(self):
        report = decode({"threshold": "1/3", "trigger": "at_or_above", "branches": [
            {"branch": "forward", "voltage": ["0", "1/3"], "current": ["0", "2/3"]}]})
        self.assertEqual(report["branches"][0]["interpolated_voltage_point"], "1/6")


class FrozenGap(TestCase):
    def limited(self, curr, v=None, trigger="at_or_above", gap="0.1"):
        return decode({**branch(curr, v, trigger), "max_voltage_gap": gap})

    def test_oversized_first_pair_reports_sample_not_invented_later_crossing(self):
        report = self.limited(["-1", "1", "-1", "1"], ["0", "1", "1.05", "1.1"])
        row = report["branches"][0]
        self.assertEqual(report["max_voltage_gap"], "1/10")
        self.assertEqual(row["state"], "SAMPLED_ONLY")
        self.assertEqual(row["reason"], "MAX_VOLTAGE_GAP_EXCEEDED")
        self.assertEqual(row["first_hit_voltage"], "1")
        self.assertEqual(row["voltage_gap"], "1")
        self.assertEqual(row["scan_pair_indices"], [0, 1])
        self.assertEqual(row["sample_voltage_scan_order"], ["0", "1"])
        self.assertIsNone(row["interpolated_voltage_point"])
        self.assertIsNone(row["interpolated_voltage_interval"])

    def test_exact_limit_admitted_and_descending_pair_retains_sign(self):
        row = self.limited(["1", ["-2", "-1"]], ["-1", "-1.1"], "at_or_below")["branches"][0]
        self.assertEqual(row["interpolated_voltage_interval"], ["-21/20", "-31/30"])
        self.assertEqual(row["state"], "BRACKETED")
        row = self.limited(["1", ["-2", "-1"]], ["-1", "-2"], "at_or_below")["branches"][0]
        self.assertEqual(row["state"], "SAMPLED_ONLY")
        self.assertEqual(row["sample_voltage_scan_order"], ["-1", "-2"])
        self.assertEqual(row["first_hit_voltage"], "-2")

    def test_exact_equality_observed_but_no_first_crossing_certification(self):
        row = self.limited(["-1", "0", ["0", "0"]])["branches"][0]
        self.assertEqual((row["state"], row["kind"]), ("SAMPLED_ONLY", "EXACT_THRESHOLD_NODE"))
        self.assertEqual(row["first_hit_voltage"], "1")
        self.assertEqual(row["guaranteed_equal_threshold_run_scan_indices"], [1, 2])
        self.assertIsNone(row["interpolated_voltage_interval"])
        row = self.limited(["-1", ["0", "1"]])["branches"][0]
        self.assertEqual(row["kind"], "GUARANTEED_TRIGGER_NODE")
        self.assertNotIn("guaranteed_equal_threshold_run_scan_indices", row)

    def test_gap_does_not_change_prefix_and_censoring_semantics(self):
        for seq in (["-1", None, "1"], ["-1", ["-1", "1"], "1"], ["1", "1"], ["-1", "-1"]):
            self.assertEqual(self.limited(seq)["branches"][0], one(seq))

    def test_cli_frozen_payload_and_invalid_cap(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "curves.json"
            cmd = [sys.executable, str(TOOL), str(path)]
            payload = {**branch(["-1", "1"]), "max_voltage_gap": "0.1"}
            path.write_text(json.dumps(payload), encoding="utf-8")
            valid = subprocess.run(cmd, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(valid.stdout)["branches"][0]["state"], "SAMPLED_ONLY")
            for bad in (0.1, None, "0", "-1/2", "nan"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    decode({**payload, "max_voltage_gap": bad})
