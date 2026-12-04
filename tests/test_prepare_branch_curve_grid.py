from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.prepare_branch_curve_grid import prepare

TOOL = Path(__file__).resolve().parents[1] / "tools" / "prepare_branch_curve_grid.py"


def fixture():
    plan = {"branches": [
        {"branch": "positive.return", "direction": "DOWN", "max_gap_v": "0.6",
         "voltage_v": ["1.2", "1.1", "1", "0.8", "0.6", "0.5", "0.4", "0.2", "0", "-0.1"]},
        {"branch": "negative.out", "direction": "DOWN", "max_gap_v": "0.5",
         "voltage_v": ["0", "-0.2", "-0.4"]},
        {"branch": "positive.out", "direction": "UP", "max_gap_v": "1",
         "voltage_v": ["0", "1"]},
    ]}
    trace = {"branches": {
        "positive.return": {"voltage_v": ["1.1", "0.8", "0.6", "0.4", "0"],
                            "current_a": ["-1", "-2", None, "-1", "1"]},
        "negative.out": {"voltage_v": ["0", "-1"], "current_a": ["0", "-5"]},
        "positive.out": None,
    }}
    return plan, trace


class GridPrep(TestCase):
    def test_fixed_signed_branch_order_and_explicit_masks(self):
        plan, trace = fixture()
        a, b, c = prepare(plan, trace)["branches"]
        self.assertEqual(a["current_a_exact"],
                         [None, "-1", "-4/3", "-2", None, None, "-1", "0", "1", None])
        self.assertEqual(a["observed_mask"], [False, True, True, True, False, False, True, True, True, False])
        self.assertEqual([x["status"] for x in a["evidence"]],
                         ["OUTSIDE_SUPPORT", "OBSERVED_NODE", "INTERPOLATED", "OBSERVED_NODE",
                          "MISSING_NODE", "MISSING_BRACKET", "OBSERVED_NODE", "INTERPOLATED",
                          "OBSERVED_NODE", "OUTSIDE_SUPPORT"])
        self.assertEqual(a["evidence"][2],
                         {"status": "INTERPOLATED", "source_indices": [0, 1], "voltage_gap_v": "3/10"})
        self.assertEqual(a["raw_node_count"], 5)
        self.assertEqual(a["raw_observed_nodes"], 4)
        self.assertEqual(b["current_a_exact"], ["0", None, None])
        self.assertEqual(b["counts"], {"OBSERVED_NODE": 1, "VOLTAGE_GAP_EXCEEDS_CAP": 2})
        self.assertEqual(c["evidence"][0]["status"], "ABSENT_BRANCH")

    def test_strict_direction_duplicates_and_shape(self):
        plan, trace = fixture()
        for values in (["1", "1.0"], ["0", "1"], ["1", "0", "0.5"]):
            bad = deepcopy(trace)
            bad["branches"]["negative.out"] = {"voltage_v": values, "current_a": values}
            with self.assertRaisesRegex(ValueError, "voltage order"):
                prepare(plan, bad)
        trace["branches"].pop("positive.out")
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare(plan, trace)
        plan["branches"][0]["direction"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "direction"):
            prepare(plan, fixture()[1])

    def test_distinct_branch_at_same_voltage_never_pooled(self):
        p, t = fixture()
        t["branches"]["positive.out"] = {"voltage_v": ["0", "1"], "current_a": ["2", "3"]}
        rows = prepare(p, t)["branches"]
        self.assertEqual(rows[0]["current_a_exact"][8], "1")
        self.assertEqual(rows[1]["current_a_exact"][0], "0")
        self.assertEqual(rows[2]["current_a_exact"][0], "2")

    def test_linear_exact_for_both_scan_directions(self):
        for sign, direction in [(1, "UP"), (-1, "DOWN")]:
            for slope in range(-5, 6):
                for intercept in range(-4, 5):
                    v = [str(sign * k) for k in range(-4, 5)]
                    x = [str(sign * k) for k in [-4, -1, 3, 4]]
                    p = {"branches": [{"branch": "B", "direction": direction, "voltage_v": v,
                                       "max_gap_v": "4"}]}
                    t = {"branches": {"B": {"voltage_v": x,
                                            "current_a": [str(slope * int(k) + intercept) for k in x]}}}
                    result = prepare(p, t)["branches"][0]["current_a_exact"]
                    self.assertEqual([Fraction(y) for y in result], [slope * int(k) + intercept for k in v])

    def test_pinned_cli(self):
        with TemporaryDirectory() as directory:
            plan, trace = [Path(directory) / x for x in ["plan.json", "trace.json"]]
            for path, document in zip([plan, trace], fixture(), strict=True):
                path.write_text(json.dumps(document), encoding="utf-8")
            cmd = [sys.executable, str(TOOL), str(plan), str(trace),
                   "--expected-plan-sha256", sha256(plan.read_bytes()).hexdigest(),
                   "--expected-trace-sha256", sha256(trace.read_bytes()).hexdigest()]
            first = run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(first.stdout)["status"], "PASS")
            trace.write_bytes(trace.read_bytes() + b" ")
            second = run(cmd, capture_output=True, text=True)
            self.assertEqual(second.returncode, 2)
            self.assertIn("SHA-256", json.loads(second.stdout)["reason"])
