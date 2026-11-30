import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_bipolar_sweeps.py"


def run_case(traces, *args, local=True):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "geometry.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows([
                ("trace_id", "time_s", "voltage_V"),
                *((identity, t, v) for identity, rows in traces.items() for t, v in rows),
            ])
        return subprocess.run([
            sys.executable, str(TOOL), str(path),
            *(["--confirmed-four-local-segment-clocks"] if local else []), *args,
        ], capture_output=True, text=True, check=False)


STANDARD = [(0, 0), (1, 1), (0, 1), (1, 0), (0, 0), (1, -1), (0, -1), (1, 0)]
FIELD = "declared_local_voltage_slew_support"
BY_LEG = "within_segment_absolute_voltage_slew_counts_by_leg"


class BipolarSweepSlew(unittest.TestCase):
    def test_identifies_joint_violation_when_marginal_clock_and_voltage_bands_pass(self):
        points = [
            (0, 0), (1, 1), (3, 2), (4, 4), (6, 8),
            (0, 8), (1, 0), (0, 0), (1, -2), (0, -2), (2, 0),
        ]
        traces = {"private": points, "unresolved": [(0, 0), (1, 1)]}
        run = run_case(traces,
                       "--local-cadence", "1", "1", "2",
                       "--local-voltage-step-v", "1", "1", "4",
                       "--local-voltage-slew", "1", "1", "1",
                       "--local-voltage-slew", "3", "2", "3",
                       "--local-voltage-slew", "4", "1", "1")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report["declared_local_cadence_support"]["within_segment_gap_counts_by_leg"],
                         {"1": {"within": 4}})
        self.assertEqual(report["declared_local_voltage_step_support"]["within_segment_voltage_step_counts_by_leg"],
                         {"1": {"within": 4}})
        self.assertEqual(report[FIELD], {
            "traces_with_usable_local_geometry": 1,
            "traces_without_usable_local_geometry": 1,
            BY_LEG: {"1": {"below": 1, "within": 1, "above": 2}, "3": {"within": 1}, "4": {"within": 1}},
            "intersegment_slew_verified": False, "physical_time_unit_verified": False,
        })
        for identity in traces:
            self.assertNotIn(f'"{identity}"', run.stdout)

    def test_exact_closed_bands_see_30th_decimal_around_noninteger_ratio(self):
        def trace(apex):
            return [(0, 0), (2, apex), (0, apex), (1, 0), *STANDARD[4:]]

        traces = {
            "low": trace("0.999999999999999999999999999999"),
            "exact": trace("1.000000000000000000000000000000"),
            "high": trace("1.000000000000000000000000000001"),
        }
        run = run_case(traces, "--local-voltage-slew", "1", "0.5", "+0.500")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(report.pop(FIELD)[BY_LEG], {"1": {"below": 1, "within": 1, "above": 1}})
        self.assertEqual(report, json.loads(run_case(traces).stdout))

    def test_declared_legs_report_empty_support_for_unresolved_geometry(self):
        run = run_case({"short": [(0, 0), (1, 1)]}, "--local-voltage-slew", "2", "1", "2")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)[FIELD]
        self.assertEqual(report[BY_LEG], {"2": {}})
        self.assertEqual(report["traces_with_usable_local_geometry"], 0)
        self.assertEqual(report["traces_without_usable_local_geometry"], 1)

    def test_rejects_ambiguous_or_nonnumeric_declarations_and_unconfirmed_clocks(self):
        cases = [
            (False, ("1", "1", "1"), "requires confirmed local clocks"),
            (True, ("5", "1", "1"), "requires leg"),
            (True, ("1", "0", "1"), "must be positive and ordered"),
            (True, ("1", "2", "1"), "must be positive and ordered"),
            (True, ("1", "1e-1", "1"), "exact fixed-point"),
            (True, ("1", "1", "2", "--local-voltage-slew", "1", "1", "3"), "duplicate voltage slew"),
        ]
        for local, spec, message in cases:
            with self.subTest(spec=spec, local=local):
                run = run_case({"case": STANDARD}, "--local-voltage-slew", *spec, local=local)
                self.assertEqual(run.returncode, 2)
                self.assertFalse(run.stdout)
                self.assertIn(message, run.stderr)
