import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "preflight_rram_bipolar_sweeps.py"


def check(rows, header=("trace_id", "time_s", "voltage_V"), *, local=False, extra=()):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "geometry.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows((header, *rows))
        return subprocess.run([sys.executable, str(TOOL), str(path),
                               *(["--confirmed-four-local-segment-clocks"] if local else []), *extra],
                              text=True, capture_output=True, check=False)


class BipolarSweepPreflight(unittest.TestCase):
    def test_frozen_trace_roster_counts_omitted_unexpected_and_invalid_traces(self):
        good = (0, 1, 0, -1, 0)
        rows = [(identity, tick, bias)
                for identity, points in (("traceA", good), ("traceB", (0, 1, 0)),
                                         ("traceUnexpected", good))
                for tick, bias in enumerate(points)]
        self.assertEqual(check(rows).returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.csv"
            plan.write_text("trace_id\ntraceMissing\ntraceB\ntraceA\n", encoding="utf-8")
            options = ("--expected-trace-roster", str(plan))
            run = check(rows, extra=options)
            self.assertEqual(run.returncode, 1, run.stderr)
            report = json.loads(run.stdout)
            self.assertEqual(report["expected_trace_roster_support"], {
                "expected_traces": 3,
                "missing_expected_traces": 1,
                "unexpected_observed_traces": 1,
                "present_expected_unrecognized_traces": 1,
                "recognized_expected_traces": 1,
                "all_and_only_expected_traces_recognized": False,
            })
            self.assertNotIn("traceMissing", run.stdout)
            self.assertNotIn("traceUnexpected", run.stdout)

            run = check([], extra=options)
            self.assertEqual(run.returncode, 1, run.stderr)
            report = json.loads(run.stdout)["expected_trace_roster_support"]
            self.assertEqual((report["expected_traces"], report["missing_expected_traces"]), (3, 3))
            self.assertEqual(check([]).returncode, 2)

            for plan_text in ("trace_id\n", "trace_id\ntraceA\ntraceA\n",
                              "trace_id,current_A\ntraceA,0.000001\n",
                              "trace_id\n malformed\n"):
                with self.subTest(plan_text=plan_text):
                    plan.write_text(plan_text, encoding="utf-8")
                    run = check(rows, extra=options)
                    self.assertEqual(run.returncode, 2)
                    self.assertFalse(run.stdout)

    def test_frozen_trace_roster_respects_both_geometry_modes_and_legacy_report(self):
        local_points = [(0, 0), (1, 1), (0, 1), (1, 0),
                        (0, 0), (1, -1), (0, -1), (1, 0)]
        global_points = list(enumerate((0, 1, -1, 0)))
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.csv"
            plan.write_text("trace_id\ntraceA\n", encoding="utf-8")
            for local, points in ((False, global_points), (True, local_points)):
                rows = [("traceA", tick, bias) for tick, bias in points]
                run = check(rows, local=local, extra=("--expected-trace-roster", str(plan)))
                self.assertEqual(run.returncode, 0, run.stderr)
                report = json.loads(run.stdout)
                supported = report.pop("expected_trace_roster_support")
                self.assertTrue(supported["all_and_only_expected_traces_recognized"])
                self.assertEqual(supported["recognized_expected_traces"], 1)
                self.assertEqual(report, json.loads(check(rows, local=local).stdout))

    def test_distinguishes_measured_middle_zero_plateau_and_bracket(self):
        experiments = (
            (0, 1, 0, -1, 0),
            (0, 1, 1, 0, 0, -1, -1, 0),
            (0, 1, "0.000000000000000000000000000001", "-0.000000000000000000000000000001", -1, 0),
            (0, 1, "0.2", "0.3", 0, -1, 0),
            (0, 1, 0, 0),
        )
        rows = sorted(
            ((f"private{i}", time, bias) for i, v in enumerate(experiments)
             for time, bias in enumerate(v)), key=lambda row: row[1])
        rows += [("clock", "0", 0), ("clock", "1", 1), ("clock", "1.0", -1), ("clock", "2", 0)]
        rows += [("lo", 0, "0.000000000000000000000000000001"), ("lo", 1, 1), ("lo", 2, -1), ("lo", 3, 0)]
        result = check(rows)
        self.assertEqual(result.returncode, 0, result.stderr)
        r = json.loads(result.stdout)
        self.assertEqual(r["traces_by_geometry"], {
            "bipolar_with_unique_measured_middle_zero": 1,
            "bipolar_with_middle_zero_plateau": 1,
            "bipolar_only_brackets_middle_zero": 1,
            "unresolved_or_extra_voltage_reversal": 1,
            "both_voltage_polarities_not_observed": 1,
            "timestamp_order_not_strict": 1,
            "start_or_end_not_exactly_zero": 1,
        })
        self.assertEqual(r["recognized_bipolar_traces_with_repeated_apex"], 1)
        self.assertEqual(r["recognized_bipolar_traces_with_unique_apices"], 2)
        self.assertNotIn("private", result.stdout)

    def test_refuses_current_column_and_nonfinite_or_signed_negative_time(self):
        for rows, header, diagnostic in (
            ([("a", 0, 0, "outcome")], ("trace_id", "time_s", "voltage_V", "current_A"), "omit all current"),
            ([("a", -1, 0)], ("trace_id", "time_s", "voltage_V"), "cannot be negative"),
            ([("a", 0, "NaN")], ("trace_id", "time_s", "voltage_V"), "exact fixed-point"),
        ):
            result = check(rows, header)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn(diagnostic, result.stderr)

    def test_confirmed_reset_clocks_preserve_separate_boundary_rows(self):
        readings = [(0, 0), (1, 1), (0, 1), (1, 0), (0, 0), (1, -1), (0, -1), (1, 0)]
        rows = [(key, t, v) for t, v in readings for key in ("privateA", "privateB")]
        ordinary = json.loads(check(rows).stdout)
        self.assertEqual(ordinary["traces_by_geometry"], {"timestamp_order_not_strict": 2})
        self.assertNotIn("clock_interpretation", ordinary)
        result = check(rows, local=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["traces_by_geometry"], {"four_local_clock_segments_with_matched_voltage_edges": 2})
        self.assertEqual(report["recognized_bipolar_traces_with_repeated_apex"], 2)
        self.assertIs(report["physical_time_unit_verified"], False)
        self.assertIs(report["intersegment_elapsed_time_verified"], False)
        self.assertNotIn("privateA", result.stdout)

    def test_local_clock_mode_does_not_repair_invalid_resets_or_voltage_edges(self):
        base = [(0, 0), (1, 1), (0, 1), (1, 0), (0, 0), (1, -1), (0, -1), (1, 0)]
        cases = [
            ([(0.1, 0)] + base[1:], "first_local_clock_not_zero"),
            (base[:2] + [(1, 1)] + base[3:], "tied_local_clock_values"),
            (base[:2] + [("0.000000000000000000000000000001", 1)] + base[3:], "clock_rewind_not_to_exact_zero"),
            (base[:6], "expected_exactly_four_local_clock_segments"),
            (base + [(0, 0), (1, 0)], "expected_exactly_four_local_clock_segments"),
            (base[:-1], "insufficient_rows_in_local_clock_segment"),
            (base[:2] + [(0, "1.000000000000000000000000000001")] + base[3:],
             "voltage_mismatch_at_local_clock_reset"),
            (base[:3] + [(1, "0.1"), (0, "0.1")] + base[5:], "missing_exact_zero_at_sweep_endpoint_or_middle"),
            (base[:1] + [("0.5", 0)] + base[1:], "local_segment_voltage_direction_not_strict"),
        ]
        for points, expected in cases:
            with self.subTest(expected=expected):
                r = check([("trace", t, v) for t, v in points], local=True)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(json.loads(r.stdout)["traces_by_geometry"], {expected: 1})
        b = check([("trace", 0, 0, "not opened")],
                  ("trace_id", "time_s", "voltage_V", "current_A"), local=True)
        self.assertEqual(b.returncode, 2)
        self.assertIn("omit all current", b.stderr)

    def test_independent_leg_roster_binds_equal_voltage_boundary_rows_to_original_ordinal(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            geometry, roster = (Path(tmp) / name for name in ("input.csv", "roster.csv"))
            points = [(0, 0), (1, 1), (0, 1), (1, 0), (0, 0), (1, -1), (0, -1), (1, 0)]
            with geometry.open("w", newline="") as stream:
                csv.writer(stream).writerows([("trace_id", "time_s", "voltage_V"),
                                               *(("privateA", *point) for point in points),
                                               ("unresolved", 0, 0)])
            expected = hashlib.sha256(geometry.read_bytes()).hexdigest()
            declarations = [("privateA", i + 1, i // 2 + 1) for i in range(8)] + [("unresolved", 9, 1)]

            def run(rows, *, digest=expected):
                with roster.open("w", newline="") as stream:
                    csv.writer(stream).writerows([("trace_id", "capture_record", "protocol_leg"), *rows])
                result = subprocess.run([sys.executable, str(TOOL), str(geometry),
                                         "--confirmed-four-local-segment-clocks", "--segment-roster", str(roster),
                                         "--expected-geometry-sha256", digest], text=True, capture_output=True)
                return result

            # Giving both adjacent equal-AV boundary rows one leg must not
            # pass just because their AV (and potentially another label) match.
            declarations[2] = ("privateA", 3, 1)
            valid = run(list(reversed(declarations)))
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(valid.stdout)["declared_segment_roster_support_by_record"], {
                "declared_leg_matches_local_geometry": 7,
                "declared_leg_conflicts_with_local_geometry": 1,
                "local_geometry_unresolved": 1,
            })
            self.assertNotIn("privateA", valid.stdout)
            for malformed, message in (
                (declarations[:-1], "must cover every"),
                (declarations + declarations[:1], "duplicate geometry record"),
                ([("unresolved", 1, 1)] + declarations[1:], "does not identify the exact"),
                ([("privateA", 1, 5)] + declarations[1:], "leg 1"),
            ):
                r = run(malformed)
                self.assertEqual(r.returncode, 2)
                self.assertFalse(r.stdout)
                self.assertIn(message, r.stderr)
            geometry.write_bytes(geometry.read_bytes().replace(b"\r\n", b"\n"))
            mismatch = run(declarations)
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("geometry input SHA-256 mismatch", mismatch.stderr)

    def test_declared_cadence_does_not_count_clock_resets_as_gaps(self):
        valid = [(0, 0), (1, 1), ("2.000000000000000000000000000001", 2),
                 ("2.250000000000000000000000000001", 3), (0, 3), (1, 0),
                 (0, 0), (1, -1), (0, -1), (1, 0)]
        rows = [("privateExample", t, v) for t, v in valid] + [("invalid", 0, 0)]
        args = ("--local-cadence", "1", "0.5", "1", "--local-cadence", "2", "1", "1")
        plain = check(rows, local=True)
        r = check(rows, local=True, extra=args)
        self.assertEqual(r.returncode, 0, r.stderr)
        report = json.loads(r.stdout)
        self.assertEqual(report.pop("declared_local_cadence_support"), {
            "traces_with_usable_local_geometry": 1,
            "traces_without_usable_local_geometry": 1,
            "within_segment_gap_counts_by_leg": {"1": {"above": 1, "below": 1, "within": 1},
                                                 "2": {"within": 1}},
            "intersegment_cadence_verified": False,
        })
        self.assertEqual(report, json.loads(plain.stdout))
        self.assertNotIn("privateExample", r.stdout)
        for opts, local, text in (
            (args, False, "requires confirmed local"),
            (args + args[:4], True, "duplicate cadence"),
            (("--local-cadence", "2", "0", "1"), True, "positive and ordered"),
            (("--local-cadence", "5", "1", "1"), True, "leg 1"),
        ):
            bad = check(rows, local=local, extra=opts)
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(bad.stdout)
            self.assertIn(text, bad.stderr)

    def test_geometry_alone_does_not_verify_planned_voltage_apices(self):
        experiments = (
            (0, "0.9", 0, "-1.1", 0),
            (0, "0.899999999999999999999999999999", 0, -1, 0),
            (0, 1, 0, "-1.100000000000000000000000000001", 0),
            (0, 2, 0, -2, 0),
            (0, 2, 0, 0, 0),
        )
        rows = [(f"trace{k}", t, v) for k, pattern in enumerate(experiments)
                for t, v in enumerate(pattern)]
        args = ("--declared-voltage-apex-bands", "0.9", "1.1", "-1.1", "-0.9")
        result = check(rows, extra=args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["declared_voltage_apex_support"], {
            "both_within": 1, "positive_outside": 1, "negative_outside": 1,
            "both_outside": 1, "unresolved_geometry": 1,
        })
        local = [("x", t, v) for t, v in ((0, 0), (1, 1), (0, 1), (1, 0),
                                            (0, 0), (1, -1), (0, -1), (1, 0))]
        self.assertEqual(json.loads(check(local, local=True, extra=args).stdout)
                         ["declared_voltage_apex_support"]["both_within"], 1)
        for invalid in (("0", "1", "-1.1", "-0.9"), ("1.1", "0.9", "-1.1", "-0.9"),
                        ("NaN", "1.1", "-1.1", "-0.9")):
            self.assertEqual(check(rows, extra=(args[0], *invalid)).returncode, 2)

    def test_middle_zero_bracket_does_not_imply_fine_voltage_support(self):
        experiments = (
            (0, 1, "0.05", "-0.05", -1, 0),
            (0, 1, "0.050000000000000000000000000001", "-0.05", -1, 0),
            (0, 1, 0, -1, 0),
            (0, 1, 0, 0, -1, 0),
            (0, 1, 0, 0, 0),
        )
        rows = [(f"x{k}", t, v) for k, pattern in enumerate(experiments) for t, v in enumerate(pattern)]
        got = check(rows, extra=("--maximum-middle-zero-bracket-v", "0.1"))
        self.assertEqual(got.returncode, 0, got.stderr)
        self.assertEqual(json.loads(got.stdout)["declared_middle_zero_bracket_support"], {
            "within_maximum_bracket_span": 1, "above_maximum_bracket_span": 1,
            "unique_measured_middle_zero": 1, "middle_zero_plateau": 1, "unresolved_geometry": 1,
        })
        self.assertEqual(check(rows, extra=("--maximum-middle-zero-bracket-v", "0")).returncode, 2)

    def test_leg_row_counts_detect_redistribution_at_same_total(self):
        good = [(0, 0), (1, .5), (2, 1), (0, 1), (1, 0),
                (0, 0), (1, -1), (0, -1), (1, 0)]
        moved = [(0, 0), (1, 1), (0, 1), (1, .5), (2, 0),
                 (0, 0), (1, -1), (0, -1), (1, 0)]
        rows = [(key, t, v) for key, values in (("a", good), ("b", moved)) for t, v in values]
        rows += [("bad", 0, 0)]
        options = ("--expected-local-leg-rows", "3", "2", "2", "2")
        got = check(rows, local=True, extra=options)
        self.assertEqual(got.returncode, 0, got.stderr)
        self.assertEqual(json.loads(got.stdout)["declared_local_leg_row_support"], {
            "expected_rows_by_leg": [3, 2, 2, 2],
            "all_legs_match": 1, "traces_with_leg_row_mismatch": 1, "unresolved_geometry": 1,
            "too_few_by_leg": [1, 0, 0, 0], "too_many_by_leg": [0, 1, 0, 0],
        })
        self.assertEqual(check(rows, extra=options).returncode, 2)
        self.assertEqual(check(rows, local=True, extra=(options[0], "1", "2", "2", "2")).returncode, 2)

    def test_local_voltage_steps_are_independent_of_clock_cadence(self):
        good = [(0, 0), (1, "0.5"), (2, 1), (0, 1), (1, 0),
                (0, 0), (1, -1), (0, -1), (1, 0)]
        skewed = list(good)
        skewed[1] = (1, "0.500000000000000000000000000001")
        rows = [(name, t, v) for name, trace in (("a", good), ("b", skewed)) for t, v in trace]
        rows += [("unresolved", 0, 0)]
        options = ("--local-voltage-step-v", "1", "0.5", "0.5", "--local-cadence", "1", "1", "1")
        got = check(rows, local=True, extra=options)
        self.assertEqual(got.returncode, 0, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["declared_local_voltage_step_support"], {
            "traces_with_usable_local_geometry": 2, "traces_without_usable_local_geometry": 1,
            "within_segment_voltage_step_counts_by_leg": {"1": {"below": 1, "above": 1, "within": 2}},
        })
        self.assertEqual(report["declared_local_cadence_support"]["within_segment_gap_counts_by_leg"],
                         {"1": {"within": 4}})
        self.assertEqual(check(rows, extra=options[:4]).returncode, 2)
        self.assertEqual(check(rows, local=True, extra=options[:4] * 2).returncode, 2)

    def test_return_voltage_grid_checks_exact_interiors_within_trace_and_polarity(self):
        def build(key, *legs):
            return [(key, time, voltage) for leg in legs for time, voltage in enumerate(leg)]

        rows = build("private_a", (0, "0.25", "0.5", 1), (1, "0.50", "0.4", 0),
                     (0, "-0.5", -1), (-1, "-0.500000000000000000000000000001", 0))
        rows += build("private_b", (0, "0.4", 1), (1, "0.400", 0),
                      (0, -1), (-1, 0))
        rows += build("private_c", (0, "0.7", 1), (1, 0),
                      (0, "-0.3", -1), (-1, "-0.30", 0))
        rows += [("private_bad", 0, 0)]
        option = ("--compare-local-return-voltage-grids",)
        got = check(rows, local=True, extra=option)
        self.assertEqual(got.returncode, 0, got.stderr)
        self.assertNotIn("private", got.stdout)
        report = json.loads(got.stdout)
        support = report.pop("local_return_grid_support")
        self.assertEqual(report, json.loads(check(rows, local=True).stdout))
        self.assertEqual(support, {
            "traces_with_usable_local_geometry": 3,
            "traces_without_usable_local_geometry": 1,
            "by_polarity": {
                "positive": {
                    "shared_interior_voltage_pairs": 2,
                    "outbound_only_interior_voltages": 2,
                    "return_only_interior_voltages": 1,
                    "traces_with_identical_nonempty_interior_grids": 1,
                    "traces_with_partially_shared_interior_grids": 1,
                    "traces_with_no_shared_interior_voltages": 1,
                    "traces_with_both_interior_grids_empty": 0,
                },
                "negative": {
                    "shared_interior_voltage_pairs": 1,
                    "outbound_only_interior_voltages": 1,
                    "return_only_interior_voltages": 1,
                    "traces_with_identical_nonempty_interior_grids": 1,
                    "traces_with_partially_shared_interior_grids": 0,
                    "traces_with_no_shared_interior_voltages": 1,
                    "traces_with_both_interior_grids_empty": 1,
                },
            },
        })
        invalid = check(rows, extra=option)
        self.assertEqual(invalid.returncode, 2)
        self.assertFalse(invalid.stdout)
