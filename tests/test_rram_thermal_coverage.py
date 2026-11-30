from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ThermalCoverageTest(unittest.TestCase):
    def run_audit(self, plan, monitor, *extra, source=False, clock=False):
        with tempfile.TemporaryDirectory() as tmp:
            plan_path, monitor_path = (Path(tmp) / name for name in ("plan.csv", "monitor.csv"))
            suffix = ",monitor_id" if source else ""
            if clock:
                suffix += ",clock_id,clock_epoch"
                extra += ("--require-monitor-timebase",)
            plan_path.write_text("episode,start_s,end_s,min_c,max_c" + suffix + "\n" + plan)
            monitor_path.write_text("episode,start_s,end_s,observed_min_c,observed_max_c" + suffix + "\n" + monitor)
            if source:
                extra += ("--require-monitor-identity",)
            return subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1] /
                 "tools/preflight_rram_thermal_coverage.py"), "--plan", str(plan_path),
                 "--monitor", str(monitor_path), *extra], capture_output=True, text=True,
            )

    def test_planned_denominator_and_joint_defects(self):
        got = self.run_audit(
            "".join(f"{name},0,1,20,24\n" for name in "ABCDE"),
            "A,0.5,1,21,24\nA,0,0.5,20,23\nB,0,0.5,20,23\n"
            "B,0.500000000000000000000000000001,1,21,23\n"
            "C,0,1,19,23\nD,0,0.5,21,25\n",
        )
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout), {
            "planned_episodes": 5,
            "by_monitor_status": {"complete_in_band": 1, "unobserved_gap": 2,
                                  "out_of_band": 1, "gap_and_out_of_band": 1},
        })

    def test_gap_durations_are_exact_and_cannot_be_filled_by_a_wrong_timebase(self):
        fixed = "m1,daq,epoch0"
        plan = "".join(f"{name},0,1,20,24,{fixed}\n" for name in "ABC")
        monitor = (
            f"A,0.500000000000000000000000000001,1,21,23,{fixed}\n"
            f"A,0,0.5,21,23,{fixed}\n"
            f"B,0.4,0.5,12,15,{fixed}\n"
            "B,0.5,1,21,23,m1,daq,epoch1\n"
            "B,0,0.4,21,23,wrong,daq,epoch0\n"
        )
        old = self.run_audit(plan, monitor, source=True, clock=True)
        got = self.run_audit(plan, monitor, "--diagnose-gap-duration", source=True, clock=True)
        self.assertEqual((old.returncode, got.returncode), (1, 1), got.stderr)
        result = json.loads(got.stdout)
        duration = result.pop("monitor_duration_support")
        self.assertEqual(result, json.loads(old.stdout))
        self.assertEqual(duration.pop("unit"), "seconds")
        self.assertEqual(duration.pop("denominator"), "sum_of_planned_episode_durations")
        tiny = Fraction(1, 10**30)
        self.assertEqual({k: Fraction(v["numerator"], v["denominator"]) for k, v in duration.items()},
                         {"planned": 3, "observed": Fraction(11, 10) - tiny,
                          "unobserved": Fraction(19, 10) + tiny,
                          "largest_contiguous_unobserved_within_episode": 1})
        self.assertNotIn(fixed, got.stdout)

    def test_gap_duration_preserves_a_tiny_interval_at_large_clock_readings(self):
        start = "1000000000000000000"
        end = start + ".000000000000000000000000000001"
        plan = f"A,{start},{end},20,24\n"
        got = self.run_audit(plan, plan, "--diagnose-gap-duration")
        self.assertEqual(got.returncode, 0, got.stderr)
        duration = json.loads(got.stdout)["monitor_duration_support"]
        self.assertEqual(duration["observed"], {"numerator": 1, "denominator": 10**30})
        self.assertEqual(duration["unobserved"], {"numerator": 0, "denominator": 1})
        excessive = self.run_audit("A,0,1e200,20,24\n", "", "--diagnose-gap-duration")
        self.assertEqual(excessive.returncode, 2)
        self.assertEqual(excessive.stdout, "")

    def test_complete_and_invalid_boundary_overlap_or_episode(self):
        plan = "A,1,2,20,24\n"
        got = self.run_audit(plan, "A,0,1,2,9\nA,1,2,20,24\n")
        self.assertEqual(got.returncode, 0, got.stderr)
        for monitor in ("A,0,1.5,19,24\n",
                        "A,1,1.5,21,22\nA,1.4,2,21,22\n",
                        "B,1,2,20,24\n",
                        "A,1,2,NaN,24\n"):
            with self.subTest(monitor=monitor):
                got = self.run_audit(plan, monitor)
                self.assertEqual(got.returncode, 2)
                self.assertEqual(got.stdout, "")

    def test_io_error_does_not_echo_input_path(self):
        missing = "sensitive-missing-thermal-example.csv"
        got = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parents[1] /
             "tools/preflight_rram_thermal_coverage.py"), "--plan", missing,
             "--monitor", missing], capture_output=True, text=True,
        )
        self.assertEqual(got.returncode, 2)
        self.assertEqual(got.stdout, "")
        self.assertEqual(got.stderr, "invalid thermal metadata: check input files and declared intervals\n")

    def test_nonzero_sensor_bound_distinguishes_possible_and_definite_excursion(self):
        plan = "".join(f"{name},0,1,20,24\n" for name in "ABCD")
        monitor = "A,0,1,20.1,23.9\nB,0,1,20,23\nC,0,1,19.89,23\nD,0,0.5,20,23\n"
        got = self.run_audit(plan, monitor, "--sensor-error-bound-c", "0.1")
        self.assertEqual(got.returncode, 1, got.stderr)
        counts = json.loads(got.stdout)["by_monitor_status"]
        self.assertEqual(counts["complete_in_band"], 1)
        self.assertEqual(counts["out_of_band"], 1)
        self.assertEqual(counts["uncertain_band"], 1)
        self.assertEqual(counts["gap_and_uncertain_band"], 1)
        tiny = self.run_audit("A,0,1,20,24\n", "A,0,1,20,23\n",
                              "--sensor-error-bound-c", "1e-30")
        self.assertEqual(json.loads(tiny.stdout)["by_monitor_status"]["uncertain_band"], 1)
        self.assertEqual(self.run_audit(plan, monitor, "--sensor-error-bound-c", "-0.1").returncode, 2)

    def test_wrong_chamber_monitor_does_not_fill_a_gap(self):
        plan = "A,0,1,20,24,plannedMonitor\nB,0,1,20,24,plannedMonitor\n"
        monitor = ("A,0,0.5,21,23,plannedMonitor\nA,0.5,1,21,23,otherMonitor\n"
                   "B,0,1,21,23,plannedMonitor\nB,0,1,0,2,otherMonitor\n"
                   "A,1,2,21,23,otherMonitor\n")
        got = self.run_audit(plan, monitor, source=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["by_monitor_status"]["unobserved_gap"], 1)
        self.assertEqual(report["by_monitor_status"]["complete_in_band"], 1)
        self.assertEqual(report["wrong_monitor_intersecting_blocks"], 2)
        self.assertNotIn("otherMonitor", got.stdout)
        self.assertEqual(self.run_audit(plan.replace("plannedMonitor", "unknown"),
                                        monitor, source=True).returncode, 2)

    def test_clock_bound_thermal_coverage_cannot_join_across_resets(self):
        plan = "A,0,1,20,24,m1,daq,epoch0\nB,0,1,20,24,m1,daq,epoch0\n"
        blocks = ("A,0,0.5,21,23,m1,daq,epoch0\n"
                  "A,0.5,1,21,23,m1,daq,epoch1\n"
                  "B,0,1,21,23,m1,daq,epoch0\n"
                  "B,0,1,21,23,other,daq,epoch0\n"
                  "B,0,1,21,23,other,otherClock,epoch0\n"
                  "A,4,5,21,23,m1,daq,epoch1\n")
        # Legacy files have no epoch declaration, so the apparent joint
        # A coverage passes (and B's foreign monitor is only diagnostic).
        strip = lambda v: "".join(line.rsplit(",", 2)[0] + "\n" for line in v.splitlines())
        legacy = self.run_audit(strip(plan), strip(blocks), source=True)
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        got = self.run_audit(plan, blocks, "--diagnose-gap-topology", source=True, clock=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        result = json.loads(got.stdout)
        self.assertEqual(result["by_monitor_status"]["complete_in_band"], 1)
        self.assertEqual(result["by_monitor_status"]["unobserved_gap"], 1)
        self.assertEqual(result["episodes_by_monitor_gap_pattern"], {"no_gap": 1, "trailing": 1})
        self.assertEqual(result["incompatible_timebase_blocks"], 3)
        self.assertEqual(result["wrong_monitor_intersecting_blocks"], 1)
        self.assertNotIn("otherClock", got.stdout)

    def test_clock_bound_thermal_coverage_validates_clock_metadata_and_coverage(self):
        plan = "A,0,1,20,24,m,daq,E\n"
        trace = "A,0,1,21,23,m,daq,E\n"
        good = self.run_audit(plan, trace, "--shared-offset-range-c", "-1", "1",
                              source=True, clock=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(json.loads(good.stdout)["incompatible_timebase_blocks"], 0)
        for invalid_plan, invalid_trace in (
                (plan.replace(",E", ",UNKNOWN"), trace),
                (plan, trace.replace(",daq,", ",wrong clock,")),
                (plan, trace.replace(",E", ",unknown"))):
            with self.subTest(plan=invalid_plan, trace=invalid_trace):
                bad = self.run_audit(invalid_plan, invalid_trace, source=True, clock=True)
                self.assertEqual((bad.returncode, bad.stdout), (2, ""))
        bad = self.run_audit("A,0,1,20,24,daq,E\n", "A,0,1,21,23,daq,E\n", clock=True)
        self.assertEqual((bad.returncode, bad.stdout), (2, ""))

    def test_gap_topology_distinguishes_no_start_from_mid_episode_dropout(self):
        plan = "".join(f"{key},0,1,20,24\n" for key in "ABCDE")
        trace = ("A,0.2,0.8,21,23\nB,0,0.5,21,23\n"
                 "B,0.500000000000000000000000000001,1,21,23\n"
                 "D,0,1,21,23\nE,0,0.5,21,23\n")
        got = self.run_audit(plan, trace, "--diagnose-gap-topology")
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout)["episodes_by_monitor_gap_pattern"], {
            "no_gap": 1, "leading+trailing": 1, "interior": 1,
            "no_intersecting_monitor_blocks": 1, "trailing": 1,
        })

    def test_physical_temperature_support_checks_certified_uncertainty(self):
        plan = "A,0,1,-273.15,24\n"
        exact = "A,0,1,-273.15,20\n"
        self.assertEqual(self.run_audit(plan, exact).returncode, 0)
        impossible_plan = "A,0,1,-275,-274\n"
        self.assertEqual(self.run_audit(impossible_plan, "A,0,1,-275,-274\n").returncode, 2)
        near = "A,0,1,-273.150000000000000000000000000001,20\n"
        for args in ((), ("--sensor-error-bound-c", "0")):
            self.assertEqual(self.run_audit(plan, near, *args).returncode, 2)
        got = self.run_audit(plan, near, "--sensor-error-bound-c", "1e-30")
        self.assertEqual(got.returncode, 0, got.stderr)
        self.assertEqual(json.loads(got.stdout)["by_monitor_status"]["complete_in_band"], 1)
        raised_minimum = plan.replace("-273.15,", "-273.149999999999999999999999999999,")
        got = self.run_audit(raised_minimum, near, "--sensor-error-bound-c", "1e-30")
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout)["by_monitor_status"]["out_of_band"], 1)
        ignored = "A,1,2,-275,-274\n"
        self.assertEqual(self.run_audit(plan, exact + ignored).returncode, 0)

    def test_independent_sensor_error_matches_ordered_physical_extrema_oracle(self):
        from collections import Counter
        from decimal import Decimal
        from itertools import combinations_with_replacement, product

        absolute_zero = Decimal("-273.15")
        def token(tick):
            return str(absolute_zero + Decimal(tick) / 100)

        comparisons = tuple(combinations_with_replacement(range(-3, 5), 2))
        for bound in (0, 1, 2, 4):
            expected = Counter(dict.fromkeys(("complete_in_band", "out_of_band",
                                              "uncertain_band"), 0))
            plan, monitor = [], []
            for (minimum, maximum), (observed_min, observed_max) in product(comparisons, repeat=2):
                if maximum < 0 or observed_min + bound < 0:
                    continue
                # Oracle enumerates actual ordered min/max pairs, not clipped
                # marginal intervals. All vertices and band boundaries are
                # grid ticks, so their presence/absence decides the same
                # extremal and crossing cases as the continuous domain.
                candidates = [minimum <= lo <= hi <= maximum
                              for lo, hi in combinations_with_replacement(range(5 + bound), 2)
                              if abs(lo - observed_min) <= bound and abs(hi - observed_max) <= bound]
                self.assertTrue(candidates)
                status = ("complete_in_band" if all(candidates) else
                          "uncertain_band" if any(candidates) else "out_of_band")
                expected[status] += 1
                name = f"episode{len(plan)}"
                plan.append(f"{name},0,1,{token(minimum)},{token(maximum)}\n")
                monitor.append(f"{name},0,1,{token(observed_min)},{token(observed_max)}\n")
            with self.subTest(bound=bound):
                got = self.run_audit("".join(plan), "".join(monitor), "--sensor-error-bound-c",
                                     str(Decimal(bound) / 100))
                self.assertEqual(got.returncode, 1, got.stderr)
                result = json.loads(got.stdout)["by_monitor_status"]
                self.assertEqual(result, dict(expected, unobserved_gap=0, gap_and_out_of_band=0,
                                              gap_and_uncertain_band=0))

    def test_shared_offset_rejects_jointly_impossible_even_if_individually_possible(self):
        plan = "".join(f"{name},0,1,20,24,m\n" for name in "ABCD")
        monitor = ("A,0,0.5,19.9,22,m\nA,0.5,1,21,24.1,m\n"
                   "B,0,0.4,19.9,22,m\nB,0.5,1,21,24.1,m\n"
                   "C,0,1,20,23,m\n"
                   "D,0,1,20.1,23.9,m\nD,0,1,19.9,24.1,other\n")
        got = self.run_audit(plan, monitor, "--shared-offset-range-c", "-0.1", "0.1", source=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout), {
            "by_monitor_status": {"complete_in_band": 1, "out_of_band": 1, "unobserved_gap": 0,
                                  "gap_and_out_of_band": 1, "uncertain_band": 1,
                                  "gap_and_uncertain_band": 0},
            "episodes_with_joint_offset_conflict": 2, "planned_episodes": 4,
            "wrong_monitor_intersecting_blocks": 1,
        })
        independent = self.run_audit(plan, monitor, "--sensor-error-bound-c", "0.1", source=True)
        counts = json.loads(independent.stdout)["by_monitor_status"]
        self.assertEqual(counts["out_of_band"], 0)
        self.assertEqual(counts["uncertain_band"], 2)
        self.assertEqual(counts["gap_and_uncertain_band"], 1)

    def test_shared_correction_closed_boundary_and_exact_small_conflict(self):
        plan = "A,0,1,20,24,m\n"
        trace = "A,0,0.5,19.9,22,m\nA,0.5,1,21,23.9,m\n"
        exact = self.run_audit(plan, trace, "--shared-offset-range-c", "0.1", "0.1", source=True)
        self.assertEqual(exact.returncode, 0, exact.stderr)
        tiny = self.run_audit(plan, trace.replace("23.9", "23.900000000000000000000000000001"),
                              "--shared-offset-range-c", "0", "0.2", source=True)
        self.assertEqual(tiny.returncode, 1, tiny.stderr)
        self.assertEqual(json.loads(tiny.stdout)["episodes_with_joint_offset_conflict"], 1)

    def test_shared_offset_requires_physical_support_and_frozen_monitor(self):
        plan, trace = "A,0,1,-273.15,24,m\n", "A,0,1,-273.16,22,m\n"
        got = self.run_audit(plan, trace, "--shared-offset-range-c", "0", "0.02", source=True)
        self.assertEqual(got.returncode, 0, got.stderr)
        for args in (("0", "0.009"), ("1", "0"), ("NaN", "1")):
            got = self.run_audit(plan, trace, "--shared-offset-range-c", *args, source=True)
            self.assertEqual((got.returncode, got.stdout), (2, ""), got.stderr)
        no_source = self.run_audit("A,0,1,20,24\n", "A,0,1,21,23\n",
                                   "--shared-offset-range-c", "0", "0")
        self.assertEqual((no_source.returncode, no_source.stdout), (2, ""))
