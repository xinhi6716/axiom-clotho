import itertools
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_linear_sampling_time_grid import aperture_class, audit, common_aperture_bounds


def receipt(times, lag=("0", "0")):
    return {"mode": "LINEAR", "hold_s": "0.01", "interval_s": "0.005",
            "integration_delay_s": list(lag),
            "points": [{"index": i, "time_s": t} for i, t in enumerate(times, 1)]}


class SamplingAudit(unittest.TestCase):
    def cli(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.json"
            path.write_text(json.dumps(data))
            return subprocess.run([sys.executable, "tools/audit_linear_sampling_time_grid.py", str(path)],
                                  capture_output=True, text=True, check=False)

    def test_manual_examples_and_order_conflict(self):
        for ts, lag, code, expected in [
            (["0.01", "0.03"], ("0", "0"), 0, [[0, 0], [3, 3]]),
            (["0.015", "0.025"], ("0", "0.005"), 0, [[0, 1], [1, 2]]),
            (["0.015", "0.0151"], ("0", "0.001"), 1, 2),
        ]:
            p = self.cli(receipt(ts, lag))
            self.assertEqual(p.returncode, code, p.stderr)
            data = json.loads(p.stdout)
            self.assertEqual(data.get("hidden_slot_ranges", data.get("first_incompatible_index")), expected)
        p = self.cli(receipt(["0.01000000000000000000001"], ("0", "0")))
        self.assertEqual(p.returncode, 1)

    def test_attested_ordinal_cannot_float_to_another_nominal_slot(self):
        d = receipt(["0.020", "0.030"], ("0", "0.005"))
        loose = self.cli(d)
        self.assertEqual(loose.returncode, 0)
        legacy = json.loads(loose.stdout)
        self.assertEqual(legacy["hidden_slot_ranges"], [[1, 2], [2, 3]])
        self.assertNotIn("attested_nominal_slot_check", legacy)
        d["attested_nominal_slots"] = [1, 4]
        strict = self.cli(d)
        self.assertEqual(strict.returncode, 1)
        got = json.loads(strict.stdout)["attested_nominal_slot_check"]
        self.assertEqual(got["status"], "ATTESTED_SLOT_TIMING_MISMATCH")
        self.assertEqual(got["first_mismatch"],
                         dict(point_index=1, attested_nominal_slot=1,
                              implied_integration_delay_s="1/100"))
        d["attested_nominal_slots"] = [2, 4]
        strict = self.cli(d)
        self.assertEqual(strict.returncode, 0)
        got = json.loads(strict.stdout)
        self.assertTrue(got["unique_hidden_slot_path"])
        self.assertEqual(got["hidden_slot_ranges"], [[1, 1], [2, 2]])
        self.assertEqual(got["hidden_slots_between_first_and_last"], [1, 1])
        self.assertEqual(got["attested_nominal_slot_check"]["status"],
                         "ATTESTED_SLOTS_COMPATIBLE")

    def test_attested_nominal_slot_schema_and_late_mismatch(self):
        d = receipt(["0.015", "0.020"], ("0", "0.005"))
        for invalid in (None, "1,2", [1], [1, 2, 3], [True, 2], [1, 1],
                        [2, 1], [0, 2], [1, 2**63]):
            d["attested_nominal_slots"] = invalid
            self.assertEqual(self.cli(d).returncode, 2)
        d["attested_nominal_slots"] = [1, 4]
        p = self.cli(d)
        self.assertEqual(p.returncode, 1)
        mismatch = json.loads(p.stdout)["attested_nominal_slot_check"]["first_mismatch"]
        self.assertEqual(mismatch, dict(point_index=2, attested_nominal_slot=4,
                                       implied_integration_delay_s="-1/200"))

    def test_attested_slots_against_direct_integer_lag_oracle(self):
        for times in itertools.combinations(range(8, 27, 2), 3):
            for indices in itertools.combinations(range(1, 6), 3):
                d = receipt([f"0.{t:03d}" for t in times], ("0.001", "0.006"))
                d["attested_nominal_slots"] = list(indices)
                out = audit(d)
                errors = [t - (10 + (k - 1)*5)
                          for t, k in zip(times, indices, strict=True)]
                i = next((i for i, e in enumerate(errors, 1) if not 1 <= e <= 6), None)
                if i is None:
                    self.assertEqual(out["status"], "MODEL_COMPATIBLE")
                    self.assertEqual(out["hidden_slot_ranges"],
                                     [[k - j]*2 for j, k in enumerate(indices, 1)])
                else:
                    self.assertEqual(out["status"], "INCOMPATIBLE")
                    self.assertEqual(out["attested_nominal_slot_check"]["first_mismatch"],
                                     dict(point_index=i, attested_nominal_slot=indices[i-1],
                                          implied_integration_delay_s=str(Fraction(errors[i-1], 1000))))

    def test_refuse_malformed_or_other_time_basis(self):
        d = receipt(["0.01"])
        d["points"][0]["index"] = 2
        self.assertEqual(self.cli(d).returncode, 2)
        d = receipt(["0.01"])
        d["mode"] = "LOG10"
        self.assertEqual(self.cli(d).returncode, 2)
        d = receipt(["0.01"], ("0", "-0.001"))
        self.assertEqual(self.cli(d).returncode, 2)

    def test_attested_completion_rejects_valid_truncated_prefix(self):
        for times, cap, acquired, termination, code, status in [
            (["0.01", "0.03"], 5, 2, "EARLY_OR_UNKNOWN", 0, "MATCHES_ATTESTED_SHORT_COUNT"),
            (["0.01"], 5, 2, "EARLY_OR_UNKNOWN", 1, "COUNT_MISMATCH"),
            (["0.01", "0.03"], 5, 2, "SAMPLE_LIMIT", 1, "COUNT_MISMATCH"),
            (["0.01", "0.03"], 2, 2, "SAMPLE_LIMIT", 0, "MATCHES_CONFIGURED_COUNT"),
            (["0.01", "0.03"], 1, 2, "EARLY_OR_UNKNOWN", 1, "COUNT_MISMATCH"),
        ]:
            d = receipt(times)
            d["completion"] = dict(configured_samples=cap, attested_acquired_samples=acquired,
                                   termination=termination)
            result = self.cli(d)
            self.assertEqual(result.returncode, code, result.stderr)
            out = json.loads(result.stdout)
            self.assertEqual(out["completion"]["status"], status)
            self.assertEqual(out["hidden_slots_between_first_and_last"], [3, 3] if len(times) == 2 else [0, 0])
        d["completion"]["attested_acquired_samples"] = True
        self.assertEqual(self.cli(d).returncode, 2)

    def test_sub_two_ms_time_cap_is_not_last_timestamp(self):
        for interval, termination, code, budget in [
            ("0.0019", "LINEAR_TIME_LIMIT", 0, "19/1000"),
            ("0.0019999999999999999", "LINEAR_TIME_LIMIT", 0, "19999999999999999/1000000000000000000"),
            ("0.002", "LINEAR_TIME_LIMIT", 1, None),
            ("0.0020000000000000001", "LINEAR_TIME_LIMIT", 1, None),
            ("0.002", "EARLY_OR_UNKNOWN", 0, None),
            ("0.0019", "SAMPLE_LIMIT", 1, "19/1000"),
        ]:
            with self.subTest(interval=interval, termination=termination):
                # Time 0.9 s is valid with hold 0.9 s. Do not compare it
                # to the configured measurement-time budget of 0.019 s.
                d = receipt(["0.9"])
                d.update(hold_s="0.9", interval_s=interval)
                d["completion"] = dict(configured_samples=10, attested_acquired_samples=1,
                                       termination=termination)
                result = self.cli(d)
                self.assertEqual(result.returncode, code, result.stderr)
                output = json.loads(result.stdout)["completion"]
                self.assertEqual(output["linear_time_limit_s"], budget)
                self.assertEqual(output["linear_time_limit_applicable"], budget is not None)
                not_applicable = termination == "LINEAR_TIME_LIMIT" and budget is None
                self.assertEqual("LINEAR_TIME_LIMIT_NOT_APPLICABLE" in output["issues"], not_applicable)
                if not_applicable:
                    self.assertEqual(output["status"], "TERMINATION_INCOMPATIBLE")

        d = receipt(["0.01"])
        d["completion"] = dict(configured_samples=1, attested_acquired_samples=1,
                               termination="LINEAR_TIME_LIMIT")
        p = self.cli(d)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(json.loads(p.stdout)["completion"]["status"], "TERMINATION_INCOMPATIBLE")

    def test_optional_settings_use_exact_regime_and_declared_active_channels(self):
        cases = [
            ("0.00012", "-0.01", True, False, 50000, []),
            ("0.00011", "-0.01", True, False, 50000, ["FAST_INTERVAL_BELOW_CHANNEL_MINIMUM"]),
            ("0.000125", "-0.01", True, False, 50000, ["FAST_INTERVAL_OFF_GRID"]),
            ("0.00012", "-0.09", False, True, 50001,
             ["FAST_REQUIRES_HIGH_SPEED_ADC", "FAST_DISALLOWS_SPGU", "CONFIGURED_COUNT_EXCEEDS_CHANNEL_CAP"]),
            ("0.00199", "-0.0001", True, False, 10, []),
            ("0.00199", "-0.00011", True, False, 10, ["NEGATIVE_HOLD_OUTSIDE_FAST_GRID"]),
            ("0.002", "-0.01", False, False, 10, ["NEGATIVE_HOLD_OUTSIDE_FAST_GRID"]),
            ("0.002", "0", False, False, 10, []),
            ("0.00201", "0", False, False, 10, ["STANDARD_INTERVAL_OUTSIDE_GRID"]),
            ("65.535", "655.35", False, False, 10, []),
            ("65.536", "655.36", False, False, 10,
             ["STANDARD_INTERVAL_OUTSIDE_GRID", "NONNEGATIVE_HOLD_OUTSIDE_GRID"]),
        ]
        for interval, hold, adc, spgu, count, issues in cases:
            with self.subTest(interval=interval, hold=hold, count=count):
                d = receipt([hold])
                d.update(interval_s=interval, hold_s=hold)
                plain = self.cli(d)
                self.assertEqual(plain.returncode, 0, plain.stderr)
                d["classic_b1500_setup"] = dict(measurement_channels=2, configured_samples=count,
                                               all_high_speed_adc=adc, uses_spgu=spgu)
                checked = self.cli(d)
                self.assertEqual(checked.returncode, int(bool(issues)), checked.stderr)
                setup = json.loads(checked.stdout)["classic_b1500_setup"]
                self.assertEqual(setup["issues"], issues)
                self.assertEqual(setup["max_samples_per_channel"], 50000)

    def test_optional_settings_count_conflict_and_schema(self):
        d = receipt(["0.01", "0.015"])
        d["classic_b1500_setup"] = dict(measurement_channels=1, configured_samples=1,
                                       all_high_speed_adc=True, uses_spgu=False)
        d["completion"] = dict(configured_samples=2, attested_acquired_samples=2, termination="SAMPLE_LIMIT")
        checked = self.cli(d)
        self.assertEqual(checked.returncode, 1, checked.stderr)
        self.assertEqual(json.loads(checked.stdout)["classic_b1500_setup"]["issues"],
                         ["VISIBLE_COUNT_EXCEEDS_CONFIGURED", "SETUP_AND_COMPLETION_COUNT_DISAGREE"])
        d["classic_b1500_setup"]["all_high_speed_adc"] = 1
        self.assertEqual(self.cli(d).returncode, 2)

    def test_optional_aperture_gate_distinguishes_start_only(self):
        for start, error, width, label, code in [
            ("0.999", ["0", "0"], ["0.01", "0.02"], "IMPOSSIBLE_FULL", 1),
            ("0.999", ["0", "0"], ["0.001", "0.01"], "POSSIBLE_NOT_GUARANTEED", 1),
            ("0.999", ["-0.001", "0.001"], ["0.004", "0.005"], "GUARANTEED_FULL", 0),
            ("-0.001", ["0", "0.001"], ["0.001", "0.002"], "POSSIBLE_NOT_GUARANTEED", 1),
            ("-0.001", ["0", "0"], ["0.002", "0.003"], "IMPOSSIBLE_FULL", 1),
        ]:
            with self.subTest(start=start, width=width):
                d = receipt([start])
                d["hold_s"] = start
                self.assertEqual(self.cli(d).returncode, 0)
                d["aperture_gate"] = dict(time_basis="CAPTURE_NATIVE", window_s=["0", "1.005"],
                                          start_error_s=error, integration_width_s=width)
                p = self.cli(d)
                self.assertEqual(p.returncode, code, p.stderr)
                ans = json.loads(p.stdout)["aperture_gate"]
                self.assertEqual(ans["counts"][label], 1)
                self.assertEqual(ans["first_not_guaranteed_index"], 1 if code else None)
        d["aperture_gate"]["time_basis"] = "UNALIGNED_EXTERNAL"
        self.assertEqual(self.cli(d).returncode, 2)
        d["aperture_gate"]["time_basis"] = "CAPTURE_NATIVE"
        d["aperture_gate"]["integration_width_s"] = ["0", "0.002"]
        self.assertEqual(self.cli(d).returncode, 2)

    def test_aperture_gate_keeps_original_roster(self):
        d = receipt(["0.01", "0.015", "0.02"])
        d["aperture_gate"] = dict(time_basis="CAPTURE_NATIVE", window_s=["0.01", "0.022"],
                                  start_error_s=["0", "0"], integration_width_s=["0.001", "0.003"])
        p = self.cli(d)
        self.assertEqual(p.returncode, 1)
        ans = json.loads(p.stdout)
        self.assertEqual(ans["points"], 3)
        self.assertEqual(ans["aperture_gate"]["first_not_guaranteed_index"], 3)
        self.assertEqual(ans["aperture_gate"]["counts"], dict(GUARANTEED_FULL=2,
                         POSSIBLE_NOT_GUARANTEED=1, IMPOSSIBLE_FULL=0))

    def test_independent_aperture_integer_grid_oracle(self):
        # Start-window and end-window thresholds are integral here; feasible
        # continuous rectangles always contain a tested integral witness.
        for lower, upper in itertools.combinations_with_replacement(range(-2, 5), 2):
            for e0, e1 in itertools.combinations_with_replacement(range(-2, 3), 2):
                for w0, w1 in itertools.combinations_with_replacement(range(1, 5), 2):
                    for t in range(-2, 5):
                        checks = [lower <= z and z + w <= upper
                                  for z in range(t + e0, t + e1 + 1)
                                  for w in range(w0, w1 + 1)]
                        expected = ("GUARANTEED_FULL" if all(checks) else
                                    "POSSIBLE_NOT_GUARANTEED" if any(checks) else "IMPOSSIBLE_FULL")
                        self.assertEqual(aperture_class(Fraction(t), ((lower, upper), (e0, e1),
                                                                       (w0, w1))), expected)

    def test_channel_aperture_one_row_is_not_shared_integration(self):
        for interval in ("0.002", "0.0019"):
            for lag, expected, code in [
                (["0.006", "0.01"], "IMPOSSIBLE_FULL", 1),
                (["0.002", "0.006"], "POSSIBLE_NOT_GUARANTEED", 1),
                (["0.004", "0.004"], "GUARANTEED_FULL", 0),
                (["-0.001", "0.004"], "GUARANTEED_FULL", 0),
                (None, "MISSING_CHANNEL_EVIDENCE", 1),
            ]:
                with self.subTest(interval=interval, lag=lag):
                    d = receipt(["0.999"])
                    d.update(interval_s=interval, hold_s="0.999")
                    A = dict(relative_start_s=["0", "0"], integration_width_s=["0.002", "0.002"])
                    evidence = {"A": A}
                    if lag is not None:
                        evidence["B"] = dict(A, relative_start_s=lag)
                    d["channel_aperture_gate"] = dict(
                        time_basis="CAPTURE_NATIVE", window_s=["0", "1.005"],
                        reference_channel="A", reference_start_error_s=["0", "0"],
                        required_channels=["A", "B"], channel_evidence=evidence)
                    p = self.cli(d)
                    self.assertEqual(p.returncode, code, p.stderr)
                    got = json.loads(p.stdout)["channel_aperture_gate"]["channels"]
                    self.assertEqual(got["A"]["status"], "GUARANTEED_FULL")
                    if lag is None:
                        self.assertEqual(got["B"], {"status": "MISSING_CHANNEL_EVIDENCE"})
                    else:
                        self.assertEqual(got["B"]["counts"][expected], 1)
                        self.assertEqual(got["B"]["first_not_guaranteed_index"], 1 if code else None)

    def test_channel_aperture_reference_error_and_schema(self):
        d = receipt(["0.999"])
        d["hold_s"] = "0.999"
        a = dict(relative_start_s=["0", "0"], integration_width_s=["0.002", "0.002"])
        b = dict(a, relative_start_s=["0.004", "0.004"])
        g = dict(time_basis="CAPTURE_NATIVE", window_s=["0", "1.005"], reference_channel="A",
                 reference_start_error_s=["-0.001", "0.001"], required_channels=["A", "B"],
                 channel_evidence={"A": a, "B": b})
        d["channel_aperture_gate"] = g
        p = self.cli(d)
        self.assertEqual(p.returncode, 1)
        channels = json.loads(p.stdout)["channel_aperture_gate"]["channels"]
        self.assertEqual(channels["B"]["counts"]["POSSIBLE_NOT_GUARANTEED"], 1)
        for bad in (dict(g, channel_evidence={"A": b, "B": b}),
                    dict(g, channel_evidence={"A": a, "B": b, "unknown": a}),
                    dict(g, required_channels=["A", "A"]), dict(g, reference_channel="C")):
            d["channel_aperture_gate"] = bad
            self.assertEqual(self.cli(d).returncode, 2)

    def test_channel_aperture_roster_must_match_optional_setup_channel_count(self):
        d = receipt(["0.99"])
        d["hold_s"] = "0.99"
        evidence = dict(relative_start_s=["0", "0"], integration_width_s=["0.002", "0.002"])
        d["channel_aperture_gate"] = dict(time_basis="CAPTURE_NATIVE", window_s=["0", "1.005"],
                                          reference_channel="A", reference_start_error_s=["0", "0"],
                                          required_channels=["A", "B"], channel_evidence={"A": evidence, "B": evidence})
        d["classic_b1500_setup"] = dict(measurement_channels=2, configured_samples=1,
                                       all_high_speed_adc=True, uses_spgu=False)
        self.assertEqual(self.cli(d).returncode, 0)
        d["classic_b1500_setup"]["measurement_channels"] = 3
        check = self.cli(d)
        self.assertEqual(check.returncode, 1, check.stderr)
        self.assertEqual(json.loads(check.stdout)["channel_aperture_gate"]["issues"],
                         ["SETUP_AND_CHANNEL_ROSTER_COUNT_DISAGREE"])

    def test_required_common_duration_is_not_window_containment(self):
        for lag, w_a, threshold, status, lower, upper, code in [
            (["0.004","0.004"], ["0.004","0.004"], "0.001", "IMPOSSIBLE", "0", "0", 1),
            (["0.003","0.004"], ["0.004","0.005"], "0.001", "POSSIBLE_NOT_GUARANTEED", "0", "1/500", 1),
            (["0.002","0.003"], ["0.004","0.005"], "0.001", "GUARANTEED", "1/1000", "1/500", 0),
            (None, ["0.004","0.005"], "0.001", "MISSING_CHANNEL_EVIDENCE", None, None, 1),
        ]:
            with self.subTest(lag=lag, w_a=w_a, threshold=threshold):
                d = receipt(["0.01"])
                evidence = {"reference": dict(relative_start_s=["0","0"], integration_width_s=w_a)}
                if lag is not None:
                    evidence["other"] = dict(relative_start_s=lag, integration_width_s=["0.002","0.002"])
                d["channel_aperture_gate"] = dict(
                    time_basis="CAPTURE_NATIVE", window_s=["0","1"], reference_channel="reference",
                    reference_start_error_s=["0","0.4"], required_channels=["reference","other"],
                    channel_evidence=evidence, minimum_common_aperture_s=threshold)
                p = self.cli(d)
                self.assertEqual(p.returncode, code, p.stderr)
                audit_result = json.loads(p.stdout)["channel_aperture_gate"]
                self.assertEqual(audit_result["channels"]["reference"]["status"], "GUARANTEED_FULL")
                if lag is not None:
                    self.assertEqual(audit_result["channels"]["other"]["status"], "GUARANTEED_FULL")
                self.assertEqual(audit_result["common_aperture"],
                                 dict(required_s="1/1000", status=status, minimum_s=lower, maximum_s=upper))

    def test_common_duration_exact_three_channel_grid(self):
        cases = [((l,u),(m,M)) for l,u in itertools.combinations_with_replacement(range(-1, 2), 2)
                 for m,M in itertools.combinations_with_replacement(range(1, 4), 2)]
        for rectangles in itertools.combinations_with_replacement(cases, 3):
            actual = []
            for chosen in itertools.product(*(list(itertools.product(range(l,u+1),range(m,M+1)))
                                               for (l,u),(m,M) in rectangles)):
                actual.append(max(0, min(s+w for s,w in chosen) - max(s for s,_ in chosen)))
            self.assertEqual(common_aperture_bounds(rectangles), (min(actual),max(actual)))

    def test_independent_small_grid_enumeration(self):
        for ts in itertools.combinations(range(10, 40), 3):
            plausible = [[n for n in range(7) if 1 <= t - (10 + 5 * (i+n)) <= 6] for i,t in enumerate(ts)]
            paths = [p for p in itertools.product(*plausible) if p[0] <= p[1] <= p[2]]
            actual = audit(receipt([f"0.{t:03d}" for t in ts], ("0.001", "0.006")))
            if not paths:
                self.assertEqual(actual["status"], "INCOMPATIBLE")
            else:
                expected = [[min(p), max(p)] for p in zip(*paths)]
                self.assertEqual(actual["hidden_slot_ranges"], expected)
                self.assertEqual(actual["unique_hidden_slot_path"], len(paths) == 1)
                skipped = [p[-1] - p[0] for p in paths]
                self.assertEqual(actual["hidden_slots_between_first_and_last"], [min(skipped), max(skipped)])
