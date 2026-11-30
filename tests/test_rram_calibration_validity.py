import json
from itertools import product
from runpy import run_path
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CalibrationValidityTest(unittest.TestCase):
    def run_audit(self, roster, evidence, scopes, *, by_range=False, by_interval=False,
                  withdrawals=None, by_plan_range=False, subsecond=False,
                  certificate_receipts=None, decision_receipts=None, withdrawal_receipts=None):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).resolve().parents[1] /
                       "tools/preflight_rram_calibration_validity.py")]
            suffix = ",range" if by_range or by_plan_range else ""
            if by_plan_range:
                command.append("--require-planned-range")
            if by_range:
                command.append("--require-recorded-range")
            if subsecond:
                command.append("--subsecond-utc")
            if by_interval:
                command.append("--capture-time-bounds")
            capture = "capture_earliest_utc,capture_latest_utc" if by_interval else "capture_utc"
            for option, fields, data in (
                ("roster", "read_id,instrument,channel,measurand"
                 + (",expected_range" if by_plan_range else ""), roster),
                ("evidence", f"read_id,{capture},certificate" + suffix, evidence),
                ("certificates", "certificate,instrument,channel,measurand,from_utc,until_utc" + suffix, scopes),
            ):
                path = Path(directory) / (option + ".csv")
                path.write_text(fields + "\n" + data)
                command.extend(("--" + option, str(path)))
            if withdrawals is not None:
                path = Path(directory) / "withdrawals.csv"
                path.write_text("certificate,withdrawn_from_utc\n" + withdrawals)
                command.extend(("--withdrawals", str(path)))
            for option, fields, data in (
                ("certificate-receipts", "certificate,available_earliest_utc,available_latest_utc",
                 certificate_receipts),
                ("decision-receipts", "read_id,decision_earliest_utc,decision_latest_utc",
                 decision_receipts),
                ("withdrawal-receipts", "certificate,notice_earliest_utc,notice_latest_utc",
                 withdrawal_receipts),
            ):
                if data is not None:
                    path = Path(directory) / (option + ".csv")
                    path.write_text(fields + "\n" + data)
                    command.extend(("--" + option, str(path)))
            return subprocess.run(command, capture_output=True, text=True)

    def test_scope_and_half_open_boundaries_hold_fixed_roster(self):
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z\n"
        roster = "A,meter,A,current\nB,meter,A,current\nC,meter,A,current\n"
        roster += "D,meter,A,voltage\nE,meter,A,current\nF,meter,A,current\n"
        evidence = "A,2000-01-01T00:00:01Z,cert\nB,2000-01-01T00:00:03Z,cert\n"
        evidence += "C,2000-01-01T00:00:00Z,cert\nD,2000-01-01T00:00:01Z,cert\n"
        evidence += "E,2000-01-01T00:00:01Z,missing\n"
        run = self.run_audit(roster, evidence, scope)
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertEqual(json.loads(run.stdout), {
            "planned_reads": 6,
            "reads_by_status": dict.fromkeys(
                ("valid", "expired", "before_validity", "scope_mismatch",
                 "unknown_certificate", "missing_read_metadata"), 1),
        })

    def test_well_formed_multiple_scopes_and_malformed_inputs(self):
        roster = "A,meter,A,current\n"
        evidence = "A,2000-01-01T00:00:01Z,cert\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z\n"
        self.assertEqual(self.run_audit(roster, evidence, scope + scope.replace("current", "voltage")).returncode, 0)
        for invalid_evidence, invalid_scopes in (
            (evidence * 2, scope), (evidence, scope * 2),
            (evidence.replace("01Z", "01.01Z"), scope),
            (evidence.replace("A,", "B,"), scope),
        ):
            run = self.run_audit(roster, invalid_evidence, invalid_scopes)
            self.assertEqual(run.returncode, 2)
            self.assertEqual(run.stdout, "")
            self.assertEqual(run.stderr, "invalid calibration metadata: check input schemas and declarations\n")

    def test_certificate_for_different_range_does_not_cover_read(self):
        roster = "A,meter,A,current\nB,meter,A,current\nC,meter,A,current\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z,R1\n"
        evidence = ("A,2000-01-01T00:00:01Z,cert,R1\nB,2000-01-01T00:00:01Z,cert,R2\n"
                    "C,2000-01-01T00:00:01Z,cert,unknown\n")
        got = self.run_audit(roster, evidence, scope, by_range=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["planned_reads"], 3)
        self.assertEqual(report["reads_by_status"]["valid"], 1)
        self.assertEqual(report["reads_by_status"]["range_outside_scope"], 1)
        self.assertEqual(report["reads_by_status"]["unknown_recorded_range"], 1)
        boundary = self.run_audit(roster, evidence, scope.replace(",R1\n", ",unknown\n"), by_range=True)
        self.assertEqual(boundary.returncode, 2)
        self.assertEqual(boundary.stdout, "")

    def test_planned_range_must_match_even_on_multi_range_certificate(self):
        keys = "ABCDEFGH"
        roster = "".join(f"{key},meter,A,current,R1\n" for key in keys)
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:04Z,"
        scopes = scope + "R1\n" + scope + "R2\n"
        evidence = "".join(
            f"{r},2000-01-01T00:00:0{lo}Z,2000-01-01T00:00:0{hi}Z,{cert},{rng}\n"
            for r, lo, hi, cert, rng in (
                ("A", 1, 2, "cert", "R1"), ("B", 1, 2, "cert", "R2"),
                ("C", 1, 2, "cert", "UnKnOwN"), ("D", 1, 2, "missing", "R1"),
                ("E", 1, 3, "cert", "R1"), ("F", 3, 3, "cert", "R1"),
                ("H", 1, 2, "cert", "R4"),
            )
        )
        withdrawal = "cert,2000-01-01T00:00:03Z\n"
        got = self.run_audit(roster.replace("H,meter,A,current,R1", "H,meter,A,current,R4"),
                             evidence, scopes, by_interval=True, by_plan_range=True,
                             withdrawals=withdrawal)
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["planned_reads"], 8)
        statuses = report["reads_by_status"]
        self.assertEqual(sum(statuses.values()), 8)
        self.assertEqual([statuses[k] for k in ("valid", "recorded_range_differs_from_plan",
                         "unknown_recorded_range", "unknown_certificate", "straddles_withdrawal",
                         "withdrawn", "missing_read_metadata", "range_outside_scope")], [1]*8)
        ro = "B,meter,A,current"
        read = "B,2000-01-01T00:00:01Z,cert,R2\n"
        self.assertEqual(self.run_audit(ro + "\n", read, scopes, by_range=True).returncode, 0)
        self.assertEqual(self.run_audit(ro + ",R1\n", read, scopes, by_plan_range=True).returncode, 1)
        same = self.run_audit(ro + ",R2\n", read, scopes, by_plan_range=True, by_range=True)
        self.assertEqual(same.returncode, 0, same.stderr)

    def test_planned_range_declaration_is_required_and_not_an_unknown_marker(self):
        base = "A,meter,A,current"
        record = "A,2000-01-01T00:00:01Z,cert,R1\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z,R1\n"
        for suffix, read, cert in (
            ("\n", record, scope), (", UnKnOwN\n", record, scope),
            (",UnKnOwN\n", record, scope), (",\n", record, scope),
            (",R1\n", record.replace(",R1", ""), scope),
            (",R1\n", record, scope.replace(",R1", "")),
        ):
            with self.subTest(suffix=suffix, record=read, cert=cert):
                got = self.run_audit(base + suffix, read, cert, by_plan_range=True)
                self.assertEqual(got.returncode, 2)
                self.assertEqual(got.stdout, "")

    def test_capture_bounds_require_entire_interval_within_certificate(self):
        roster = "".join(f"{key},meter,A,current\n" for key in "ABCDEFG")
        cert = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:04Z,R1\n"
        bounds = [(1, 3), (1, 4), (0, 1), (0, 0), (4, 5), (2, 2), (0, 5)]
        evidence = "".join(
            f"{key},2000-01-01T00:00:0{lo}Z,2000-01-01T00:00:0{hi}Z,cert,R1\n"
            for key, (lo, hi) in zip("ABCDEFG", bounds)
        )
        got = self.run_audit(roster, evidence, cert, by_interval=True, by_range=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        statuses = json.loads(got.stdout)["reads_by_status"]
        self.assertEqual([statuses[name] for name in ("valid", "straddles_validity", "before_validity", "expired")],
                         [2, 3, 1, 1])
        bad = evidence.replace("A,2000-01-01T00:00:01Z", "A,2000-01-01T00:00:05Z")
        self.assertEqual(self.run_audit(roster, bad, cert, by_interval=True, by_range=True).returncode, 2)

    def test_unknown_scope_labels_do_not_form_calibration_matches(self):
        roster = "A,meter,A,current\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z,R1\n"
        evidence = "A,2000-01-01T00:00:01Z,cert,R1\n"
        for bad_roster, bad_scope, bad_read in (
            (roster.replace("meter", "unknown"), scope.replace("meter", "unknown"), evidence),
            (roster.replace("current", "UNKNOWN"), scope, evidence),
            (roster, scope.replace("cert", "UNKNOWN"), evidence.replace("cert", "UNKNOWN")),
            (roster, scope.replace("R1", "UNKNOWN"), evidence.replace("R1", "UNKNOWN")),
        ):
            with self.subTest(scope=bad_scope):
                got = self.run_audit(bad_roster, bad_read, bad_scope, by_range=True)
                self.assertEqual(got.returncode, 2)
                self.assertEqual(got.stdout, "")
        got = self.run_audit(roster, evidence.replace("R1", "UNKNOWN"), scope, by_range=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout)["reads_by_status"]["unknown_recorded_range"], 1)

    def test_global_effective_withdrawal_clips_all_scopes_and_preserves_denominator(self):
        reads = ("A,meter,A,current\nB,meter,A,current\nC,meter,B,current\n"
                 "D,meter,A,current\nE,meter,A,current\nF,meter,A,current\n")
        scope = ("cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:06Z,R1\n"
                 "cert,meter,B,current,2000-01-01T00:00:01Z,2000-01-01T00:00:04Z,R2\n")
        cases = [("A", 2, 2, "R1"), ("B", 2, 3, "R1"), ("C", 3, 3, "R2"),
                 ("D", 6, 7, "R1"), ("E", 0, 0, "R1")]
        captures = "".join(f"{r},2000-01-01T00:00:0{a}Z,2000-01-01T00:00:0{b}Z,cert,{g}\n"
                           for r, a, b, g in cases)
        got = self.run_audit(reads, captures, scope, by_interval=True, by_range=True,
                             withdrawals="cert,2000-01-01T00:00:03Z\n")
        self.assertEqual(got.returncode, 1, got.stderr)
        report = json.loads(got.stdout)
        self.assertEqual(report["planned_reads"], 6)
        statuses = report["reads_by_status"]
        self.assertEqual(sum(statuses.values()), 6)
        self.assertEqual([statuses[k] for k in ("valid", "straddles_withdrawal", "withdrawn",
                                                "expired", "before_validity", "missing_read_metadata")],
                         [1, 1, 1, 1, 1, 1])

    def test_effective_withdrawal_before_start_and_after_natural_expiry(self):
        roster = "A,meter,A,current\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z\n"
        evidence = "A,2000-01-01T00:00:01Z,cert\n"
        for t, expected in [(0, "withdrawn"), (1, "withdrawn"), (2, "valid"),
                            (3, "valid"), (4, "valid")]:
            with self.subTest(t=t):
                got = self.run_audit(roster, evidence, scope,
                                     withdrawals=f"cert,2000-01-01T00:00:0{t}Z\n")
                self.assertEqual(got.returncode, int(expected != "valid"), got.stderr)
                self.assertEqual(json.loads(got.stdout)["reads_by_status"][expected], 1)
        for data in ("UNKNOWN,2000-01-01T00:00:00Z\n", "cert,2000-01-01T00:00:00.1Z\n",
                     "cert,2000-01-01T00:00:00Z\ncert,2000-01-01T00:00:02Z\n"):
            got = self.run_audit(roster, evidence, scope, withdrawals=data)
            self.assertEqual(got.returncode, 2)
            self.assertEqual(got.stdout, "")
            self.assertEqual(got.stderr, "invalid calibration metadata: check input schemas and declarations\n")

    def test_exact_subsecond_supported_without_rounding_across_calendar_boundary(self):
        before = "1999-12-31T23:59:59.999999998Z"
        inclusive_start = "1999-12-31T23:59:59.999999999Z"
        midnight = "2000-01-01T00:00:00Z"
        after_midnight = "2000-01-01T00:00:00.000000001Z"
        expiry = "2000-01-01T00:00:00.000000002Z"
        roster = "".join(f"{name},meter,A,current\n" for name in "ABCDEFGH")
        scopes = f"cert,meter,A,current,{inclusive_start},{expiry}\n"
        bounds = [(before, before), (before, inclusive_start), (inclusive_start, midnight),
                  (midnight, after_midnight), (after_midnight, expiry), (expiry, expiry),
                  (after_midnight, after_midnight)]
        evidence = "".join(f"{key},{lo},{hi},cert\n"
                           for key, (lo, hi) in zip("ABCDEFG", bounds))
        prior = self.run_audit(roster, evidence, scopes, by_interval=True)
        self.assertEqual((prior.returncode, prior.stdout), (2, ""))
        got = self.run_audit(roster, evidence, scopes, by_interval=True, subsecond=True)
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout), {
            "planned_reads": 8,
            "reads_by_status": {"before_validity": 1, "expired": 1, "missing_read_metadata": 1,
                                "scope_mismatch": 0, "straddles_validity": 2,
                                "unknown_certificate": 0, "valid": 3},
        })
        clipped = self.run_audit(roster, evidence, scopes, by_interval=True, subsecond=True,
                                 withdrawals=f"cert,{after_midnight}\n")
        self.assertEqual(clipped.returncode, 1, clipped.stderr)
        self.assertEqual(json.loads(clipped.stdout)["reads_by_status"], {
            "before_validity": 1, "expired": 1, "missing_read_metadata": 1,
            "scope_mismatch": 0, "straddles_validity": 1,
            "straddles_withdrawal": 1, "unknown_certificate": 0,
            "valid": 1, "withdrawn": 2,
        })

    def test_subsecond_equivalence_and_precision_rejections_apply_to_all_sidecars(self):
        roster = "X,meter,A,current\n"
        scope = "cert,meter,A,current,2024-02-29T23:59:59.2Z,2024-03-01T00:00:00Z\n"
        capture = "2024-02-29T23:59:59.200000000Z"
        got = self.run_audit(roster, f"X,{capture},cert\n", scope, subsecond=True)
        self.assertEqual(got.returncode, 0, got.stderr)
        got = self.run_audit(roster, f"X,{capture},cert\n", scope, subsecond=True,
                             withdrawals="cert,2024-02-29T23:59:59.20Z\n")
        self.assertEqual(got.returncode, 1, got.stderr)
        self.assertEqual(json.loads(got.stdout)["reads_by_status"]["withdrawn"], 1)
        normal = "2024-02-29T23:59:58Z"
        for malformed in ("2024-02-29T23:59:59.2000000000Z", "2024-02-29T23:59:59.Z",
                          "2024-02-29T23:59:59,2Z", "2024-02-29T23:59:59.2+00:00",
                          "2024-02-29T23:59:60.2Z", "2023-02-29T23:59:59.2Z",
                          "2024-02-29T23:59:59.２Z"):
            for log, certs, withdrawn in (
                    (f'X,"{malformed}",cert\n', scope, None),
                    (f"X,{normal},cert\n", scope.replace("2024-02-29T23:59:59.2Z",
                                                        '"' + malformed + '"'), None),
                    (f"X,{normal},cert\n", scope, f'cert,"{malformed}"\n')):
                with self.subTest(value=malformed, log=log, certs=certs, withdrawn=withdrawn):
                    result = self.run_audit(roster, log, certs, withdrawals=withdrawn,
                                            subsecond=True)
                    self.assertEqual((result.returncode, result.stdout), (2, ""))

    def test_subsecond_option_does_not_change_whole_second_reports(self):
        roster = "A,meter,A,current\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:03Z\n"
        evidence = "A,2000-01-01T00:00:01Z,cert\n"
        withdrawal = "cert,2000-01-01T00:00:02Z\n"
        first = self.run_audit(roster, evidence, scope, withdrawals=withdrawal)
        second = self.run_audit(roster, evidence, scope, withdrawals=withdrawal, subsecond=True)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual((second.returncode, second.stdout, second.stderr),
                         (first.returncode, first.stdout, first.stderr))


    def test_receipt_gate_preserves_capture_status_and_handles_exact_tie(self):
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:09Z\n"
        roster = "".join(f"{read},meter,A,current\n" for read in "ABCD")
        evidence = "".join(f"{read},2000-01-01T00:00:03Z,cert\n" for read in "ABCD")
        # Valid-from day/second is not the time evidence reached evaluation.
        baseline = self.run_audit(roster, evidence, scope, subsecond=True)
        self.assertEqual(baseline.returncode, 0)
        arrivals = "cert,2000-01-01T00:00:05.000000001Z,2000-01-01T00:00:05.000000002Z\n"
        decisions = (
            "A,2000-01-01T00:00:04Z,2000-01-01T00:00:05.000000001Z\n"
            "B,2000-01-01T00:00:05.000000003Z,2000-01-01T00:00:05.000000003Z\n"
            "C,2000-01-01T00:00:05.000000002Z,2000-01-01T00:00:05.000000003Z\n"
        )
        checked = self.run_audit(roster, evidence, scope, subsecond=True,
                                 certificate_receipts=arrivals, decision_receipts=decisions)
        self.assertEqual(checked.returncode, 1, checked.stderr)
        report = json.loads(checked.stdout)
        self.assertEqual(report["reads_by_status"], json.loads(baseline.stdout)["reads_by_status"])
        self.assertEqual(report["valid_and_available_reads"], 1)
        self.assertEqual(report["certificate_availability_by_status"], {
            "available_before_decision": 1, "not_available_before_decision": 1,
            "ambiguous_availability": 1, "missing_read_metadata": 0,
            "unknown_certificate": 0, "missing_decision_receipt": 1,
            "missing_certificate_receipt": 0,
        })
        all_late = "".join(f"{read},2000-01-01T00:00:06Z,2000-01-01T00:00:06Z\n"
                           for read in "ABCD")
        qualified = self.run_audit(roster, evidence, scope, subsecond=True,
                                   certificate_receipts=arrivals, decision_receipts=all_late)
        self.assertEqual(qualified.returncode, 0, qualified.stderr)

    def test_receipt_gate_distinguishes_missing_irrelevant_and_withdrawn(self):
        roster = "".join(f"{read},meter,A,current\n" for read in "ABCD")
        evidence = ("A,2000-01-01T00:00:03Z,cert\nB,2000-01-01T00:00:03Z,cert2\n"
                    "C,2000-01-01T00:00:03Z,unknown_cert\n")
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:09Z\n"
        decision = "".join(f"{read},2000-01-01T00:00:06Z,2000-01-01T00:00:06Z\n"
                           for read in "ABCD")
        received = "cert,2000-01-01T00:00:05Z,2000-01-01T00:00:05Z\n"
        checked = self.run_audit(roster, evidence, scope + scope.replace("cert,", "cert2,"),
                                 certificate_receipts=received, decision_receipts=decision,
                                 withdrawals="cert,2000-01-01T00:00:02Z\n")
        self.assertEqual(checked.returncode, 1, checked.stderr)
        report = json.loads(checked.stdout)
        self.assertEqual(report["reads_by_status"]["valid"], 1)
        self.assertEqual(report["reads_by_status"]["withdrawn"], 1)
        self.assertEqual(report["valid_and_available_reads"], 0)
        for status in ("available_before_decision", "missing_certificate_receipt",
                       "unknown_certificate", "missing_read_metadata"):
            self.assertEqual(report["certificate_availability_by_status"][status], 1)

    def test_receipt_schema_rejects_unpaired_duplicate_unknown_and_reversed(self):
        roster = "A,meter,A,current\n"
        scope = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:09Z\n"
        evidence = "A,2000-01-01T00:00:03Z,cert\n"
        decision = "A,2000-01-01T00:00:06Z,2000-01-01T00:00:06Z\n"
        received = "cert,2000-01-01T00:00:05Z,2000-01-01T00:00:05Z\n"
        for c, d in (
            (None, decision), (received, None), (received * 2, decision),
            (received, decision * 2), (received.replace("cert,", "unknown,"), decision),
            (received, decision.replace("A,", "B,")),
            (received.replace("05Z,", "07Z,"), decision),
            (received, decision.replace("06Z,", "07Z,")),
        ):
            checked = self.run_audit(roster, evidence, scope, certificate_receipts=c,
                                     decision_receipts=d)
            self.assertEqual(checked.returncode, 2, checked.stderr)
            self.assertEqual(checked.stdout, "")

    def test_interval_classifier_matches_every_feasible_integer_pair(self):
        module = run_path(str(Path(__file__).resolve().parents[1] /
                          "tools/preflight_rram_calibration_validity.py"))
        classify = module["certificate_asof"]
        intervals = [(x, y) for x in range(10) for y in range(x, 10)]
        count = 0
        for a, d in product(intervals, repeat=2):
            feasible = {i < j for i, j in product(range(a[0], a[1] + 1),
                                                  range(d[0], d[1] + 1))}
            expected = ({
                frozenset({True}): "available_before_decision",
                frozenset({False}): "not_available_before_decision",
                frozenset({True, False}): "ambiguous_availability",
            })[frozenset(feasible)]
            self.assertEqual(classify(a, d), expected)
            count += 1
        self.assertEqual(count, 3025)

    def test_historical_notice_separates_early_tie_overlap_missing_and_no_effect(self):
        def t(ns):
            return f"2000-01-01T00:00:05.{ns:09d}Z"

        roster = "".join(f"{key},meter,A,current\n" for key in "ABCDEFG")
        evidence = "".join(f"{key},{a},{b},{cert}\n" for key, a, b, cert in (
            ("A", t(0), t(0), "cert"), ("B", t(0), t(0), "cert"),
            ("C", t(0), t(0), "cert"), ("D", t(0), t(0), "unreceived"),
            ("E", "2000-01-01T00:00:01Z", "2000-01-01T00:00:01Z", "cert"),
            ("F", "2000-01-01T00:00:01Z", t(0), "cert"), ("G", t(0), t(0), "cert"),
        ))
        template = "{},meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:09Z\n"
        scopes = template.format("cert") + template.format("unreceived")
        withdrawals = f"cert,{t(0)}\nunreceived,{t(0)}\n"
        times = "".join(f"{c},2000-01-01T00:00:02Z,2000-01-01T00:00:02Z\n"
                        for c in ("cert", "unreceived"))
        decisions = "".join(f"{k},{t(lo)},{t(hi)}\n" for k, lo, hi in (
            ("A", 1, 2), ("B", 3, 3), ("C", 3, 5), ("D", 5, 5),
            ("E", 5, 5), ("F", 5, 5),
        ))
        base = dict(withdrawals=withdrawals, certificate_receipts=times, decision_receipts=decisions,
                    subsecond=True, by_interval=True)
        legacy = self.run_audit(roster, evidence, scopes, **base)
        result = self.run_audit(roster, evidence, scopes, **base,
                                withdrawal_receipts=f"cert,{t(3)},{t(4)}\n")
        self.assertEqual((legacy.returncode, result.returncode), (1, 1), result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual({k: report[k] for k in json.loads(legacy.stdout)}, json.loads(legacy.stdout))
        self.assertEqual(report["valid_and_available_reads"], 1)
        self.assertEqual(report["valid_and_available_asof_reads"], 3)
        self.assertEqual({k:v for k,v in report["withdrawal_notice_by_status"].items() if v}, {
            "known_before_decision":1, "not_known_before_decision":2, "ambiguous_notice":1,
            "missing_decision_receipt":1, "missing_withdrawal_receipt":1, "no_effect_on_read":1,
        })
        self.assertEqual({k:v for k,v in report["capture_validity_asof_by_status"].items() if v},
                         {"valid":3, "straddles_withdrawal":1, "indeterminate_withdrawal":3})

    def test_historical_gate_exit_and_malformed_receipts(self):
        roster = "A,meter,A,current\n"
        evidence = "A,2000-01-01T00:00:03Z,cert\n"
        scopes = "cert,meter,A,current,2000-01-01T00:00:01Z,2000-01-01T00:00:09Z\n"
        receipt = "cert,2000-01-01T00:00:05Z,2000-01-01T00:00:05Z\n"
        kwargs = dict(withdrawals="cert,2000-01-01T00:00:03Z\n",
                      decision_receipts="A,2000-01-01T00:00:04Z,2000-01-01T00:00:04Z\n",
                      certificate_receipts="cert,2000-01-01T00:00:02Z,2000-01-01T00:00:02Z\n")
        legacy = self.run_audit(roster, evidence, scopes, **kwargs)
        historical = self.run_audit(roster, evidence, scopes, **kwargs, withdrawal_receipts=receipt)
        self.assertEqual((legacy.returncode, historical.returncode), (1, 0))
        self.assertEqual(json.loads(historical.stdout)["reads_by_status"]["withdrawn"], 1)
        for options in (
            dict(kwargs, withdrawals=None, withdrawal_receipts=receipt),
            dict(withdrawals=kwargs["withdrawals"], withdrawal_receipts=receipt),
            dict(kwargs, withdrawal_receipts=receipt + receipt),
            dict(kwargs, withdrawal_receipts=receipt.replace("cert,", "bad,")),
            dict(kwargs, withdrawal_receipts=receipt.replace("05Z,", "06Z,")),
            dict(kwargs, withdrawal_receipts=receipt.replace("05Z,", "05.0000000001Z,"), subsecond=True),
        ):
            with self.subTest(options=options):
                result = self.run_audit(roster, evidence, scopes, **options)
                self.assertEqual((result.returncode, result.stdout), (2, ""))

    def test_historical_status_matches_pointwise_notice_decision_worlds(self):
        module = run_path(str(Path(__file__).resolve().parents[1] /
                              "tools/preflight_rram_calibration_validity.py"))
        classify = module["withdrawal_asof"]
        domains = [(lo, hi) for lo in range(10) for hi in range(lo, 10)]
        for notice, decision in product(domains, repeat=2):
            for retrospective, prior in (("withdrawn", "valid"),
                                         ("straddles_withdrawal", "straddles_validity"),
                                         ("valid", "valid")):
                expected = {retrospective if n < d else prior
                            for n, d in product(range(notice[0], notice[1] + 1),
                                                range(decision[0], decision[1] + 1))}
                self.assertEqual(set(classify(retrospective, prior, notice, decision)[1]), expected)
