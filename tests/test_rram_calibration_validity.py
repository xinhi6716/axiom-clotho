import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CalibrationValidityTest(unittest.TestCase):
    def run_audit(self, roster, evidence, scopes, *, by_range=False, by_interval=False,
                  withdrawals=None):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).resolve().parents[1] /
                       "tools/preflight_rram_calibration_validity.py")]
            suffix = ",range" if by_range else ""
            if by_range:
                command.append("--require-recorded-range")
            if by_interval:
                command.append("--capture-time-bounds")
            capture = "capture_earliest_utc,capture_latest_utc" if by_interval else "capture_utc"
            for option, fields, data in (
                ("roster", "read_id,instrument,channel,measurand", roster),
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
