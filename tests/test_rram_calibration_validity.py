import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CalibrationValidityTest(unittest.TestCase):
    def run_audit(self, roster, evidence, scopes):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(Path(__file__).resolve().parents[1] /
                       "tools/preflight_rram_calibration_validity.py")]
            for option, fields, data in (
                ("roster", "read_id,instrument,channel,measurand", roster),
                ("evidence", "read_id,capture_utc,certificate", evidence),
                ("certificates", "certificate,instrument,channel,measurand,from_utc,until_utc", scopes),
            ):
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
