from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_terminal_voltage_role_lineage import audit


def digest(raw):
    return sha256(raw).hexdigest()


class TerminalVoltageRoleLineage(unittest.TestCase):
    def setUp(self):
        self.command = b"time_s,Vd\n0,.2\n"
        self.terminal = b"time_s,voltage\n0,.1\n"
        self.plan = {
            "trace_id": "run-42", "command": {
                "kind": "SOURCE_SETPOINT", "channel": "SMU1", "path": "DUT-FORCE",
                "column": "Vd", "sha256": digest(self.command),
            }, "terminal": {
                "kind": "INDEPENDENT_VOLTAGE_MONITOR", "channel": "PROBE1",
                "path": "DUT-SENSE", "column": "voltage", "sha256": digest(self.terminal),
            },
        }

    def run_audit(self, *, receipt=None, plan=None, command=None, terminal=None, pin=None):
        plan = self.plan if plan is None else plan
        receipt = plan if receipt is None else receipt
        raw = json.dumps(plan).encode()
        if not isinstance(receipt, bytes):
            receipt = json.dumps(receipt).encode()
        return audit(raw, receipt, self.command if command is None else command,
                     self.terminal if terminal is None else terminal,
                     expected_plan_sha256=digest(raw) if pin is None else pin)

    def test_lineage_does_not_interpret_values_or_voltage_difference(self):
        result = self.run_audit()
        self.assertEqual(result["status"], "DECLARED_ROLE_LINEAGE_MATCH")
        self.assertEqual(result["scope"], "NO_ELECTRICAL_CORRECTNESS_OR_CLOCK_VERIFICATION")
        self.assertEqual(result["terminal"]["sha256"], digest(self.terminal))
        same_value_terminal = self.terminal.replace(b".1", b".2")
        self.plan["terminal"]["sha256"] = digest(same_value_terminal)
        self.assertEqual(self.run_audit(terminal=same_value_terminal)["status"],
                         "DECLARED_ROLE_LINEAGE_MATCH")

    def test_relabels_do_not_survive_unmodified_frozen_plan(self):
        for field, value in (("kind", "SOURCE_SETPOINT"), ("path", "NEW-SENSE"),
                             ("channel", "PROBE2"), ("column", "Vd"),
                             ("sha256", "a" * 64)):
            receipt = deepcopy(self.plan)
            receipt["terminal"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_audit(receipt=receipt)
        receipt = deepcopy(self.plan)
        receipt["trace_id"] = "run-43"
        with self.assertRaisesRegex(ValueError, "trace ID differs"):
            self.run_audit(receipt=receipt)

    def test_identical_streams_paths_and_channels_are_not_independent(self):
        for field in ("path", "channel", "sha256"):
            plan = deepcopy(self.plan)
            plan["terminal"][field] = plan["command"][field].lower()
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"distinct {field}"):
                self.run_audit(plan=plan)

    def test_plan_pin_and_actual_stream_hashes(self):
        with self.assertRaisesRegex(ValueError, "plan SHA-256"):
            self.run_audit(pin="f" * 64)
        with self.assertRaisesRegex(ValueError, "terminal CSV bytes"):
            self.run_audit(terminal=self.command)
        with self.assertRaisesRegex(ValueError, "command CSV bytes"):
            self.run_audit(command=self.terminal)

    def test_complete_schema_and_duplicate_json_members(self):
        for junk in ({}, {"trace_id": "run-42", "command": self.plan["command"]},
                     b'{"trace_id":"run-42","trace_id":"run-42"}'):
            with self.subTest(junk=junk), self.assertRaises(ValueError):
                self.run_audit(receipt=junk)

    def test_reject_missing_ambiguous_column_and_empty_data_even_when_bytes_pinned(self):
        for raw in (b"time_s,Setpoint\n0,.2\n", b"voltage,Voltage\n.1,.2\n",
                    b"voltage, voltage\n.1,.2\n", b"voltage\n", b"time_s,voltage\n0,\n"):
            plan = deepcopy(self.plan)
            plan["terminal"]["sha256"] = digest(raw)
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "selected column"):
                self.run_audit(plan=plan, terminal=raw)

    def test_end_to_end_cli_fails_closed_without_positive_json(self):
        tool = Path(__file__).resolve().parents[1] / "tools/audit_terminal_voltage_role_lineage.py"
        raw = json.dumps(self.plan).encode()
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / str(i) for i in range(4)]
            for path, content in zip(paths, (raw, raw, self.command, self.terminal), strict=True):
                path.write_bytes(content)
            args = [sys.executable, str(tool), *map(str, paths), "--expected-plan-sha256", digest(raw)]
            ok = subprocess.run(args, capture_output=True, check=True)
            self.assertEqual(json.loads(ok.stdout)["status"], "DECLARED_ROLE_LINEAGE_MATCH")
            paths[3].write_bytes(self.command)
            blocked = subprocess.run(args, capture_output=True, check=False)
            self.assertEqual(blocked.returncode, 2)
            self.assertIn(b"lineage HOLD", blocked.stderr)
            self.assertEqual(blocked.stdout, b"")


if __name__ == "__main__":
    unittest.main()
