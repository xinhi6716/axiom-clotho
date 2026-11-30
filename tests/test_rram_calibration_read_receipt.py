from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.preflight_rram_calibration_validity import read_receipt_order

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "preflight_rram_calibration_validity.py"


class ReadReceiptTests(unittest.TestCase):
    def test_exhaustive_joint_order(self):
        # Endpoint and half ticks suffice: all constraints are comparison
        # orderings, with declared interval endpoints at integral ticks.
        bounds = tuple(combinations_with_replacement(range(5), 2))
        for capture, receipt, decision in product(bounds, repeat=3):
            domains = [range(2 * low, 2 * high + 1) for low, high in (capture, receipt, decision)]
            possible = {c <= r < d for c, r, d in product(*domains)}
            if possible == {True}:
                expected = "received_before_decision_after_capture"
            elif possible == {False}:
                expected = "impossible_read_receipt_order"
            else:
                expected = "ambiguous_read_receipt_order"
            self.assertEqual(read_receipt_order(capture, receipt, decision), expected,
                             (capture, receipt, decision))

    def test_real_cli_order_and_gate_composition(self):
        stamp = lambda nanos: f"2024-02-29T12:00:00.{nanos:09d}Z"
        with tempfile.TemporaryDirectory() as parent:
            def csv(name, header, rows):
                path = Path(parent) / f"{name}.csv"
                path.write_text(header + "\n" + "".join(",".join(row) + "\n" for row in rows),
                                encoding="utf-8")
                return str(path)
            key = "declared_private_synthetic_read"
            roster = csv("roster", "read_id,instrument,channel,measurand", [(key, "i", "c", "u")])
            evidence = csv("evidence", "read_id,capture_utc,certificate", [(key, stamp(7), "a")])
            certificates = csv("certificate", "certificate,instrument,channel,measurand,from_utc,until_utc",
                               [("a", "i", "c", "u", stamp(0), stamp(12))])
            available = csv("available", "certificate,available_earliest_utc,available_latest_utc",
                            [("a", stamp(1), stamp(1))])
            base = [sys.executable, "-I", str(TOOL), "--subsecond-utc", "--roster", roster,
                    "--evidence", evidence, "--certificates", certificates]

            def checked(cmd, code):
                r = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(r.returncode, code, r.stderr)
                self.assertNotIn(key, r.stdout + r.stderr)
                return json.loads(r.stdout) if r.stdout else None

            receipt_header = "read_id,received_earliest_utc,received_latest_utc"
            received = csv("received", receipt_header, [(key, stamp(4), stamp(9))])
            self.assertIsNone(checked(base + ["--read-receipts", received], 2))
            decisions = "read_id,decision_earliest_utc,decision_latest_utc"
            decision = csv("decision", decisions, [(key, stamp(7), stamp(7))])
            paired = base + ["--certificate-receipts", available, "--decision-receipts", decision]
            original = checked(paired, 0)
            report = checked(paired + ["--read-receipts", received], 1)
            self.assertEqual(report.pop("valid_and_available_with_received_read"), 0)
            self.assertEqual(report.pop("read_receipt_order_by_status")["impossible_read_receipt_order"], 1)
            self.assertEqual(report, original)

            csv("decision", decisions, [(key, stamp(10), stamp(10))])
            report = checked(paired + ["--read-receipts", received], 1)
            self.assertEqual(report["read_receipt_order_by_status"]["ambiguous_read_receipt_order"], 1)
            csv("received", receipt_header, [(key, stamp(7), stamp(9))])
            report = checked(paired + ["--read-receipts", received], 0)
            self.assertEqual(report["valid_and_available_with_received_read"], 1)
            csv("received", receipt_header, [])
            report = checked(paired + ["--read-receipts", received], 1)
            self.assertEqual(report["read_receipt_order_by_status"]["missing_read_receipt"], 1)

            # Historical withdrawal choice still determines the applicable
            # certificate status; read receipt alone cannot make it eligible.
            csv("received", receipt_header, [(key, stamp(7), stamp(9))])
            withdrawals = csv("w", "certificate,withdrawn_from_utc", [("a", stamp(7))])
            notices_header = "certificate,notice_earliest_utc,notice_latest_utc"
            notices = csv("n", notices_header, [("a", stamp(11), stamp(11))])
            history = paired + ["--withdrawals", withdrawals, "--withdrawal-receipts", notices,
                                "--read-receipts", received]
            report = checked(history, 0)
            self.assertEqual(report["valid_and_available_reads"], 0)
            self.assertEqual(report["valid_and_available_asof_reads"], 1)
            csv("n", notices_header, [("a", stamp(9), stamp(9))])
            report = checked(history, 1)
            self.assertEqual(report["valid_and_available_with_received_read"], 0)
            self.assertEqual(report["read_receipt_order_by_status"]["received_before_decision_after_capture"], 1)
