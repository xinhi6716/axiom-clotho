"""CLI regression for sharp simultaneous reference-budget coverage envelopes."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"


class CoverageReferenceBudgetsTests(unittest.TestCase):
    def test_open_cells_singletons_and_permanent_faults(self):
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, body):
                p = Path(tmp) / name
                p.write_text(body, encoding="utf-8")
                return str(p), hashlib.sha256(p.read_bytes()).hexdigest()

            roster, digest = write("predictions", "device,slot,prediction\nA,1,-1\nB,1,1\n")
            readings, _ = write("readings", "device,slot,reading\nA,1,0\nB,1,0\n")
            common = [sys.executable, str(TOOL), roster, readings, "--roster-sha256", digest,
                      "--radius", "0", "--offset-low", "-1", "--offset-high", "1"]
            for grouped in (False, True):
                rows = ("reference,failure_unit,offset_lower,offset_upper\n"
                        "L,left,-1,-1\nR,right,1,1\nC,wide,-1,1\n"
                        "A,broken,-1,-1\nB,broken,1,1\n"
                        if grouped else "reference,offset_lower,offset_upper\nL,-1,-1\nR,1,1\nC,-1,1\n")
                refs, pin = write("refs", rows)
                args = common + ["--references", refs, "--references-sha256", pin]
                if grouped:
                    args.append("--grouped-fault-units")
                def run(*flags):
                    return subprocess.run(args + list(flags), text=True, capture_output=True, timeout=10)

                profile = run("--all-reference-budgets")
                self.assertEqual(profile.returncode, 0, profile.stderr)
                summary = json.loads(profile.stdout)
                rows = summary["reference_budget_profile"]
                first = 2 if grouped else 1
                self.assertEqual(summary["minimum_feasible_max_invalid"], first)
                self.assertEqual(rows[first]["covered_device_count_bounds"], [1, 1])
                self.assertEqual(rows[first+1]["covered_device_count_bounds"], [0, 1])
                self.assertEqual(rows[first+1]["witness_offsets_exact"], ["0", "-1"])
                self.assertNotIn("covered_device_count_bounds", rows[first-1])
                self.assertNotIn("witness_fault_counts", rows[first-1])
                self.assertEqual(rows[first]["witness_fault_counts"], [first, first])
                self.assertEqual(rows[first+1]["witness_fault_counts"], [first+1, first])
                self.assertEqual(rows[-1]["witness_fault_counts"], [first+1, first])
                for n, row in enumerate(rows):
                    fixed = run("--max-invalid", str(n))
                    if row["status"] == "EMPTY_REFERENCE_SUPPORT":
                        self.assertEqual(fixed.returncode, 2, fixed.stderr)
                    else:
                        self.assertEqual(fixed.returncode, 0, fixed.stderr)
                        self.assertEqual(json.loads(fixed.stdout)["covered_device_count_bounds"],
                                         row["covered_device_count_bounds"])
                self.assertEqual(run("--all-reference-budgets", "--max-invalid", "1").returncode, 2)
                self.assertEqual(run("--all-reference-budgets", "--witness-devices").returncode, 2)


    def test_ties_choose_fewer_faults_before_offset_and_both_kinds_replay(self):
        # Offset +1 needs no faults and covers all devices that -1 covers
        # (zero). A two-slot device is possible only at offset 0, and the
        # residuals prevent its ever being guaranteed.
        with tempfile.TemporaryDirectory() as tmp:
            def write(name, body):
                path = Path(tmp) / name
                raw = body.encode()
                path.write_bytes(raw)
                return str(path), hashlib.sha256(raw).hexdigest()

            roster, digest = write("pred.csv", "device,slot,prediction\nA,1,-1\nA,2,1\n")
            readings, _ = write("read.csv", "device,slot,reading\nA,1,0\nA,2,0\n")
            residuals, rpin = write("res.csv", "device,slot,residual_limit\nA,1,1\nA,2,1\n")
            certificates, cpin = write("refs.csv", "reference,offset_lower,offset_upper\nr,1,1\n")
            result = subprocess.run([sys.executable, str(TOOL), roster, readings,
                "--roster-sha256", digest, "--radius", "0", "--offset-low", "-1",
                "--offset-high", "1", "--references", certificates, "--references-sha256",
                cpin, "--residuals", residuals, "--residuals-sha256", rpin,
                "--all-reference-budgets"], text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)["reference_budget_profile"]
            self.assertEqual(report[0]["covered_device_count_bounds"], [0, 0])
            self.assertEqual(report[1]["covered_device_count_bounds"], [0, 1])
            self.assertEqual(report[1]["witness_offsets_exact"], ["1", "0"])
            self.assertEqual(report[1]["witness_fault_counts"], [0, 1])
            for row in report:
                for side, token in enumerate(row["witness_offsets_exact"]):
                    offset = Fraction(token)
                    self.assertEqual(row["witness_fault_counts"][side], int(offset != 1))
                    cover = 0 if side == 0 else int(abs(offset + 1) <= 1 and abs(offset - 1) <= 1)
                    self.assertEqual(row["covered_device_count_bounds"][side], cover)
