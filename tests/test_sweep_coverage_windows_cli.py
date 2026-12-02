"""Executable ordinal-window coverage checks."""

import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/check_sweep_coverage.py"
HEADER = ["sub_sweep_id", "first_ordinal", "last_ordinal"]
STATUSES = ("observed", "missing", "invalid", "unknown")


class WindowCoverage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.write("p.csv", ["sub_sweep_id", "expected_points", "termination"],
                   [("z", 8, "truncated"), ("a", 999999999, "completed")])

    def write(self, name, header, rows):
        with (self.root / name).open("w", encoding="utf8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    def samples(self, data):
        self.write("s.csv", ["sub_sweep_id", "ordinal", "current_status", "current_A"],
                   [(key, ordinal, status, "0" if status == "observed" else "")
                    for (key, ordinal), status in data.items()])

    def cli(self, *args):
        return subprocess.run([sys.executable, str(TOOL), "p.csv", "s.csv", *args],
                              cwd=self.root, capture_output=True, text=True, timeout=5)

    def test_dense_oracle_and_sparse_billion_scale(self):
        rng = random.Random(621)
        layouts = []
        rows = {}
        for track, hi in [("z", 8), ("a", 60)]:
            steps = list(range(1, hi + 1))
            rng.shuffle(steps)
            for k in steps:
                status = rng.choice((*STATUSES, None))
                if status is not None:
                    rows[track, k] = status
            windows = [(track, i, j) for i in range(1, hi + 1)
                       for j in range(i, hi + 1)]
            rng.shuffle(windows)
            layouts.extend(windows[:400])
        layouts.append(("a", 61, 999999999))
        rng.shuffle(layouts)
        self.samples(rows)
        self.write("w.csv", HEADER, layouts)
        digest = hashlib.sha256((self.root / "w.csv").read_bytes()).hexdigest()
        out = self.cli("--ordinal-windows", "w.csv", "--ordinal-windows-sha256", digest,
                       "--require-complete")
        self.assertEqual(out.returncode, 1, out.stderr)
        report = json.loads(out.stdout)
        self.assertEqual(report.pop("ordinal_windows_sha256"), digest)
        windows = report.pop("ordinal_windows")
        self.assertEqual(report, json.loads(self.cli().stdout))
        self.assertEqual(len(windows), len(layouts))
        for got, (track, lo, hi) in zip(windows, layouts):
            if hi == 999999999:
                counts = dict.fromkeys(STATUSES, 0)
            else:
                direct = [rows.get((track, i)) for i in range(lo, hi + 1)]
                counts = {status: direct.count(status) for status in STATUSES}
            n = hi - lo + 1
            present = sum(counts.values())
            self.assertEqual(got, {
                "sub_sweep_id": track, "first_ordinal": lo, "last_ordinal": hi,
                "expected_points": n, "rows_present": present, "ordinals_absent": n - present,
                "present_by_current_status": counts,
                "current_coverage_complete": counts["observed"] == n,
            })

    def test_complete_window_does_not_qualify_truncated_sweep(self):
        self.samples({("z", 1): "observed"})
        self.write("w.csv", HEADER, [("z", 1, 1)])
        out = self.cli("--ordinal-windows", "w.csv", "--require-complete")
        self.assertEqual(out.returncode, 1, out.stderr)
        report = json.loads(out.stdout)
        self.assertTrue(report["ordinal_windows"][0]["current_coverage_complete"])
        self.assertFalse(report["sub_sweeps"][0]["eligible_for_complete_sweep_scoring"])

    def test_complete_window_gate_is_independent_and_requires_pinned_roster(self):
        self.write("w.csv", HEADER, [("z", 1, 2)])
        digest = hashlib.sha256((self.root / "w.csv").read_bytes()).hexdigest()
        gate = "--require-complete-ordinal-windows"
        declaration = ("--ordinal-windows", "w.csv", "--ordinal-windows-sha256", digest)
        for status in (*STATUSES, None):
            with self.subTest(status=status):
                data = {("z", 1): "observed", ("z", 8): "missing"}
                if status is not None:
                    data["z", 2] = status
                self.samples(data)
                result = self.cli(*declaration, gate)
                self.assertEqual(result.returncode, 0 if status == "observed" else 1, result.stderr)
                report = json.loads(result.stdout)
                self.assertIs(report.pop("all_ordinal_windows_current_complete"), status == "observed")
                self.assertFalse(report["sub_sweeps"][0]["eligible_for_complete_sweep_scoring"])
                self.assertEqual(report, json.loads(self.cli(*declaration).stdout))
                self.assertEqual(self.cli(*declaration, gate, "--require-complete").returncode, 1)
        for flags in ((gate,), (gate, "--ordinal-windows", "w.csv")):
            result = self.cli(*flags)
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertIn("requires --ordinal-windows and --ordinal-windows-sha256", result.stderr)
        self.write("w.csv", HEADER, [("z", 1, 1)])
        result = self.cli(*declaration, gate)
        self.assertEqual((result.returncode, result.stdout), (2, ""))
        self.assertIn("windows SHA-256 mismatch", result.stderr)

    def test_window_fraction_is_exact_pinned_and_not_pooled_over_overlaps(self):
        self.write("p.csv", ["sub_sweep_id", "expected_points", "termination"],
                   [("z", 8, "completed")])
        self.samples({("z", k): ("missing" if k == 4 else "observed")
                      for k in (1, 2, 3, 4, 7, 8)})
        self.write("w.csv", HEADER, [("z", 2, 4), ("z", 7, 8), ("z", 3, 6)])
        digest = hashlib.sha256((self.root / "w.csv").read_bytes()).hexdigest()
        decl = ("--ordinal-windows", "w.csv", "--ordinal-windows-sha256", digest)
        gate = "--min-ordinal-window-current-fraction"
        self.assertEqual(self.cli(*decl, "--min-qualified-current-fraction", "5/8").returncode, 0)
        r = self.cli(*decl, gate, "2/3")
        self.assertEqual(r.returncode, 1, r.stderr)
        report = json.loads(r.stdout)
        self.assertEqual(report.pop("below_minimum_ordinal_window_current_fraction"),
                         [{"sub_sweep_id": "z", "first_ordinal": 3, "last_ordinal": 6}])
        self.assertEqual(report.pop("minimum_ordinal_window_current_fraction"),
                         {"numerator": 2, "denominator": 3})
        self.assertEqual(report, json.loads(self.cli(*decl).stdout))
        self.assertEqual(self.cli(*decl, gate, "1/4").returncode, 0)
        self.assertEqual(self.cli(*decl, gate, "1/4", "--require-complete-ordinal-windows").returncode, 1)
        for flags in ((gate, "1/4"), (gate, "1/4", "--ordinal-windows", "w.csv"),
                      (*decl, gate, "2/1"), (*decl, gate, "1/0")):
            result = self.cli(*flags)
            self.assertEqual((result.returncode, result.stdout), (2, ""))
        self.write("w.csv", HEADER, [("z", 2, 4)])
        self.assertEqual(self.cli(*decl, gate, "1/4").returncode, 2)

    def test_bad_inputs_and_changed_window_hash(self):
        self.samples({})
        for records in ([], [("unknown", 1, 2)], [("z", 2, 1)], [("z", 0, 1)],
                        [("z", 1, 9)], [("z", 1, 1), ("z", 1, 1)]):
            self.write("w.csv", HEADER, records)
            out = self.cli("--ordinal-windows", "w.csv")
            self.assertEqual((out.returncode, out.stdout), (2, ""), out.stderr)
        self.write("w.csv", HEADER, [("z", 1, 1)])
        digest = hashlib.sha256((self.root / "w.csv").read_bytes()).hexdigest()
        self.write("w.csv", HEADER, [("z", 1, 2)])
        for args in (("--ordinal-windows", "w.csv", "--ordinal-windows-sha256", digest),
                     ("--ordinal-windows-sha256", digest)):
            out = self.cli(*args)
            self.assertEqual((out.returncode, out.stdout), (2, ""), out.stderr)
