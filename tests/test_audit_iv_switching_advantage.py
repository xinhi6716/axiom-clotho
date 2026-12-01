from fractions import Fraction
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parents[1] / "tools"
TOOL = TOOLS / "audit_iv_switching_advantage.py"
sys.path.insert(0, str(TOOLS))
try:
    import audit_iv_switching_advantage as m
finally:
    sys.path.pop(0)


class SwitchingAdvantage(unittest.TestCase):
    def test_breakpoint_oracle(self):
        q = [Fraction(i, 3) for i in range(-8, 9)]
        n = 0
        for lo, hi, b, c in product(q, repeat=4):
            if lo > hi:
                continue
            curve = [abs(x - b) - abs(x - c) for x in (lo, hi, b, c)
                     if lo <= x <= hi]
            self.assertEqual(m._bounds(lo, hi, b, c), (min(curve), max(curve)))
            n += 1
        self.assertEqual(n, 44217)

    def test_ambiguity_touching_tie_and_missing(self):
        def row(name, bracket, b, c):
            return dict(trajectory=name, observed_bracket=bracket, baseline=b, candidate=c)
        manifest = dict(schema=m._SCHEMA, trajectories=[
            row("flip", ["0", "3"], "1", "2"),
            row("plus", ["2", "3"], "1", "2"),
            row("minus", ["0", "1"], "1", "2"),
            row("touch", ["1.5", "2"], "1", "2"),
            row("tie", ["1.5", "1.5"], "1", "2"),
            row("missing", None, "1", None),
            row("tiny", ["0", "0"], "2e-900", "1e-900"),
        ])
        out = m.audit(manifest)
        self.assertEqual(out["attempted_trajectories"], 7)
        self.assertEqual(out["jointly_comparable_trajectories"], 6)
        self.assertEqual(out["counts"], {"strict_order_not_identified": 2,
                                         "candidate_strictly_better": 2,
                                         "baseline_strictly_better": 1,
                                         "exact_tie": 1, "unavailable": 1})
        self.assertEqual([(r["advantage_lower"], r["advantage_upper"])
                          for r in out["trajectories"][:6]],
                         [("-1", "1"), ("1", "1"), ("-1", "-1"),
                          ("0", "1"), ("0", "0"), (None, None)])
        self.assertTrue(out["trajectories"][5]["missing_observed_bracket"])
        self.assertFalse(out["trajectories"][5]["missing_baseline"])
        self.assertTrue(out["trajectories"][5]["missing_candidate"])
        self.assertEqual(Fraction(out["trajectories"][6]["advantage_lower"]),
                         Fraction(1, 10**900))

    def test_input_validation(self):
        row = dict(trajectory="t", observed_bracket=["1", "1.01"],
                   baseline="1", candidate="2")
        def audit(rows):
            return m.audit(dict(schema=m._SCHEMA, trajectories=rows))
        for override in ({"observed_bracket": ["2", "1"]},
                         {"observed_bracket": ["0"]}, {"baseline": 1},
                         {"candidate": "NaN"}, {"candidate": "1e1000"},
                         {"trajectory": chr(0)}, {"spare": None}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                audit([{**row, **override}])
        for invalid in ([], [row, row]):
            with self.assertRaises(ValueError):
                audit(invalid)

    def test_cli_complete_or_no_partial_report(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "input.json"
            path.write_text(json.dumps(dict(schema=m._SCHEMA, trajectories=[
                dict(trajectory="t", observed_bracket=["0", "0.5"],
                     baseline="0", candidate="0.5")])), encoding="utf-8")
            cmd = [sys.executable, str(TOOL), str(path)]
            r = subprocess.run(cmd, capture_output=True, text=True, check=True)
            row = json.loads(r.stdout)["trajectories"][0]
            self.assertEqual((row["advantage_lower"], row["advantage_upper"]),
                             ("-1/2", "1/2"))
            path.write_text('{"schema":"duplicate","schema":"duplicate"}',
                            encoding="utf-8")
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("duplicate JSON key", r.stderr)

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"),
                         "POSIX FIFO required")
    def test_cli_rejects_fifo(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "fifo"
            os.mkfifo(path)
            r = subprocess.run([sys.executable, str(TOOL), str(path)], timeout=3,
                               capture_output=True, text=True, check=False)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("regular file", r.stderr)
