"""Check the actual analytic fixture/trace CLI against independent integration."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools/check_compact_state_reference.py"
PWL = ((0., 0.), (.00001, 1.), (.00101, 1.), (.00102, 0.),
       (.00202, 0.), (.00203, 1.), (.00303, 1.))


def rk4_trace():
    """Independent numerical integration on uniform substeps within each edge."""
    x = 0.
    yield (0., 0., 0., 0.)
    for (t0, v0), (t1, v1) in zip(PWL, PWL[1:]):
        n = 400
        h = (t1 - t0) / n
        for j in range(n):
            a = v0 + (v1 - v0) * j/n
            b = v0 + (v1 - v0) * (j+1)/n
            m = (a+b)/2
            k1 = 1e3*(a-x)
            k2 = 1e3*(m-x-h*k1/2)
            k3 = 1e3*(m-x-h*k2/2)
            k4 = 1e3*(b-x-h*k3)
            x += h/6*(k1+2*k2+2*k3+k4)
            t = t1 if j == n-1 else t0+h*(j+1)
            yield (t, b, x, b*.001*(1+x))


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)],
                          text=True, capture_output=True)


class CompactStateReferenceTest(unittest.TestCase):
    def trace_run(self, rows, *args):
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.csv"
            with trace.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "drive_v", "state_v", "current_a"))
                writer.writerows(rows)
            return run(trace, *args)

    def test_reference_and_independent_sampled_trace(self):
        out = run()
        self.assertEqual(out.returncode, 0, out.stderr)
        fixture = json.loads(out.stdout)
        self.assertEqual(fixture["dc_checks"][-1], [1., 1., .002])
        dwell = fixture["breakpoints"][4]
        self.assertEqual(dwell[-1], 0.)
        self.assertAlmostEqual(dwell[-2], .23272520112357575)
        out = self.trace_run(rk4_trace(), "--max-error-v", "1e-10",
                             "--max-error-a", "1e-13")
        self.assertEqual(out.returncode, 0, out.stderr + out.stdout)
        self.assertEqual(json.loads(out.stdout)["samples"], 2401)

    def test_same_drive_wrong_current_sign_and_wrong_state(self):
        rows = list(rk4_trace())
        out = self.trace_run([(t, v, x, -i) for t, v, x, i in rows])
        self.assertEqual(out.returncode, 1)
        errors = json.loads(out.stdout)["largest_error"]
        self.assertGreater(errors["current_a"]["error"], .001)
        self.assertLess(errors["state_v"]["error"], 1e-10)
        rows[1600] = (*rows[1600][:2], 0., rows[1600][3])
        out = self.trace_run(rows)
        self.assertEqual(out.returncode, 1)
        self.assertGreater(json.loads(out.stdout)["largest_error"]["state_v"]["error"], .2)

    def test_incomplete_reordered_nonfinite_and_oversparse_traces_rejected(self):
        rows = list(rk4_trace())
        variants = [rows[:1], rows[1:], [rows[0], rows[0], *rows[1:]],
                    [rows[0], *rows[410:]], [(0., 0., float("nan"), 0.)]]
        for variant in variants:
            with self.subTest(size=len(variant)):
                self.assertEqual(self.trace_run(variant).returncode, 2)
        self.assertEqual(run("--max-gap-s", "inf").returncode, 2)
