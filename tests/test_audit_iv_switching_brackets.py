import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

tool = Path(__file__).resolve().parents[1] / "tools/audit_iv_switching_brackets.py"
spec = importlib.util.spec_from_file_location("switch", tool)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def manifest(arr, side, voltages=("3", "2", "1", "0")):
    return {"schema": "iv-switching-brackets-v1", "threshold": "0",
            "trigger": side, "trajectories": [{"trajectory": "sample",
            "voltage": list(voltages),
            **{a: list(arr) for a in ("observed", "baseline", "candidate")}}]}


class SwitchingBrackets(unittest.TestCase):
    def test_all_completions(self):
        voltages = ("3", "2", "1", "0")
        for side, yes in (("at_or_above", {"0", "1"}), ("at_or_below", {"-1", "0"})):
            for a in itertools.product((None, "-1", "0", "1"), repeat=4):
                first = {next((j for j, x in enumerate(b) if x in yes), None)
                         for b in itertools.product(*[(x,) if x is not None else
                                                       ("-1", "1") for x in a])}
                want = {"state": "indeterminate_missing_prefix"}
                if first == {None}:
                    want = {"state": "no_sampled_crossing"}
                elif first == {0}:
                    want = {"state": "left_censored", "first_hit_voltage": "3"}
                elif len(first) == 1:
                    j = next(iter(first))
                    want = {"state": "bracketed", "previous_voltage": voltages[j - 1],
                            "first_hit_voltage": voltages[j]}
                got = m.audit(manifest(a, side))
                self.assertEqual(got["trajectories"][0]["observed"], want, (a, side))
                self.assertEqual(got["jointly_bracketed_trajectories"],
                                 int(want["state"] == "bracketed"))

    def test_missing_not_dropped_and_exact_decimal(self):
        r = manifest(["-1e-900", "0", None, None], "at_or_above")
        r["trajectories"][0]["candidate"] = ["-1", None, "1", None]
        o = m.audit(r)
        self.assertEqual(o["attempted_points"], 4)
        self.assertEqual(o["counts"]["observed"], {"bracketed": 1})
        self.assertEqual(o["jointly_bracketed_trajectories"], 0)
        self.assertEqual(o["counts"]["candidate"], {"indeterminate_missing_prefix": 1})

    def test_rejects_malformed_manifests(self):
        r = manifest(("0", "0", "0", "0"), "at_or_above")
        t = r["trajectories"][0]
        for field, value in [("voltage", ["3", "2", "02.0", "0"]),
                             ("voltage", ["3", "2", "4", "0"]),
                             ("baseline", [None]), ("candidate", ["0", 0, None, None]),
                             ("candidate", ["0", "NaN", None, None]),
                             ("trajectory", chr(0))]:
            with self.subTest(field=field, value=value):
                q = {**r, "trajectories": [{**t, field: value}]}
                with self.assertRaises(ValueError):
                    m.audit(q)
        with self.assertRaises(ValueError):
            m.audit({**r, "trajectories": [t, t]})
        with self.assertRaises(ValueError):
            m._unique([("a", 1), ("a", 2)])

    def test_cli_reports_exact_scope_and_no_partial_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "case.json"
            file.write_text(json.dumps(manifest(["1", "0", None, None], "at_or_below")),
                            encoding="utf-8")
            args = [sys.executable, str(tool), str(file)]
            r = subprocess.run(args, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(r.stdout)["jointly_bracketed_trajectories"], 1)
            file.write_text('{"schema":"wrong","schema":"wrong"}', encoding="utf-8")
            r = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("duplicate JSON key", r.stderr)

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO required")
    def test_cli_does_not_wait_for_a_fifo_writer(self):
        with tempfile.TemporaryDirectory() as d:
            fifo = Path(d) / "named-pipe"
            os.mkfifo(fifo)
            r = subprocess.run([sys.executable, str(tool), str(fifo)],
                               capture_output=True, text=True, timeout=3, check=False)
            self.assertEqual((r.returncode, r.stdout), (2, ""))
            self.assertIn("regular file", r.stderr)
