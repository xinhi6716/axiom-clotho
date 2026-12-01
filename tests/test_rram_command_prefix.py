import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/rram_command_prefix.py"
SPEC = importlib.util.spec_from_file_location("command_prefix", TOOL)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def doc(items):
    return {"schema": "rram-command-prefix-v1",
            "events": [{"t": t, "v": v} for t, v in items]}


class CommandPrefix(unittest.TestCase):
    def test_exhaustive_independent_prefix_oracle(self):
        for tail in itertools.product((-2, -1, 0, 1, 2), repeat=5):
            v = (0, *tail)
            t = (0, 2, 3, 7, 10, 12)
            report = M.describe(doc(zip(t, v)))["events"]
            for i, row in enumerate(report):
                repeated = [v[k] for k in range(i) for _ in range(t[k + 1] - t[k])]
                self.assertEqual(int(row["signed_command_time_integral_ticks"]), sum(repeated))
                self.assertEqual(int(row["absolute_command_time_integral_ticks"]),
                                 sum(map(abs, repeated)))
                changes = [(j, 1 if v[j] > v[j - 1] else -1)
                           for j in range(1, i + 1) if v[j] != v[j - 1]]
                transitions = [p for p, a in enumerate(changes)
                               if p == 0 or a[1] != changes[p - 1][1]]
                self.assertEqual(row["direction"], changes[-1][1] if changes else 0)
                self.assertEqual(row["reversal_count"], max(0, len(transitions) - 1))
                self.assertEqual(row["time_in_direction_ticks"],
                                 t[i] - t[changes[transitions[-1]][0]] if transitions else None)

    def test_future_commands_cannot_change_prefix(self):
        events = [(0, -3), (5, 2), (8, 2), (9, -1)]
        a = M.describe(doc(events))["events"]
        b = M.describe(doc([*events[:3], (9, 2000), (10, -999)]))["events"]
        self.assertEqual(a[:3], b[:3])
        self.assertEqual(a[2]["signed_command_time_integral_ticks"], "-9")
        self.assertEqual(a[2]["time_in_direction_ticks"], 3)
        self.assertEqual(a[3]["reversal_count"], 1)
        self.assertEqual(a[3]["time_in_direction_ticks"], 0)

    def test_large_products_and_refuses_measured_columns(self):
        x = (1 << 53) - 1
        z = M.describe(doc([(0, x), (x, -x)]))["events"][-1]
        self.assertEqual(z["absolute_command_time_integral_ticks"], str(x * x))
        for events in [[], [(1, 2)], [(0, 1), (0, 2)], [(False, 0)], [(0, 1.0)]]:
            with self.assertRaises(ValueError):
                M.describe(doc(events))
        value = doc([(0, 1)])
        value["events"][0]["observed_current"] = "1"
        with self.assertRaises(ValueError):
            M.describe(value)

    def test_cli_hash_binds_read_bytes_and_dedups(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "schedule.json"
            raw = b'{"schema":"rram-command-prefix-v1","events":[{"t":0,"v":3},{"t":2,"v":1}]}'
            p.write_bytes(raw)
            cmd = [sys.executable, str(TOOL), str(p)]
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            report = json.loads(res.stdout)
            self.assertEqual(report["schedule_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(report["events"][1]["absolute_command_time_integral_ticks"], "6")
            p.write_bytes(raw.replace(b'"t":0', b'"t":0,"t":0'))
            bad = subprocess.run(cmd, check=False, capture_output=True, text=True)
            self.assertEqual((bad.returncode, bad.stdout), (2, ""))
