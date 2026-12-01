from fractions import Fraction
import hashlib
import importlib.util
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/rram_saturating_prefix.py"
SPEC = importlib.util.spec_from_file_location("rram_saturating_prefix", TOOL)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def recipe(steps, rails=(-3, 5)):
    return {"schema": "rram-saturating-prefix-v1", "rails": list(rails),
            "increments": list(steps)}


def direct(steps, initial, bottom, top):
    for step in steps:
        initial += step
        if initial < bottom:
            initial = bottom
        elif initial > top:
            initial = top
    return initial


class SaturatingPrefix(unittest.TestCase):
    def test_exact_fraction_oracle_every_prefix(self):
        rails = (-3, 5)
        for steps in product((-8, -3, 0, 2, 7), repeat=4):
            maps = M.describe(recipe(steps, rails))["prefix_maps"]
            for n, p in enumerate(maps):
                lo, hi = p["lower_image"], p["upper_image"]
                self.assertEqual(p["applied_steps"], n)
                self.assertEqual((lo, hi),
                                 tuple(direct(steps[:n], r, *rails) for r in rails))
                for j in range(-6, 11):
                    x = Fraction(j, 2)
                    y = min(hi, max(lo, x + int(p["shift"])))
                    self.assertEqual(y, direct(steps[:n], x, *rails))
                self.assertEqual(p["initial_state_erased"], lo == hi)

    def test_equal_net_dose_order_control_and_prefix_invariance(self):
        arms = []
        for steps in ((6, -6), (-6, 6)):
            trail = M.describe(recipe(steps, (0, 8)))["prefix_maps"]
            self.assertEqual(trail[:2], M.describe(recipe(steps[:1], (0, 8)))["prefix_maps"])
            arms.append(trail[-1])
        self.assertEqual([a["shift"] for a in arms], ["0", "0"])
        self.assertEqual([(a["lower_image"], a["upper_image"]) for a in arms], [(0, 2), (6, 8)])
        erased = M.describe(recipe((9, -2, 1), (0, 8)))["prefix_maps"]
        self.assertEqual([r["initial_state_erased"] for r in erased], [False, True, True, True])

    def test_bounded_schema_with_exact_large_accumulation(self):
        big = 2**53 - 1
        out = M.describe(recipe([big] * 20_000))["prefix_maps"][-1]
        self.assertEqual(int(out["shift"]), 20_000 * big)
        for bad in [recipe((True,)), recipe((1.0,)), recipe((2**53,)),
                    recipe((), (1, 1)), recipe([0] * 20_001),
                    {**recipe((1,)), "measured_current": []}]:
            with self.assertRaises(ValueError):
                M.describe(bad)

    def test_cli_hash_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "seq.json"
            raw = json.dumps(recipe((6, -6))).encode()
            path.write_bytes(raw)
            cmd = [sys.executable, str(TOOL), str(path)]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(out.stdout)["sequence_sha256"], hashlib.sha256(raw).hexdigest())
            path.write_bytes(b'{"schema":1,"schema":2}')
            bad = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual((bad.returncode, bad.stdout), (2, ""))
            self.assertIn("duplicate JSON key", bad.stderr)

    @unittest.skipUnless(hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO required")
    def test_fifo_does_not_wait(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fifo"
            os.mkfifo(path)
            bad = subprocess.run([sys.executable, str(TOOL), str(path)],
                                 timeout=3, capture_output=True, text=True, check=False)
            self.assertEqual((bad.returncode, bad.stdout), (2, ""))
            self.assertIn("regular file", bad.stderr)
