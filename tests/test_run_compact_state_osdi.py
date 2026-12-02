"""Check the OSDI command contract; optional real compiled smoke test."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / "tools/run_compact_state_osdi.py"
sys.path.insert(0, str(TOOL.parent))
from run_compact_state_osdi import DISCIPLINE, MODEL, deck, rows  # noqa: E402


class OSDIFixtureTest(unittest.TestCase):
    def test_source_roles_and_missing_load_control(self):
        positive, negative = deck(), deck(load=False)
        self.assertEqual(positive.replace("pre_osdi e0.osdi", ""), negative)
        self.assertIn("let idev = -i(vdrive)", positive)
        self.assertIn("Ne0 p 0 x e0m", positive)
        self.assertIn(".op", deck(dc=1))
        self.assertNotIn(" UIC", positive.upper())

    def test_static_and_dynamic_stamps_are_separate(self):
        state = [line.strip() for line in MODEL.splitlines() if "I(x,n) <+" in line]
        self.assertEqual(len(state), 2)
        self.assertEqual(sum("ddt(" in line for line in state), 1)
        self.assertFalse(any(line.endswith(";") for line in DISCIPLINE.splitlines()
                             if line.startswith(("nature ", "discipline "))))

    def test_raw_parser_rejects_swapped_names(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "result.txt"
            p.write_text("time v(p) v(x) idev\n3.02999999999999971e-3 1 2 3\n")
            self.assertEqual(rows(p, transient=True)[0][0], "3.02999999999999971e-3")
            p.write_text("time v(x) v(p) idev\n0 1 2 3\n")
            with self.assertRaises(ValueError):
                rows(p, transient=True)
            p.write_text("undocumented_scale v(p) v(x) idev\n0 1 2 3\n")
            with self.assertRaises(ValueError):
                rows(p, transient=False)

    def test_unpinned_compiler_is_refused_before_invocation(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "not-openvaf"
            p.write_text("#!/bin/sh\nexit 99\n")
            p.chmod(0o755)
            call = subprocess.run([sys.executable, str(TOOL), "--openvaf", str(p),
                                   "--ngspice", sys.executable], text=True, capture_output=True)
            self.assertEqual(call.returncode, 2)
            self.assertIn("digest mismatch", call.stderr)

    @unittest.skipUnless(os.getenv("CLOTHO_OPENVAF") and os.getenv("CLOTHO_NGSPICE"),
                         "optional pinned OpenVAF and ngspice paths not provided")
    def test_real_compiled_cli(self):
        call = subprocess.run([sys.executable, str(TOOL), "--openvaf", os.environ["CLOTHO_OPENVAF"],
                               "--ngspice", os.environ["CLOTHO_NGSPICE"]],
                              text=True, capture_output=True, timeout=120)
        self.assertEqual(call.returncode, 0, call.stderr + call.stdout)
        out = json.loads(call.stdout)
        self.assertEqual(out["osdi_abi"], [0, 3])
        self.assertEqual(out["missing_load_control"], "rejected")
        self.assertAlmostEqual(out["dc"][1]["current_a"], .002)
        self.assertEqual(len(out["cases"]), 3)
        self.assertTrue(all(x["passed"] for x in out["cases"]))
