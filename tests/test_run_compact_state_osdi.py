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
from run_compact_state_osdi import AC_FREQS, DISCIPLINE, MODEL, deck, read_ac, rows  # noqa: E402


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

    def test_ac_parser_requires_exact_components_frequencies_and_phase(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "result.txt"
            header = "frequency v(p) v(p) v(x) v(x) idev idev"
            def write(transform):
                lines = []
                for f, ratio in zip(AC_FREQS, (.1, 1, 10)):
                    h = 1 / complex(1, ratio)
                    y = .002 + .001 * h
                    values = transform([f, 1, 0, h.real, h.imag, y.real, y.imag])
                    lines.append(" ".join(map(str, values)))
                p.write_text(header + "\n" + "\n".join(lines) + "\n")
            write(lambda v: v)
            self.assertTrue(all(x["passed"] for x in read_ac(p, 1)))
            write(lambda v: v[:4] + [-v[4], v[5], -v[6]])
            self.assertFalse(any(x["passed"] for x in read_ac(p, 1)))
            write(lambda v: v[:6])  # missing quadrature, not a zero
            with self.assertRaisesRegex(ValueError, "row shape"):
                read_ac(p, 1)
            write(lambda v: [2*v[0], *v[1:]])
            with self.assertRaisesRegex(ValueError, "frequency"):
                read_ac(p, 1)
            write(lambda v: [*v[:6], float("nan")])
            with self.assertRaisesRegex(ValueError, "non-finite"):
                read_ac(p, 1)
            write(lambda v: v)
            p.write_text(p.read_text().replace("v(x) v(x)", "v(p) v(p)"))
            with self.assertRaisesRegex(ValueError, "header"):
                read_ac(p, 1)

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
        self.assertEqual([x["bias_v"] for x in out["ac"]], [0, 1])
        y0 = out["ac"][0]["points"][1]["admittance_s"]
        y1 = out["ac"][1]["points"][1]["admittance_s"]
        self.assertAlmostEqual(y0[0], .001)
        self.assertAlmostEqual(y0[1], 0)
        self.assertAlmostEqual(y1[0], .0025)
        self.assertAlmostEqual(y1[1], -.0005)
        controls = out["stamp_controls"]
        self.assertTrue(all(c["passed"] for c in controls.values()))
        self.assertEqual(len({out["plugin_sha256"], *(c["plugin_sha256"] for c in controls.values())}), 3)
        self.assertFalse(controls["missing_static"]["dc"]["passed"])
        self.assertTrue(controls["missing_dynamic"]["dc"]["passed"])
        self.assertTrue(all(not p["passed"] for p in controls["missing_dynamic"]["ac"]))
        self.assertEqual(len(out["cases"]), 3)
        self.assertTrue(all(x["passed"] for x in out["cases"]))
