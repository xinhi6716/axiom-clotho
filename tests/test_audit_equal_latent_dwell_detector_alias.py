from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_equal_latent_dwell_detector_alias import evaluate


def case(short="113/1000", long="257/1000", sbox=None, lbox=None, **extra):
    return dict(common_false_negative="1/20",
                observed_positive={"short": short, "long": long},
                false_positive={"short": sbox or ["1/50", "1/50"],
                                "long": lbox or ["3/20", "21/100"]}, **extra)


class EqualDwellAliasTests(unittest.TestCase):
    def check_witness(self, spec, report, key, bound):
        w = report[key]
        p = F(w["common_latent"])
        self.assertTrue(F(report["common_latent_interval"][0]) <= p
                        <= F(report["common_latent_interval"][1]))
        for arm in ("short", "long"):
            a = F(w["false_positive"][arm])
            lo, hi = map(F, spec["false_positive"][arm])
            self.assertTrue(lo <= a <= hi)
            self.assertEqual((1-p)*a + p*(1-F(spec["common_false_negative"])),
                             F(spec["observed_positive"][arm]))
        self.assertEqual(F(w["false_positive"]["long"])-F(w["false_positive"]["short"]),
                         F(bound))

    def test_frozen_like_alias(self):
        spec = case()
        r = evaluate(spec)
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(r["common_latent_interval"], ["1/10", "1/10"])
        self.assertEqual(r["long_minus_short_false_positive_interval"], ["4/25", "4/25"])
        self.check_witness(spec, r, "minimum_witness", "4/25")

    def test_signed_extremes_and_optional_latent_range(self):
        p = case("1/5", "1/10", [0, "1/3"], [0, "1/3"],
                 common_latent=[0, "1/20"])
        r = evaluate(p)
        self.assertEqual(r["common_latent_interval"], ["0", "1/20"])
        self.assertEqual(r["long_minus_short_false_positive_interval"], ["-2/19", "-1/10"])
        self.check_witness(p, r, "minimum_witness", "-2/19")
        self.check_witness(p, r, "maximum_witness", "-1/10")

    def test_equal_observed_rates(self):
        p = case("1/5", "1/5", [0, "1/3"], [0, "1/3"])
        r = evaluate(p)
        self.assertEqual(r["long_minus_short_false_positive_interval"], ["0", "0"])
        self.assertFalse(r["all_event_singular"])

    def test_singular_all_events_and_incompatible_arm(self):
        p = case("19/20", "19/20", ["1/10", "1/5"], ["1/5", "3/10"])
        r = evaluate(p)
        self.assertTrue(r["all_event_singular"])
        self.assertEqual(r["common_latent_interval"], ["1", "1"])
        self.assertEqual(r["long_minus_short_false_positive_interval"], ["0", "1/5"])
        self.check_witness(p, r, "minimum_witness", "0")
        self.check_witness(p, r, "maximum_witness", "1/5")
        p["observed_positive"]["short"] = "9/10"
        r = evaluate(p)
        self.assertEqual(r["status"], "HOLD")
        self.assertIsNone(r["common_latent_interval"])

    def test_closed_boundaries_and_validation(self):
        self.assertEqual(evaluate(case(common_latent=[0, "1/11"]))["status"], "HOLD")
        self.assertEqual(evaluate(case(common_latent=[0, "1/10"]))["status"], "PASS")
        for p in (case(sbox=["9/10", "19/20"]), case(common_latent=[1,0]),
                  case(short=0.35), case(long="1.001"), case(not_declared=True)):
            with self.assertRaises(ValueError):
                evaluate(p)

    def test_cli_exact_external_pin_and_duplicate_rejection(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_equal_latent_dwell_detector_alias.py"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"case.json"
            raw = json.dumps(case()).encode()
            path.write_bytes(raw)
            cmd = [sys.executable, str(script), str(path), "--expected-spec-sha256"]
            r = subprocess.run(cmd+[sha256(raw).hexdigest()], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout)["status"], "PASS")
            self.assertEqual(subprocess.run(cmd+["0"*64], capture_output=True).returncode, 2)
            raw = b'{"common_false_negative":0,"common_false_negative":1}'
            path.write_bytes(raw)
            self.assertEqual(subprocess.run(cmd+[sha256(raw).hexdigest()], capture_output=True).returncode, 2)
