from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.evaluate_within_device_dwell_flag_pairs import evaluate


PLAN = {"devices": {"d1": ["a"], "d2": ["b", "c", "d"]}}


def row(device, short, long):
    return {"device": device, "short": short, "long": long}


class DwellPairs(unittest.TestCase):
    def test_device_pooling_reverses_conclusion(self):
        r = evaluate(PLAN, {"pairs": {
            "a": row("d1", 0, 1), "b": row("d2", 1, 0),
            "c": row("d2", 1, 0), "d": row("d2", 0, 0),
        }})
        self.assertEqual(r["status"], "COMPLETE")
        self.assertEqual(r["equal_device_long_minus_short_bounds"], ["1/6", "1/6"])
        self.assertEqual(r["pooled_pair_long_minus_short_bounds"], ["-1/4", "-1/4"])
        self.assertTrue(r["uniform_estimand_conflict"])
        self.assertEqual(r["devices"]["d2"]["discordance"],
                         {"short_only": 2, "long_only": 0, "both_no": 1, "both_yes": 0})

    def test_retains_empty_and_unilateral_missing(self):
        r = evaluate(PLAN, {"pairs": {"a": row("d1", 0, None),
                                     "b": row("d2", None, 0),
                                     "c": row("d2", None, None)}})
        self.assertEqual(r["status"], "INCOMPLETE")
        self.assertEqual(r["planned_pairs"], 4)
        self.assertEqual(r["complete_pairs"], 0)
        self.assertEqual(r["equal_device_long_minus_short_bounds"], ["-1/2", "5/6"])
        self.assertEqual(r["pooled_pair_long_minus_short_bounds"], ["-3/4", "3/4"])
        details = r["devices"]["d2"]["pairs"]
        self.assertFalse(details["d"]["evidence_present"])
        self.assertTrue(details["c"]["evidence_present"])
        self.assertEqual(details["d"]["long_minus_short_bounds"], ["-1", "1"])

    def test_sharp_bounds_against_binary_completions(self):
        plan = {"devices": {"d1": ["a"], "d2": ["b", "c"]}}
        for states in product((0, 1, None), repeat=6):
            pairs = {p: row(device, *states[2*i:2*i+2])
                     for i, (p, device) in enumerate((("a", "d1"), ("b", "d2"), ("c", "d2")))}
            choices = [(0, 1) if s is None else (s,) for s in states]
            candidates = [(v[1]-v[0], v[3]-v[2], v[5]-v[4]) for v in product(*choices)]
            macro = [F(a, 2) + F(b+c, 4) for a,b,c in candidates]
            pooled = [F(sum(v), 3) for v in candidates]
            r = evaluate(plan, {"pairs": pairs})
            self.assertEqual(list(map(F, r["equal_device_long_minus_short_bounds"])),
                             [min(macro), max(macro)])
            self.assertEqual(list(map(F, r["pooled_pair_long_minus_short_bounds"])),
                             [min(pooled), max(pooled)])

    def test_rejects_unfrozen_or_misattributed_inputs(self):
        for bad in ({"a": row("d2", 0, 1)}, {"extra": row("d2", 0, 1)},
                    {"a": row("d1", True, 1)}, {"a": row("d1", 0.0, 1)},
                    {"a": {"device": "d1", "short": 1}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate(PLAN, {"pairs": bad})
        for bad in ({"d1": ["a"], "d2": ["a"]}, {"d": ["unknown"]},
                    {"d": []}, {"d": ["a"] * 4097}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate({"devices": bad}, {"pairs": {}})

    def test_cli_sha_pins_and_duplicate_validation(self):
        tool = Path(__file__).resolve().parents[1]/"tools/evaluate_within_device_dwell_flag_pairs.py"
        with tempfile.TemporaryDirectory() as d:
            p, e = Path(d)/"plan", Path(d)/"evidence"
            def put(path, data):
                path.write_bytes(data)
                return sha256(data).hexdigest()
            h1 = put(p, json.dumps(PLAN).encode())
            h2 = put(e, b'{"pairs":{}}')
            def run(check=h2):
                return subprocess.run([sys.executable, str(tool), str(p), str(e),
                                       "--expected-plan-sha256", h1, "--expected-evidence-sha256",
                                       check], capture_output=True, text=True)
            valid = run()
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(valid.stdout)["equal_device_long_minus_short_bounds"],
                             ["-1", "1"])
            self.assertNotEqual(run("0"*64).returncode, 0)
            bad_hash = put(e, b'{"pairs":{"a":{"device":"d1","short":0,"short":1,"long":1}}}')
            self.assertNotEqual(run(bad_hash).returncode, 0)
