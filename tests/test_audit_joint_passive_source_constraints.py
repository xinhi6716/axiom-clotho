import copy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_joint_passive_source_constraints as audit


IDS = (("a"*64), ("b"*64), ("c"*64))
ROWS = ([1, 1, 0], [0, 1, 1], [1, 0, 1])


def packet(value):
    raw = json.dumps(value, sort_keys=True).encode()
    return raw, sha256(raw).hexdigest()


def run(plan, observed):
    return audit.audit(*packet(plan), *packet(observed))


def case():
    p = {"context_sha256": "0"*64,
         "primitives": [{"name": name, "bounds": ["-1/2", "1/2"]} for name in "xyz"],
         "receipt_rows": dict(zip(IDS, copy.deepcopy(ROWS))),
         "target": {"signed_row": [1, 1, 1], "observed": "7/8",
                    "independent_residual_bounds": ["-1/16", "1/16"]}}
    r = {"context_sha256": p["context_sha256"],
         "observations": {k: {"signed_row": list(row), "bounds": ["-1/2", "1/2"]}
                          for k, row in zip(IDS, ROWS)}}
    return p, r


class JointPassiveAudit(unittest.TestCase):
    def test_joint_signed_constraints_can_certify_when_any_pair_cannot(self):
        p, r = case()
        full = run(p, r)
        self.assertEqual(full["status"], "PASS")
        self.assertEqual(full["direction"], "POSITIVE")
        self.assertEqual(full["coupled_error_bounds"], ["-3/4", "3/4"])
        self.assertEqual(full["contrast_bounds"], ["1/16", "27/16"])
        for key, s in (("witness_lo", "-1/4"), ("witness_hi", "1/4")):
            self.assertEqual(full[key], dict.fromkeys("xyz", s))

        for deleted in IDS:
            pp, rr = copy.deepcopy((p, r))
            del pp["receipt_rows"][deleted]
            del rr["observations"][deleted]
            u = run(pp, rr)
            self.assertEqual(u["coupled_error_bounds"], ["-1", "1"])
            self.assertEqual(u["contrast_bounds"][0], "-3/16")
            self.assertEqual(u["status"], "HOLD")

    def test_orientation_and_context_must_match_before_any_scoring(self):
        p, r = case()
        r["observations"][IDS[-1]]["signed_row"] = [1, 0, -1]
        reported = run(p, r)
        self.assertEqual(reported["signed_row_mismatches"], [IDS[-1]])
        self.assertNotIn("contrast_bounds", reported)
        p["receipt_rows"][IDS[-1]] = [1, 0, -1]
        self.assertEqual(run(p, r)["contrast_bounds"][0], "-3/16")
        self.assertEqual(run(p, r)["status"], "HOLD")

        old = r["observations"].pop(IDS[-1])
        r["observations"]["3"*64] = old
        r["context_sha256"] = "5"*64
        mismatch = run(p, r)
        self.assertIs(mismatch["context_matches"], False)
        self.assertEqual(mismatch["missing"], [IDS[-1]])
        self.assertEqual(mismatch["unexpected"], ["3"*64])
        self.assertNotIn("witness_hi", mismatch)

    def test_singleton_empty_and_zero_touch_not_direction(self):
        p, r = case()
        for v in r["observations"].values():
            v["bounds"] = [0, 0]
        p["target"] = {"signed_row": [1, 1, 1], "observed": "-1/8",
                       "independent_residual_bounds": ["-1/8", 0]}
        out = run(p, r)
        self.assertEqual(out["vertices"], 1)
        self.assertEqual(out["contrast_bounds"], ["-1/8", "0"])
        self.assertEqual(out["status"], "HOLD")
        p["target"]["observed"] = "-1/4"
        self.assertEqual(run(p, r)["direction"], "NEGATIVE")
        r["observations"][IDS[1]]["bounds"] = [2, 2]
        out = run(p, r)
        self.assertEqual(out["reason"], "EMPTY_FEASIBLE_SET")
        self.assertNotIn("coupled_error_bounds", out)

    def test_one_dimensional_solver_matches_analytic_intersection(self):
        endpoints = [(x, y) for x in (-2, 0, 1) for y in (0, 1, 2) if x <= y]
        for (box, band, k, a) in product(endpoints, endpoints, (-3, -1, 1, 2), (-2, 1)):
            p, r = case()
            p["primitives"] = [{"name": "x", "bounds": list(box)}]
            p["receipt_rows"] = {IDS[0]: [k]}
            p["target"] = {"signed_row": [a], "observed": 0,
                           "independent_residual_bounds": [0, 0]}
            r["observations"] = {IDS[0]: {"signed_row": [k], "bounds": list(band)}}
            divided = sorted(Fraction(x, k) for x in band)
            lo, hi = max(box[0], divided[0]), min(box[1], divided[1])
            out = run(p, r)
            if lo > hi:
                self.assertEqual(out["reason"], "EMPTY_FEASIBLE_SET")
            else:
                expected = [str(x) for x in sorted((a*lo, a*hi))]
                self.assertEqual(out["coupled_error_bounds"], expected)
                for w, value in zip(("witness_lo", "witness_hi"), expected):
                    f = Fraction(out[w]["x"])
                    self.assertTrue(lo <= f <= hi)
                    self.assertEqual(a*f, Fraction(value))

    def test_duplicate_forged_and_oversize_inputs_are_rejected(self):
        p, r = case()
        with self.assertRaisesRegex(ValueError, "externally pinned"):
            audit.audit(*packet(p), packet(r)[0]+b" ", packet(r)[1])
        raw = b'{"foo": 1, "foo": 0}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.audit(raw, sha256(raw).hexdigest(), *packet(r))
        p["receipt_rows"] = {p["context_sha256"]: [1, 2, 3]}
        with self.assertRaisesRegex(ValueError, "aliases"):
            run(p, r)
        p, r = case()
        p["primitives"] += p["primitives"]
        with self.assertRaisesRegex(ValueError, "one to four"):
            run(p, r)

    def test_cli_verifies_both_files_and_uses_distinct_exit_codes(self):
        p, r = case()
        cli = Path(audit.__file__)
        with tempfile.TemporaryDirectory() as tmp:
            p_path, r_path = Path(tmp)/"plan.json", Path(tmp)/"receipt.json"
            def cli_run():
                p_raw, ps = packet(p)
                r_raw, rs = packet(r)
                p_path.write_bytes(p_raw)
                r_path.write_bytes(r_raw)
                args = [sys.executable, str(cli), str(p_path), str(r_path),
                        "--plan-sha256", ps, "--receipt-sha256", rs]
                return subprocess.run(args, text=True, capture_output=True)
            outcome = cli_run()
            self.assertEqual(outcome.returncode, 0, outcome.stderr)
            self.assertEqual(json.loads(outcome.stdout)["direction"], "POSITIVE")
            del r["observations"][IDS[0]]
            self.assertEqual(cli_run().returncode, 1)
            p["target"]["observed"] = True
            self.assertEqual(cli_run().returncode, 2)


if __name__ == "__main__":
    unittest.main()
