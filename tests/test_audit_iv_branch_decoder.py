import copy
from fractions import Fraction
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/audit_iv_branch_decoder.py"
SPEC = importlib.util.spec_from_file_location("iv_branch_decoder", SCRIPT)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def sample():
    volt = ["3", "2", "1"]

    def dev(label, currents):
        return {"device": label, "branches": {"back": {"voltage": volt.copy(), "current": currents}}}

    return {"schema": "iv-branch-decoder-v1", "branches": [
        {"branch": "back", "voltage": volt, "mode": ["1", "0", "1"],
         "diagnostic_positions": [1]}],
        "train": [dev("fit-a", ["9", "10", "9"]), dev("fit-b", ["11", "10", "11"])],
        "evaluate": [dev("eval", ["13", "14", "13"])]}


def exact(raw):
    return Fraction(int(raw["numerator"]), int(raw["denominator"]))


class BranchDecoderTest(unittest.TestCase):
    def test_retains_omitted_local_effect_and_fits_training_only(self):
        raw = sample()
        r = M.audit(raw)
        self.assertEqual(r["attempted_points"], 9)
        self.assertEqual(r["scoring"], "outcome_oracle_projection_not_prediction")
        train = r["branches"]["back"]["train"]
        eval_ = r["branches"]["back"]["evaluate"]
        self.assertEqual(exact(train["projection_mse"]), 0)
        self.assertEqual(exact(eval_["projection_mse"]), Fraction(16, 3))
        self.assertEqual(exact(eval_["window_mse_under_same_projection"]), 16)
        self.assertNotIn("'eval'", repr(r))

    def test_exact_projection_vs_two_dimensional_cross_product(self):
        # In 2D, residual length = cross(target-center, mode)^2 / mode length^2.
        for a, b, x, y, base in itertools.product(range(-2, 3), range(-2, 3),
                                                   range(-1, 2), range(-1, 2), range(2)):
            if not (a or b):
                continue
            t = sample()
            t["branches"][0].update(voltage=["1", "0"], mode=[str(a), str(b)],
                                    diagnostic_positions=[0])
            for i, dev in enumerate(t["train"] + t["evaluate"]):
                current = ([str(base), "0"] if i == 0 else
                           ["0", str(-base)] if i == 1 else [str(x), str(y)])
                dev["branches"]["back"] = {"voltage": ["1.0", "0"], "current": current}
            calc = M.audit(t)["branches"]["back"]["evaluate"]
            residual_x, residual_y = x - Fraction(base, 2), y + Fraction(base, 2)
            want = (residual_x*b - residual_y*a)**2 / (2*(a*a + b*b))
            self.assertEqual(exact(calc["projection_mse"]), want)

    def test_validation(self):
        for change in (
            lambda t: t["train"][0].update(device="eval"),
            lambda t: t["branches"][0].update(mode=["0", "0", "-0"]),
            lambda t: t["branches"][0].update(diagnostic_positions=[True]),
            lambda t: t["branches"][0].update(diagnostic_positions=[1, 1]),
            lambda t: t["evaluate"][0]["branches"]["back"].update(voltage=["3", "1", "2"]),
            lambda t: t["evaluate"][0]["branches"]["back"].update(current=["1", None, "2"]),
            lambda t: t["evaluate"][0]["branches"]["back"].update(current=["1", "2"]),
            lambda t: t["evaluate"][0].update(branches={}),
        ):
            t = copy.deepcopy(sample())
            change(t)
            with self.assertRaises(ValueError):
                M.audit(t)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "manifest"
            args = [sys.executable, str(SCRIPT), str(p)]
            p.write_text(json.dumps(sample()), encoding="utf-8")
            out = subprocess.run(args, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(out.stdout), M.audit(sample()))
            p.write_text('{"schema":1,"schema":1}', encoding="utf-8")
            out = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual((out.returncode, out.stdout), (2, ""))
            self.assertIn("duplicate JSON key", out.stderr)
            if hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"):
                p.unlink()
                os.mkfifo(p)
                out = subprocess.run(args, capture_output=True, text=True, timeout=3)
                self.assertEqual((out.returncode, out.stdout), (2, ""))
                self.assertIn("regular file", out.stderr)
