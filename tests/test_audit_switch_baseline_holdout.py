from fractions import Fraction as F
from hashlib import sha256
import json
from math import lcm, prod
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_baseline_holdout import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_baseline_holdout.py"


def blob(x):
    b = json.dumps(x, sort_keys=True).encode()
    return b, sha256(b).hexdigest()


def package(rows, a=("4/5", "1/5"), b=("1/5", "4/5"), train_chips=None):
    train, train_pin = blob({"chips": {"seen": "wafer_train"} if train_chips is None else train_chips})
    art, art_pin = blob({"train_roster_sha256": train_pin,
                        "horizons": list(range(1, len(a))),
                        "pmf_a": list(a), "pmf_b": list(b)})
    held, held_pin = blob({"chips": rows})
    return (art, train, held), {
        "expected_artifact_sha256": art_pin,
        "expected_train_sha256": train_pin, "expected_held_sha256": held_pin
    }


def run(rows, **kwargs):
    blobs, pins = package(rows, **kwargs)
    return audit(*blobs, **pins)


def row(*intervals, wafer="wafer_held"):
    return {"wafer_id": wafer, "intervals": list(intervals)}


class HoldoutAudit(unittest.TestCase):
    def test_equal_chip_preserves_estimand_despite_unbalanced_observations(self):
        r = run({"a": row([0, 0]), "b": row([1, 1], [1, 1], [0, 0])})
        self.assertEqual(r["held_mean_b_minus_a_log_loss"],
                         {"log_argument": "16", "divide_log_by": 6})
        self.assertEqual(r["winner"], "A")
        self.assertEqual(r["fits_performed"], 0)
        self.assertEqual(r["held_wafer_count"], 1)
        self.assertEqual(r["registered_observations"], 4)

    def test_rejects_declared_id_overlap_even_if_other_identity_differs(self):
        with self.assertRaisesRegex(ValueError, "chip overlaps"):
            run({"seen": row([0, 0])})
        with self.assertRaisesRegex(ValueError, "wafer overlaps"):
            run({"unseen": row([0, 0], wafer="wafer_train")})

    def test_zero_and_null_observations_resolve_without_epsilon_or_drop(self):
        opt = dict(a=(1, 0), b=(0, 1))
        r = run({"c": row([0, 0], [1, 1])}, **opt)
        self.assertEqual(r["status"], "HOLD_BOTH_MODELS_INFINITE_MEAN_LOG_LOSS")
        self.assertIsNone(r["winner"])
        r = run({"c": row([0, 0], None)}, **opt)
        self.assertEqual(r["status"], "HOLD_MISSING_REGISTERED_OBSERVATIONS")
        self.assertEqual(r["registered_observations"], 2)
        self.assertEqual(r["missing_observations"], 1)
        self.assertEqual(run({"c": row([0, 0])}, **opt)["winner"], "A")
        r = run({"c": row([1, 1])}, **opt)
        self.assertEqual(r["winner"], "B")
        self.assertEqual(r["held_mean_b_minus_a_log_loss"]["log_argument"], "0")
        self.assertEqual(run({"c": row([0, 1])}, **opt)["winner"], "TIE")

    def test_cli_rejects_sha_and_train_binding(self):
        blobs, pins = package({"c": row([0, 0])})
        with TemporaryDirectory() as stem:
            paths = [Path(stem)/f"{key}.json" for key in ("artifact", "train", "held")]
            for p, b in zip(paths, blobs):
                p.write_bytes(b)
            args = [sys.executable, str(FILE), *map(str, paths)]
            for key, pin in pins.items():
                args += ["--"+key.replace("_", "-"), pin]
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout)["winner"], "A")
            paths[2].write_bytes(blobs[2] + b" ")
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("held SHA-256", p.stderr)
        different, pin = blob({"chips": {"other": "other_wafer"}})
        with self.assertRaisesRegex(ValueError, "not bound"):
            audit(blobs[0], different, blobs[2], **{**pins, "expected_train_sha256": pin})

    def test_exact_masses_and_weighting_match_independent_pmf_oracle(self):
        rng = random.Random(52909)
        cases = 550
        for _ in range(cases):
            masses = [[rng.randint(1,8) for i in range(4)] for _ in range(2)]
            a,b = [[F(v,sum(p)) for v in p] for p in masses]
            rows = {}
            repeats = [rng.randint(1,4) for _ in range(rng.randint(1,5))]
            den = lcm(*repeats)
            want = F(1)
            for i, count in enumerate(repeats):
                brackets = []
                for j in range(count):
                    left = rng.randrange(4)
                    brackets.append([left,rng.randrange(left,4)])
                rows[str(i)] = row(*brackets)
                values = [sum(a[k] for k in range(l,h+1))/sum(b[k] for k in range(l,h+1))
                          for l,h in brackets]
                want *= prod(values) ** (den//count)
            r = run(rows, a=list(map(str,a)), b=list(map(str,b)))
            self.assertEqual(r["held_mean_b_minus_a_log_loss"],
                             {"log_argument": str(want), "divide_log_by": den*len(repeats)})

    def test_rejects_wrong_bin_support_invalid_pmf_and_bool(self):
        with self.assertRaisesRegex(ValueError, "must be nonnegative"):
            run({"c": row([0, 0])}, a=(1, 1))
        with self.assertRaisesRegex(ValueError, "outside"):
            run({"c": row([0, 2])})
        with self.assertRaisesRegex(ValueError, "outside"):
            run({"c": row([False, 1])})


if __name__ == "__main__":
    unittest.main()
