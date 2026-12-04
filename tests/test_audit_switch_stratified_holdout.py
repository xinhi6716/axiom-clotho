import copy
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_stratified_holdout import audit


FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_stratified_holdout.py"
KEYS = ("artifact", "train", "held_plan", "outcomes")


def prepare(objects):
    blobs = [json.dumps(x, sort_keys=True).encode() for x in objects]
    return blobs, {f"expected_{name}_sha256": sha256(data).hexdigest()
                   for name, data in zip(KEYS, blobs)}


def run(*objects):
    blobs, pins = prepare(objects)
    return audit(*blobs, **pins)


def control(fallback="POOL"):
    return (
        dict(training_roster_canonical_sha256=sha256(b'{"chips":{"train":"wtrain"}}').hexdigest(),
             horizons=[1], pooled_pmf=["1/2", "1/2"], fallback=fallback,
             stratum_pmfs={"A": ["9/10", "1/10"], "B": ["1/10", "9/10"]}),
        {"chips": {"train": "wtrain"}},
        {"chips": {"known": {"wafer_id": "wheld", "stratum": "A"},
                   "unseen": {"wafer_id": "wheld", "stratum": "C"}}},
        {"chips": {"known": [0, 0], "unseen": [1, 1]}},
    )


class StratifiedHoldoutTest(unittest.TestCase):
    def test_pool_is_counted_and_changes_log_divisor(self):
        r = run(*control())
        self.assertEqual(r["fits_performed"], 0)
        self.assertEqual(r["coverage"], dict(held_chips=2, held_wafers=1,
                                               native_chips=1, fallback_chips=1,
                                               abstained_chips=0, missing_observations=0))
        self.assertEqual(r["whole_roster_score"]["mean_pooled_minus_candidate_log_loss"],
                         {"log_argument": "9/5", "divide_log_by": 2})
        self.assertEqual(r["native_only_score"]["mean_pooled_minus_candidate_log_loss"],
                         {"log_argument": "9/5", "divide_log_by": 1})

    def test_abstain_while_retaining_eligible_score(self):
        r = run(*control("ABSTAIN"))
        self.assertEqual(r["coverage"]["abstained_chips"], 1)
        self.assertEqual(r["whole_roster_score"]["status"], "HOLD_ABSTAINED_CHIPS")
        self.assertIsNone(r["whole_roster_score"]["winner"])
        self.assertEqual(r["served_score"]["winner"], "CANDIDATE")
        objects = control("ABSTAIN")
        objects[0]["stratum_pmfs"] = {}
        z = run(*objects)
        self.assertEqual(z["served_score"]["status"], "NO_ELIGIBLE_CHIPS")
        self.assertEqual(z["whole_roster_score"]["chip_count"], 2)

    def test_reverse_wafer_fixture_loses_despite_train_fitted_strata(self):
        a, t, _, _ = control()
        p, o = {"chips": {}}, {"chips": {}}
        for recipe, early in (("A", 1), ("B", 9)):
            for i in range(10):
                chip = f"{recipe}-{i}"
                p["chips"][chip] = {"wafer_id": "wheld", "stratum": recipe}
                y = int(i >= early)
                o["chips"][chip] = [y, y]
        r = run(a, t, p, o)["whole_roster_score"]
        self.assertEqual(r["winner"], "POOLED")
        self.assertEqual(r["mean_pooled_minus_candidate_log_loss"],
                         {"log_argument": str(F(81, 5**20)), "divide_log_by": 20})

    def test_no_clock_not_imputed_and_no_unaligned_wafer(self):
        a, t, p, o = control()
        o["chips"]["unseen"] = None
        r = run(a, t, p, o)
        self.assertEqual(r["whole_roster_score"]["status"], "HOLD_MISSING_OBSERVATION")
        self.assertEqual(r["native_only_score"]["status"], "COMPARABLE")
        p["chips"]["known"]["wafer_id"] = "wtrain"
        with self.assertRaisesRegex(ValueError, "wafer overlaps"):
            run(a, t, p, o)
        o["chips"].pop("unseen")
        with self.assertRaisesRegex(ValueError, "exact held roster"):
            run(a, t, p, o)

    def test_wrong_separately_pinned_training_roster_is_rejected(self):
        a, t, p, o = control()
        t["chips"] = {"different": "different-wafer"}
        with self.assertRaisesRegex(ValueError, "artifact training roster"):
            run(a, t, p, o)

    def test_zero_mass_wins_only_in_extended_log_case(self):
        a, t, p, o = control()
        a["pooled_pmf"] = [0, 1]
        r = run(a, t, p, o)["whole_roster_score"]
        self.assertEqual(r["winner"], "CANDIDATE")
        self.assertEqual(r["mean_pooled_minus_candidate_log_loss"]["log_argument"], "+INF")
        o["chips"]["unseen"] = [0, 0]
        r = run(a, t, p, o)["whole_roster_score"]
        self.assertEqual(r["status"], "HOLD_BOTH_MODELS_INFINITE_MEAN_LOG_LOSS")

    def test_oracle_unseen_and_native_interval_products(self):
        rng = random.Random(10410)
        for _ in range(425):
            artifacts, tre, plan, outcomes = control(rng.choice(["POOL", "ABSTAIN"]))
            artifacts["horizons"] = [1, 2]
            columns = [[rng.randint(1, 15) for _ in range(3)] for _ in range(3)]
            p, a, b = [[F(x, sum(row)) for x in row] for row in columns]
            artifacts["pooled_pmf"] = list(map(str, p))
            artifacts["stratum_pmfs"] = {"A": list(map(str, a)), "B": list(map(str, b))}
            plan["chips"] = {}
            outcomes["chips"] = {}
            expected = {"native": [], "served": []}
            for i in range(rng.randint(3, 10)):
                s = "ABC"[i % 3]
                lo = rng.randrange(3)
                hi = rng.randrange(lo, 3)
                plan["chips"][f"h{i}"] = {"wafer_id": "wheld", "stratum": s}
                outcomes["chips"][f"h{i}"] = [lo, hi]
                if s in "AB":
                    x = a if s == "A" else b
                    v = sum(x[lo:hi+1]) / sum(p[lo:hi+1])
                    expected["native"].append(v)
                    expected["served"].append(v)
                elif artifacts["fallback"] == "POOL":
                    expected["served"].append(F(1))
            obtained = run(artifacts, tre, plan, outcomes)
            for key, sub in [("native", "native_only_score"), ("served", "served_score")]:
                vals = expected[key]
                val = F(1)
                for x in vals:
                    val *= x
                self.assertEqual(obtained[sub]["mean_pooled_minus_candidate_log_loss"],
                                 {"log_argument": str(val), "divide_log_by": len(vals)})

    def test_cli_pin_tamper_and_abstention(self):
        with TemporaryDirectory() as d:
            blobs, pins = prepare(control("ABSTAIN"))
            filenames = [Path(d)/f"{k}.json" for k in KEYS]
            for p, raw in zip(filenames, blobs):
                p.write_bytes(raw)
            args = [sys.executable, str(FILE), *map(str, filenames)]
            for k, v in pins.items():
                args += ["--" + k.replace("_", "-"), v]
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertEqual(json.loads(p.stdout)["whole_roster_score"]["status"], "HOLD_ABSTAINED_CHIPS")
            filenames[-1].write_bytes(blobs[-1]+b" ")
            p = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("SHA-256", p.stderr)


if __name__ == "__main__":
    unittest.main()
