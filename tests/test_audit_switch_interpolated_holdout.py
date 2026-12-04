from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_interpolated_holdout import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_interpolated_holdout.py"
KEYS = ("predictions", "train", "held", "outcomes")


def pack(*objects):
    docs = [json.dumps(obj, sort_keys=True).encode() for obj in objects]
    return docs, {f"expected_{k}_sha256": sha256(d).hexdigest() for k, d in zip(KEYS, docs)}


def run(*objects):
    docs, pins = pack(*objects)
    return audit(*docs, **pins)


def row(route, pmf):
    return dict(route=route, reason="fixture", process_value=None, anchor_pair=None, upper_weight=None, pmf=pmf)


def values():
    return (
        dict(scope="FROZEN", artifact_sha256="a"*64, covariates_sha256="c"*64,
             training_roster_canonical_sha256=sha256(b'{"chips":{"t":"wt"}}').hexdigest(),
             process_unit="V", pooled_pmf=["1/2", "1/2"], horizons=[1], fits_performed=0, coverage={},
             chips={"x": row("interpolated", ["3/10","7/10"]),
                    "y": row("exact_anchor", ["9/10","1/10"]),
                    "z": row("pooled_fallback", ["1/2","1/2"])}),
        {"chips":{"t":"wt"}}, {"chips":{"x":"wh","y":"wh","z":"wi"}},
        {"chips":{"x":[1,1], "y":[0,0], "z":[0,1]}},
    )


class Holdout(unittest.TestCase):
    def test_coverage_and_scope(self):
        r = run(*values())
        self.assertEqual(r["fits_performed"], 0)
        self.assertEqual(r["coverage"], dict(held_chips=3,held_wafers=2,anchor_chips=1,
                        interpolated_chips=1,fallback_chips=1,abstained_chips=0,missing_observations=0))
        k = "mean_pooled_minus_candidate_log_loss"
        self.assertEqual(r["native_only_score"][k], {"log_argument":"63/25","divide_log_by":2})
        self.assertEqual(r["whole_roster_score"][k], {"log_argument":"63/25","divide_log_by":3})

    def test_abstention_and_explicit_missing(self):
        p,t,h,o = values()
        p["chips"]["z"] = row("abstained",None)
        o["chips"]["z"] = None
        r = run(p,t,h,o)
        self.assertEqual(r["served_score"]["status"], "COMPARABLE")
        self.assertEqual(r["whole_roster_score"]["status"], "HOLD_ABSTAINED_CHIPS")
        self.assertEqual(r["whole_roster_score"]["missing_observations"], 1)
        o["chips"]["x"] = None
        self.assertEqual(run(p,t,h,o)["native_only_score"]["status"], "HOLD_MISSING_OBSERVATION")
        del o["chips"]["z"]
        with self.assertRaisesRegex(ValueError,"exact held roster"):
            run(p,t,h,o)

    def test_holdout_overlap_and_repin_substitution(self):
        p,t,h,o = values()
        h["chips"]["x"] = "wt"
        with self.assertRaisesRegex(ValueError,"wafer overlaps"):
            run(p,t,h,o)
        h["chips"]["x"] = "wh"
        t["chips"] = {"else":"other"}
        with self.assertRaisesRegex(ValueError,"not bound"):
            run(p,t,h,o)

    def test_fallback_cannot_mask_changed_law(self):
        p,t,h,o = values()
        p["chips"]["z"]["pmf"] = ["1/4","3/4"]
        with self.assertRaisesRegex(ValueError,"exactly equal"):
            run(p,t,h,o)

    def test_independent_interval_products(self):
        rng = random.Random(411)
        for _ in range(450):
            p,t,h,o = values()
            ns = [rng.randint(1,7) for _ in range(3)]
            p["horizons"] = [1,3]
            pool = [Fraction(n,sum(ns)) for n in ns]
            p["pooled_pmf"] = list(map(str,pool))
            counts = [rng.randint(1,6) for _ in range(3)]
            other = [Fraction(n,sum(counts)) for n in counts]
            product = Fraction(1)
            for i in ("x","y","z"):
                q = pool if i=="z" else other
                p["chips"][i]["pmf"] = list(map(str,q))
                a = rng.randrange(3)
                b = rng.randrange(a,3)
                o["chips"][i] = [a,b]
                product *= sum(q[j] for j in range(a,b+1))/sum(pool[j] for j in range(a,b+1))
            self.assertEqual(run(p,t,h,o)["whole_roster_score"]["mean_pooled_minus_candidate_log_loss"],
                             {"log_argument":str(product),"divide_log_by":3})

    def test_long_exported_rationals_and_required_comparator(self):
        p,t,h,o = values()
        q = Fraction(1, 10**82+3)
        p["chips"]["x"]["pmf"] = [str(q), str(1-q)]
        log = run(p,t,h,o)["whole_roster_score"]["mean_pooled_minus_candidate_log_loss"]
        self.assertEqual(log, {"log_argument":str(Fraction(18,5)*(1-q)),"divide_log_by":3})
        p["pooled_pmf"] = None
        with self.assertRaisesRegex(ValueError,"pooled reference is required"):
            run(p,t,h,o)

    def test_actual_cli_and_seals(self):
        with TemporaryDirectory() as tmp:
            p,t,h,o = values()
            p["chips"]["z"] = row("abstained",None)
            docs,seals = pack(p,t,h,o)
            paths = [Path(tmp)/f"{i}.json" for i in KEYS]
            for f,doc in zip(paths,docs):
                f.write_bytes(doc)
            args = [sys.executable,str(FILE),*map(str,paths)]
            for key,value in seals.items():
                args.extend(("--"+key.replace("_","-"),value))
            r = subprocess.run(args,text=True,capture_output=True)
            self.assertEqual(r.returncode,1,r.stderr)
            self.assertEqual(json.loads(r.stdout)["whole_roster_score"]["status"],"HOLD_ABSTAINED_CHIPS")
            paths[0].write_bytes(docs[0]+b" ")
            self.assertEqual(subprocess.run(args,capture_output=True).returncode,2)

if __name__ == "__main__":
    unittest.main()
