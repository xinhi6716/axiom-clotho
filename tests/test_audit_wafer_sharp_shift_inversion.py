from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_wafer_paired_randomization import ASSIGNMENT
from tools.audit_wafer_sharp_shift_inversion import audit


def receipt(deltas, grid, alpha="1/20"):
    pairs, outcomes = {}, {}
    for k, delta in enumerate(deltas):
        row = {}
        for key, v in (("candidate", delta), ("baseline", 0)):
            s = f"{k}-{key}"
            row[key] = {"wafer_id": "w"+s, "chips": {"c"+s: ["r"+s]}}
            outcomes["r"+s] = str(v)
        pairs[f"p{k}"] = row
    raw = tuple(json.dumps(x).encode() for x in (
        {"pairs": pairs, "assignment": ASSIGNMENT, "alpha": alpha},
        outcomes, {"constant_shifts": list(map(str, grid))},
    ))
    pins = {f"expected_{k}_sha256": sha256(x).hexdigest()
            for k, x in zip(("design", "outcomes", "grid"), raw)}
    return raw, pins


def run(deltas, grid, alpha="1/20"):
    raw, pins = receipt(deltas, grid, alpha)
    return audit(*raw, **pins)


class SharpShift(unittest.TestCase):
    def test_four_pairs_cannot_reject_at_five_percent(self):
        out = run([1]*4, [-1, 0, 1, 2])
        self.assertEqual(out["theoretical_lower_p_bound_by_assignment_count"], "1/16")
        self.assertEqual(out["nonrejected_grid_values"], ["-1", "0", "1", "2"])
        self.assertEqual([x["p_value"] for x in out["hypotheses"]], ["1/16", "1/16", "1", "1"])

    def test_threshold_ties_and_inclusive_alpha(self):
        out = run([1]*5, [F(999,1000), 1], "1/32")
        self.assertEqual([r["inclusive_upper_tail_assignments"] for r in out["hypotheses"]], [1,32])
        self.assertEqual(out["nonrejected_grid_values"], ["1"])

    def test_pin_and_grid_order(self):
        raw, pins = receipt([0], [0,1])
        for i in range(3):
            modified = list(raw)
            modified[i] += b"\n"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit(*modified, **pins)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            run([1], [1,0])
        with self.assertRaisesRegex(ValueError, "up to 14"):
            run([1]*15, [0])

    def test_all_assignments_oracle(self):
        rng = random.Random(47041)
        grid = [F(k,3) for k in range(-6,7)]
        for n in range(1,7):
            for _ in range(100):
                d = [F(rng.randrange(-8,9), rng.randrange(1,5)) for i in range(n)]
                got = run(d,grid)["hypotheses"]
                masks = list(product((1,-1), repeat=n))
                for t,row in zip(grid,got):
                    z = [v-t for v in d]
                    match = sum(sum(s*v for s,v in zip(sign,z)) >= sum(z) for sign in masks)
                    self.assertEqual(F(row["p_value"]), F(match, 1<<n))
                    self.assertEqual(row["rejected"], F(match,1<<n) <= F(1,20))

    def test_cli(self):
        raw, pins = receipt([0,1,2], [-1,0,1])
        with TemporaryDirectory() as folder:
            paths = [Path(folder)/str(i) for i in range(3)]
            for p,b in zip(paths,raw):
                p.write_bytes(b)
            cli = Path(__file__).resolve().parents[1]/"tools/audit_wafer_sharp_shift_inversion.py"
            args = [sys.executable,str(cli),*map(str,paths)]
            for k,pin in pins.items():
                args.extend(("--"+k.replace("_","-"),pin))
            got = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(got.returncode,0,got.stderr)
            self.assertEqual(json.loads(got.stdout), audit(*raw,**pins))
            paths[2].write_bytes(raw[2]+b"\n")
            got = subprocess.run(args, capture_output=True,text=True)
            self.assertEqual(got.returncode,2)
            self.assertEqual(got.stdout,"")


if __name__ == "__main__":
    unittest.main()
