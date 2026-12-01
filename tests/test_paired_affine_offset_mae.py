from collections import Counter
from fractions import Fraction as Q
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.paired_affine_offset_mae import audit

HEADER = "device,slot,prediction_a,prediction_b,offset_loading\n"
READINGS = "device,slot,reading\n"


def data(rows):
    plan = (HEADER + "".join(f"{d},{i},{a},{b},{s}\n" for d, i, a, b, s, _ in rows)).encode()
    y = READINGS + "".join(f"{d},{i},{z}\n" for d, i, _, _, _, z in rows)
    return plan, hashlib.sha256(plan).hexdigest(), y


def run(rows, lo="-1", hi="1", margin="0"):
    plan, digest, y = data(rows)
    return audit(plan, digest, io.StringIO(y), lo, hi, margin)


class AffineOffsetMaeTests(unittest.TestCase):
    def test_same_marginal_box_opposing_physical_loading_and_strict_margin(self):
        rows = [("01", 0, 0, 8, 1, 4), ("1", 0, 8, 0, 1, 4), ("2", 0, 0, 3, 0, 0)]
        common = run(rows)
        self.assertEqual(common["marginal_box_bounds_exact"], ["-7/3", "1/3"])
        self.assertEqual(common["common_offset_bounds_exact"], ["-1", "-1"])
        self.assertEqual(common["common_offset_decision"], "A_BETTER")
        self.assertEqual(run(rows, margin="1")["common_offset_decision"], "NO_CERTIFIED_ADVANTAGE")
        rows[1] = ("1", 0, 8, 0, -1, 4)
        flipped = run(rows)
        self.assertEqual(flipped["marginal_box_bounds_exact"], common["marginal_box_bounds_exact"])
        self.assertEqual(flipped["common_offset_bounds_exact"], flipped["marginal_box_bounds_exact"])

    def test_nonunit_fractional_knot_and_intersection_of_duplicate_knots(self):
        rows = [("A", 0, 1, 0, 3, 0), ("A", 1, 1, 2, 3, 0)]
        result = run(rows, lo="0", hi="1")
        self.assertEqual(result["common_offset_bounds_exact"], ["-1", "0"])
        self.assertEqual(result["witness_offsets_exact"], ["1/3", "0"])

    def test_exhaustive_half_step_oracle_with_equal_device_weights(self):
        rng = random.Random(2026120201)
        for _ in range(600):
            rows = [(rng.choice("ABCD"), i, *(rng.randrange(-4, 5) for _ in range(2)),
                     rng.choice([-2, -1, 0, 1, 2]), rng.randrange(-4, 5))
                    for i in range(rng.randrange(1, 10))]
            n = Counter(d for d, *_ in rows)
            def at(delta):
                return sum((abs(z+s*delta-a)-abs(z+s*delta-b)) / (len(n)*n[d])
                           for d, _, a, b, s, z in rows)
            x = [Q(i, 2) for i in range(-2, 5)]
            vals = list(map(at, x))
            result = run(rows, hi="2")
            self.assertEqual(result, run(rows[::-1], hi="2") | {"roster_sha256": result["roster_sha256"]})
            self.assertEqual(list(map(Q, result["common_offset_bounds_exact"])), [min(vals), max(vals)])
            w = list(map(Q, result["witness_offsets_exact"]))
            self.assertEqual(w, [x[vals.index(min(vals))], x[vals.index(max(vals))]])

    def test_cli_fails_without_every_reading_and_hash_pin(self):
        rows = [("01", 0, 1, 0, 3, 0), ("1", 0, 0, 1, -1, 0)]
        roster, digest, readings = data(rows)
        script = Path(__file__).resolve().parents[1] / "tools/paired_affine_offset_mae.py"
        with tempfile.TemporaryDirectory() as folder:
            r, y = Path(folder, "plan.csv"), Path(folder, "read.csv")
            r.write_bytes(roster)
            cmd = [sys.executable, str(script), str(r), str(y), "--offset-low", "0",
                   "--offset-high", "1", "--roster-sha256"]
            y.write_text(readings, encoding="utf-8")
            good = subprocess.run(cmd+[digest], capture_output=True, check=True)
            self.assertEqual(json.loads(good.stdout), run(rows, "0", "1"))
            for text, sha in [(readings, "0"*64), (READINGS+"1,0,0\n", digest)]:
                y.write_text(text, encoding="utf-8")
                bad = subprocess.run(cmd+[sha], capture_output=True)
                self.assertEqual(bad.returncode, 2)
                self.assertFalse(bad.stdout)


def bounded(rows, lo="-1", hi="1", margin="0"):
    roster = ("device,slot,prediction_a,prediction_b,offset_loading,residual_bound\n"
              + "".join(f"{d},{i},{a},{b},{s},{h}\n" for d, i, a, b, s, _, h in rows)).encode()
    y = READINGS + "".join(f"{d},{i},{z}\n" for d, i, _, _, _, z, _ in rows)
    return audit(roster, hashlib.sha256(roster).hexdigest(), io.StringIO(y), lo, hi, margin,
                 bounded_residuals=True)


class BoundedResidualTests(unittest.TestCase):
    def test_credible_residuals_can_destroy_a_conclusion(self):
        rows = [("01", 0, 0, 8, 1, 4, 1), ("1", 0, 8, 0, 1, 4, 1), ("2", 0, 0, 3, 0, 0, 0)]
        nominal = run([r[:-1] for r in rows])
        self.assertEqual(nominal["common_offset_bounds_exact"], ["-1", "-1"])
        self.assertEqual(bounded(rows)["common_offset_bounds_exact"], ["-7/3", "1/3"])
        self.assertEqual(bounded(rows)["common_offset_decision"], "NO_CERTIFIED_ADVANTAGE")
        zero = bounded([(*r[:-1], 0) for r in rows])
        for key in ("common_offset_bounds_exact", "marginal_box_bounds_exact", "witness_offsets_exact"):
            self.assertEqual(zero[key], nominal[key])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            bounded([(*rows[0][:-1], -1)])

    def test_exact_grid_with_cartesian_residual_choices(self):
        from itertools import product
        rng = random.Random(2026120202)
        for _ in range(180):
            rows = [(rng.choice("AB"), i, *(rng.randrange(-3, 4) for _ in range(2)),
                     rng.choice([-2, -1, 0, 1, 2]), rng.randrange(-3, 4), rng.randrange(2))
                    for i in range(rng.randrange(1, 6))]
            n = Counter(d for d, *_ in rows)
            x = [Q(i, 2) for i in range(-2, 3)]
            def values(x):
                for residual in product(*[(-row[-1], row[-1]) for row in rows]):
                    ys = [z + s*x + h for (_, _, _, _, s, z, _), h in zip(rows, residual)]
                    yield sum((abs(y-a)-abs(y-b)) / (len(n)*n[d])
                              for (d, _, a, b, *_), y in zip(rows, ys))
            sets = [list(values(offset)) for offset in x]
            lower, upper = min(map(min, sets)), max(map(max, sets))
            got = bounded(rows)
            self.assertEqual(list(map(Q, got["common_offset_bounds_exact"])), [lower, upper])
            wl, wu = map(Q, got["witness_offsets_exact"])
            self.assertEqual(min(values(wl)), lower)
            self.assertEqual(max(values(wu)), upper)

    def test_explicit_cli_mode_and_digest_pin(self):
        script = Path(__file__).resolve().parents[1] / "tools/paired_affine_offset_mae.py"
        with tempfile.TemporaryDirectory() as tmp:
            path, readings = Path(tmp, "manifest.csv"), Path(tmp, "readings.csv")
            path.write_text(HEADER.rstrip() + ",residual_bound\nA,1,0,2,0,1\n", encoding="utf-8")
            readings.write_text(READINGS + "A,1,0\n", encoding="utf-8")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            args = [sys.executable, str(script), str(path), str(readings), "--offset-low", "0",
                    "--offset-high", "0", "--roster-sha256", sha]
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
            result = subprocess.run(args + ["--bounded-residuals"], check=True, capture_output=True)
            self.assertEqual(json.loads(result.stdout)["common_offset_bounds_exact"], ["-2", "0"])
            path.write_text(path.read_text().replace(",0,1\n", ",0,0\n"))
            bad = subprocess.run(args + ["--bounded-residuals"], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"SHA-256 mismatch", bad.stderr)
