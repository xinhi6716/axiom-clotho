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


def run_epochs(rows, assignments, bounds, *, residuals=False, difference=None):
    from tools.paired_affine_offset_mae import EPOCHS
    header = HEADER.rstrip() + (",residual_bound" if residuals else "") + "\n"
    r = (header + "".join(f"{d},{i},{a},{b},{s}" + (f",{h}" if residuals else "") + "\n"
                          for d, i, a, b, s, _, h in rows)).encode()
    y = READINGS + "".join(f"{d},{i},{z}\n" for d, i, _, _, _, z, _ in rows)
    manifest = (",".join(EPOCHS) + "\n" + "".join(f"{d},{i},{e},{bounds[e][0]},{bounds[e][1]}\n"
                 for (d, i, *_), e in zip(rows, assignments))).encode()
    return audit(r, hashlib.sha256(r).hexdigest(), io.StringIO(y), bounded_residuals=residuals,
                 epochs_bytes=manifest, epochs_digest=hashlib.sha256(manifest).hexdigest(),
                 max_epoch_difference=difference)


class EpochOffsetMaeTests(unittest.TestCase):
    def test_spanning_device_keeps_fixed_weight_and_can_reverse_decision(self):
        rows = [("A", 0, 0, 8, 1, 4, 0), ("A", 1, 8, 0, 1, 4, 0), ("B", 0, 0, 1, 0, 0, 0)]
        common = run([row[:-1] for row in rows])
        self.assertEqual(common["common_offset_bounds_exact"], ["-1/2", "-1/2"])
        recent = run_epochs(rows, ["x", "y", "x"], {"x": (-1, 1), "y": (-1, 1)})
        self.assertEqual(recent["epoch_offset_bounds_exact"], ["-3/2", "1/2"])
        self.assertEqual(recent["epoch_offset_decision"], "NO_CERTIFIED_ADVANTAGE")
        self.assertEqual(recent["epoch_witness_offsets_exact"], {"x": ["-1", "1"], "y": ["1", "-1"]})

    def test_cartesian_exact_profile_with_per_slot_residuals(self):
        from itertools import product
        rng = random.Random(2026120203)
        for _ in range(130):
            rows = [(rng.choice("ABC"), i, rng.randrange(-3, 4), rng.randrange(-3, 4),
                     rng.choice([-2, -1, 0, 1, 2]), rng.randrange(-3, 4), rng.randrange(2))
                    for i in range(rng.randrange(1, 6))]
            selected = [rng.choice("xy") for _ in rows]
            groups = sorted(set(selected))
            bounds = {"x": (-1, 1), "y": (0, 1)}
            sizes = Counter(d for d, *_ in rows)
            def loss(offsets, residuals):
                score = Q(0)
                for (d, _, a, b, s, z, _), e, h in zip(rows, selected, residuals):
                    y = z + s*offsets[e] + h
                    score += Q(abs(y-a)-abs(y-b), len(sizes)*sizes[d])
                return score
            def scores(offsets):
                return [loss(offsets, u) for u in product(*[(-r[-1], r[-1]) for r in rows])]
            grids = [[Q(k, 2) for k in range(2*bounds[e][0], 2*bounds[e][1]+1)] for e in groups]
            all_scores = [s for p in product(*grids) for s in scores(dict(zip(groups, p)))]
            report = run_epochs(rows, selected, bounds, residuals=True)
            self.assertEqual(list(map(Q, report["epoch_offset_bounds_exact"])), [min(all_scores), max(all_scores)])
            witness = report["epoch_witness_offsets_exact"]
            self.assertEqual(min(scores({e: Q(witness[e][0]) for e in groups})), min(all_scores))
            self.assertEqual(max(scores({e: Q(witness[e][1]) for e in groups})), max(all_scores))

    def test_cli_rejects_incomplete_or_mutated_manifest_and_mixed_offset_modes(self):
        script = Path(__file__).resolve().parents[1] / "tools/paired_affine_offset_mae.py"
        r, digest, y = data([("A", 0, 0, 2, 1, 1), ("A", 1, 2, 0, 1, 1)])
        with tempfile.TemporaryDirectory() as loc:
            plan, readings, manifest = [Path(loc, name) for name in ("plan", "readings", "epochs")]
            plan.write_bytes(r)
            readings.write_text(y)
            prefix = b"device,slot,epoch,offset_lower,offset_upper\nA,0,early,-1,1\n"
            normal = prefix + b"A,1,late,-1,1\n"
            command = [sys.executable, str(script), str(plan), str(readings), "--roster-sha256", digest,
                       "--epochs", str(manifest)]
            manifest.write_bytes(normal)
            cmd = command + ["--epochs-sha256", hashlib.sha256(normal).hexdigest()]
            result = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(result.stdout)["epoch_offset_bounds_exact"], ["-2", "2"])
            for payload, opt, error in (
                (normal, cmd+["--offset-low", "0"], b"mutually exclusive"),
                (normal, command, b"provide both"),
                (prefix, cmd, b"SHA-256 mismatch"),
                (prefix, command + ["--epochs-sha256", hashlib.sha256(prefix).hexdigest()], b"missing slot"),
            ):
                manifest.write_bytes(payload)
                result = subprocess.run(opt, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertIn(error, result.stderr)


class LinkedEpochMaeTests(unittest.TestCase):
    def test_diagonal_edge_changes_strict_decision_and_corner_only_is_wrong(self):
        rows = [("A", 0, 1, -1, 1, 0, 0), ("B", 0, -1, 1, 1, 0, 0),
                ("C", 0, 0, 3, 0, 0, 0)]
        bounds = {"x": (-1, 1), "y": (-1, 1)}
        parts = ["x", "y", "x"]
        box = run_epochs(rows, parts, bounds)
        self.assertEqual(box["epoch_offset_bounds_exact"], ["-7/3", "1/3"])
        linked = run_epochs(rows, parts, bounds, difference="1")
        self.assertEqual(linked["epoch_offset_bounds_exact"], ["-5/3", "-1/3"])
        self.assertEqual(linked["epoch_offset_decision"], "A_BETTER")
        self.assertEqual(linked["epoch_witness_offsets_exact"], {"x": ["0", "-1"], "y": ["-1", "0"]})
        same = run_epochs(rows, parts, bounds, difference="0")
        self.assertEqual(same["epoch_offset_bounds_exact"], ["-1", "-1"])
        with self.assertRaisesRegex(ValueError, "no feasible"):
            run_epochs(rows, parts, {"x": (1, 1), "y": (-1, -1)}, difference="1")

    def test_small_exact_grid_and_residual_corners(self):
        from itertools import product
        rng = random.Random(2026120204)
        for _ in range(125):
            rows = [(rng.choice("ABC"), i, rng.randint(-3, 3), rng.randint(-3, 3),
                     rng.randint(-2, 2), rng.randint(-3, 3), rng.randint(0, 1))
                    for i in range(rng.randint(2, 6))]
            parts = ["x", "y"] + [rng.choice("xy") for _ in rows[2:]]
            bounds = {"x": (-1, 1), "y": (0, 1)}
            diff = rng.randint(0, 4) / 2
            n = Counter(d for d, *_ in rows)
            def values(x, y):
                for es in product(*[(-h, h) for *_, h in rows]):
                    val = Q(0)
                    for ((d, _, a, b, s, z, _), e, h) in zip(rows, parts, es):
                        t = z + s * (x if e == "x" else y) + h
                        val += Q(abs(t-a)-abs(t-b), len(n)*n[d])
                    yield val
            scores = [v for x in range(-2, 3) for y in range(0, 3) if abs(x-y) <= 2*diff
                      for v in values(Q(x, 2), Q(y, 2))]
            got = run_epochs(rows, parts, bounds, residuals=True, difference=str(diff))
            self.assertEqual(list(map(Q, got["epoch_offset_bounds_exact"])), [min(scores), max(scores)])
            w = got["epoch_witness_offsets_exact"]
            a, b = ((Q(w["x"][i]), Q(w["y"][i])) for i in (0, 1))
            self.assertLessEqual(abs(a[0]-a[1]), diff)
            self.assertLessEqual(abs(b[0]-b[1]), diff)
            self.assertEqual([min(values(*a)), max(values(*b))], [min(scores), max(scores)])

    def test_hard_cap_fails_closed_before_cell_expansion(self):
        from unittest.mock import patch
        rows = [("A", 0, 1, 0, 1, 0, 0), ("A", 1, -1, 0, 1, 0, 0)]
        with patch("tools.paired_affine_offset_mae.MAX_LINKED_CANDIDATES", 1):
            with self.assertRaisesRegex(ValueError, "work cap exceeded"):
                run_epochs(rows, ["x", "y"], {"x": (-2, 2), "y": (-2, 2)}, difference="1")

    def test_cli_accepts_only_a_feasible_linked_pair(self):
        script = Path(__file__).resolve().parents[1] / "tools/paired_affine_offset_mae.py"
        r, digest, y = data([("A", 0, 1, -1, 1, 0), ("B", 0, -1, 1, 1, 0)])
        epochs = (b"device,slot,epoch,offset_lower,offset_upper\n"
                  b"A,0,x,-1,1\nB,0,y,-1,1\n")
        with tempfile.TemporaryDirectory() as folder:
            roster, readings, manifest = [Path(folder, name) for name in ("r", "y", "e")]
            roster.write_bytes(r)
            readings.write_text(y, encoding="utf-8")
            manifest.write_bytes(epochs)
            call = [sys.executable, str(script), str(roster), str(readings), "--roster-sha256", digest,
                    "--epochs", str(manifest), "--epochs-sha256", hashlib.sha256(epochs).hexdigest(),
                    "--max-epoch-difference"]
            valid = subprocess.run(call+["1"], capture_output=True, check=True)
            self.assertEqual(json.loads(valid.stdout)["epoch_offset_bounds_exact"], ["-1", "1"])
            invalid = subprocess.run(call+["-1"], capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertFalse(invalid.stdout)
