from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_device_shared_offset import audit

ROSTER = "device,slot,prediction\n"
READINGS = "device,slot,reading\n"


def evaluate(rows, radius="1", low="0", high="2"):
    roster = (ROSTER + "".join(f"{d},{s},{p}\n" for d, s, p, _ in rows)).encode()
    readings = READINGS + "".join(f"{d},{s},{y}\n" for d, s, _, y in rows)
    return audit(roster, hashlib.sha256(roster).hexdigest(), io.StringIO(readings), radius, low, high)


class SharedOffsetAudit(unittest.TestCase):
    def test_tightens_lower_or_upper_without_treating_measurement_as_exact(self):
        # A covers [0,1]; B covers [1,2]. Both cover the shared closed point 1.
        result = evaluate([("A", 0, 0, 0), ("B", 0, 2, 0)])
        self.assertEqual(result["coverage_bounds_exact"], ["1/2", "1"])
        self.assertEqual(result["witness_offsets_exact"], ["0", "1"])
        # Disjoint intervals inside the permitted offset range. A scalar cannot
        # simultaneously make both devices cover even though each can cover.
        result = evaluate([("A", 0, 0, 0), ("B", 0, 2, 0)], radius=".5")
        self.assertEqual(result["coverage_bounds_exact"], ["0", "1/2"])
        self.assertEqual(result["witness_offsets_exact"], ["1", "0"])

    def test_same_device_different_slots_intersect_and_singleton_remains_closed(self):
        rows = [("01", 0, 0, 0), ("01", 1, 2, 0), ("1", 0, 1, 0), ("A", 0, 44, 0)]
        self.assertEqual(evaluate(rows)["covered_device_count_bounds"], [1, 2])
        one = evaluate(rows, low="1", high="1")
        self.assertEqual(one["coverage_bounds_exact"], ["2/3", "2/3"])
        self.assertEqual(one["witness_offsets_exact"], ["1", "1"])

    def test_exact_grid_oracle_and_extremizing_witnesses(self):
        rng = random.Random(20261202)
        for _ in range(600):
            lo = rng.randrange(-5, 4)
            hi = rng.randrange(lo, 6)
            r = rng.randrange(0, 5)
            rows = [(str(d), s, rng.randrange(-8, 9), rng.randrange(-8, 9))
                    for d in range(rng.randrange(1, 8)) for s in range(rng.randrange(1, 5))]
            def covered(offset):
                return sum(all(abs(p - y - offset) <= r for dev, _, p, y in rows if dev == d)
                           for d in {dev for dev, *_ in rows})
            # Integer input knots; every open cell has a representative on this
            # half-step grid. Compute every coverage count directly.
            expected = [covered(Fraction(k, 2)) for k in range(2 * lo, 2 * hi + 1)]
            result = evaluate(rows, str(r), str(lo), str(hi))
            witnesses = list(map(Fraction, result["witness_offsets_exact"]))
            self.assertTrue(all(lo <= x <= hi for x in witnesses))
            self.assertEqual(result["covered_device_count_bounds"], [min(expected), max(expected)])
            self.assertEqual([covered(x) for x in witnesses], [min(expected), max(expected)])

    def test_cli_fails_closed_and_preserves_frozen_keys(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            roster, readings = root / "roster.csv", root / "readings.csv"
            roster.write_bytes((ROSTER + "01,1,0\n1,1,2\n").encode())
            digest = hashlib.sha256(roster.read_bytes()).hexdigest()
            cmd = [sys.executable, str(script), str(roster), str(readings), "--roster-sha256", digest,
                   "--radius", "1", "--offset-low", "0", "--offset-high", "2"]
            readings.write_text(READINGS + "01,1,0\n1,1,0\n")
            result = subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(result.stdout)["coverage_bounds_exact"], ["1/2", "1"])
            readings.write_text(READINGS + "1,1,0\n")
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(result.stdout)
            self.assertIn(b"readings missing", result.stderr)


class EpochOffsetAudit(unittest.TestCase):
    def setUp(self):
        from tools.audit_device_shared_offset import audit_epochs

        self.audit = audit_epochs
        self.roster = b"device,slot,prediction\nA,0,0\nA,1,0\nB,0,2\n"
        self.readings = "device,slot,reading\nA,0,0\nB,0,0\nA,1,0\n"
        self.header = b"device,slot,epoch,offset_lower,offset_upper\n"
        self.assignments = b"A,0,E1,0,2\nA,1,E1,0,2\nB,0,E2,0,2\n"

    def run_case(self, assignments=None, digest=None):
        epochs = self.header + (self.assignments if assignments is None else assignments)
        return self.audit(self.roster, hashlib.sha256(self.roster).hexdigest(),
                          io.StringIO(self.readings), ".5", epochs,
                          hashlib.sha256(epochs).hexdigest() if digest is None else digest)

    def test_distinct_epochs_recover_simultaneous_coverage(self):
        single = self.run_case(self.assignments.replace(b"E2", b"E1"))
        separated = self.run_case()
        self.assertEqual(single["coverage_bounds_exact"], ["0", "1/2"])
        self.assertEqual(separated["coverage_bounds_exact"], ["0", "1"])
        self.assertEqual(separated["device_count"], 2)
        self.assertEqual(separated["slot_count"], 3)
        self.assertEqual(separated["epochs"]["E1"]["witness_offsets_exact"], ["5/4", "0"])
        self.assertEqual(separated["epochs"]["E2"]["witness_offsets_exact"], ["0", "3/2"])
        self.assertEqual(separated, self.run_case(b"".join(reversed(self.assignments.splitlines(True))))
                         | {"epochs_sha256": separated["epochs_sha256"]})

    def test_rejects_cross_epoch_devices_and_manifest_inconsistencies(self):
        for rows, error in (
            (self.assignments.replace(b"A,1,E1", b"A,1,E2"), "spans multiple epochs"),
            (self.assignments.replace(b"A,1,E1,0,2", b"A,1,E1,1,2"), "inconsistent offset range"),
            (self.assignments.replace(b"A,1", b"Q,1"), "not in frozen roster"),
            (self.assignments.replace(b"A,1", b"A,0"), "duplicate"),
            (self.assignments.splitlines(keepends=True)[0], "epochs missing 2 frozen slots"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.run_case(rows)
        with self.assertRaisesRegex(ValueError, "epochs SHA-256 mismatch"):
            self.run_case(digest="0" * 64)

    def test_epoch_cli_and_mode_selection(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            roster, readings, epochs = [path / (name + ".csv")
                                        for name in ("roster", "readings", "epochs")]
            roster.write_bytes(self.roster)
            readings.write_text(self.readings)
            manifest = self.header + self.assignments
            epochs.write_bytes(manifest)
            cmd = [sys.executable, str(script), str(roster), str(readings),
                   "--roster-sha256", hashlib.sha256(self.roster).hexdigest(),
                   "--radius", ".5", "--epochs", str(epochs)]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            cmd += ["--epochs-sha256", hashlib.sha256(manifest).hexdigest()]
            result = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout), self.run_case())
            self.assertEqual(subprocess.run(cmd + ["--offset-low", "0"], capture_output=True).returncode, 2)


class BoundedResidualCoverage(unittest.TestCase):
    def test_exact_product_grid(self):
        from itertools import product

        f = Fraction
        rng = random.Random(168)
        for _ in range(200):
            rows = [(rng.choice("ABC"), k, rng.randrange(-3, 4), rng.randrange(2))
                    for k in range(rng.randrange(1, 5))]
            radius = rng.randrange(3)
            predictions = (ROSTER + "".join(f"{d},{k},{p}\n" for d, k, p, h in rows)).encode()
            readings = READINGS + "".join(f"{d},{k},0\n" for d, k, p, h in rows)
            limits = ("device,slot,residual_limit\n" +
                      "".join(f"{d},{k},{h}\n" for d, k, p, h in rows)).encode()
            result = audit(predictions, hashlib.sha256(predictions).hexdigest(), io.StringIO(readings),
                           str(radius), "-2", "2", residuals_bytes=limits,
                           residuals_digest=hashlib.sha256(limits).hexdigest())

            def counts(offset):
                for errors in product(*(range(-4*h, 4*h+1) for d, k, p, h in rows)):
                    devices = {}
                    for (d, k, p, _), error in zip(rows, errors):
                        devices[d] = devices.get(d, True) and abs(p-offset-f(error, 4)) <= radius
                    yield sum(devices.values())

            # Integer bounds and centers give integer offset knots. Half-steps
            # cover open cells, and quarter-steps cover the resulting residual cells.
            observed = [n for k in range(-4, 5) for n in counts(f(k, 2))]
            self.assertEqual(result["covered_device_count_bounds"], [min(observed), max(observed)])
            low, high = map(f, result["witness_offsets_exact"])
            self.assertEqual([min(counts(low)), max(counts(high))], [min(observed), max(observed)])

    def test_cli_common_and_epochs_and_fail_closed(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, readings, residuals, epochs = [root / name for name in ("p", "y", "h", "e")]
            plan.write_text(ROSTER + "A,0,0\nB,0,2\n")
            readings.write_text(READINGS + "A,0,0\nB,0,0\n")
            epochs.write_text("device,slot,epoch,offset_lower,offset_upper\nA,0,1,0,0\nB,0,2,2,2\n")
            base = [sys.executable, str(script), str(plan), str(readings), "--radius", "1",
                    "--roster-sha256", hashlib.sha256(plan.read_bytes()).hexdigest()]
            common = ["--offset-low", "0", "--offset-high", "2"]

            def cli(params):
                return subprocess.run(base + params, capture_output=True)

            def bounds(params):
                p = cli(params)
                self.assertEqual(p.returncode, 0, p.stderr)
                return json.loads(p.stdout)["coverage_bounds_exact"]

            def with_limits(rows):
                residuals.write_text("device,slot,residual_limit\n" + rows)
                return ["--residuals", str(residuals), "--residuals-sha256",
                        hashlib.sha256(residuals.read_bytes()).hexdigest()]

            self.assertEqual(bounds(common), ["1/2", "1"])
            self.assertEqual(bounds(common + with_limits("A,0,0\nB,0,0\n")), ["1/2", "1"])
            self.assertEqual(bounds(common + with_limits("A,0,.5\nB,0,.5\n")), ["0", "1"])
            epoch_args = ["--epochs", str(epochs), "--epochs-sha256",
                          hashlib.sha256(epochs.read_bytes()).hexdigest()]
            self.assertEqual(bounds(epoch_args + with_limits("A,0,2\nB,0,1\n")), ["1/2", "1"])

            for rows in ("A,0,0\n", "A,0,-1\nB,0,0\n", "A,0,0\nA,0,0\n",
                         "C,0,1\nA,0,1\nB,0,0\n"):
                p = cli(common + with_limits(rows))
                self.assertEqual((p.returncode, p.stdout), (2, b""))
            args = with_limits("A,0,0\nB,0,0\n")
            for params in (args[:-2], args[:-1] + ["0"*64]):
                p = cli(common + params)
                self.assertEqual((p.returncode, p.stdout), (2, b""))


class JointEpochOffsetAudit(unittest.TestCase):
    @staticmethod
    def run_audit(rows, domains, radius="0", residual=False, joint=True):
        from tools.audit_device_shared_offset import audit_epochs

        roster = ("device,slot,prediction\n" + "".join(
            f"{d},{i},{p}\n" for i, (d, _, p, _) in enumerate(rows))).encode()
        readings = "device,slot,reading\n" + "".join(
            f"{d},{i},0\n" for i, (d, _, _, _) in enumerate(rows))
        epochs = ("device,slot,epoch,offset_lower,offset_upper\n" + "".join(
            f"{d},{i},{e},{domains[e][0]},{domains[e][1]}\n"
            for i, (d, e, _, _) in enumerate(rows))).encode()
        limits = ("device,slot,residual_limit\n" + "".join(
            f"{d},{i},{h}\n" for i, (d, _, _, h) in enumerate(rows))).encode()
        return audit_epochs(roster, hashlib.sha256(roster).hexdigest(), io.StringIO(readings),
                            str(radius), epochs, hashlib.sha256(epochs).hexdigest(), joint_epochs=joint,
                            residuals_bytes=limits if residual else None,
                            residuals_digest=hashlib.sha256(limits).hexdigest() if residual else None)

    def test_intact_denominator_and_old_default(self):
        rows = [("A", "early", -1, 0), ("A", "late", 1, 0),
                ("B", "early", 1, 0), ("B", "late", -1, 0)]
        domains = {"early": (-1, 1), "late": (-1, 1)}
        with self.assertRaisesRegex(ValueError, "spans multiple epochs"):
            self.run_audit(rows, domains, joint=False)
        actual = self.run_audit(rows, domains)
        self.assertEqual(actual["device_count"], 2)
        self.assertEqual(actual["covered_device_count_bounds"], [0, 1])
        self.assertEqual(actual["coverage_bounds_exact"], ["0", "1/2"])
        self.assertEqual(actual["witness_offsets_exact"][1], {"early": "-1", "late": "1"})

    def test_small_grid_with_and_without_residuals(self):
        from itertools import product

        rng = random.Random(20261203)
        for _ in range(100):
            rows = [(d, rng.choice("xy"), rng.randrange(-3, 4), rng.randrange(2))
                    for d in "ABC" for i in range(2)]
            domains = {e: (-1, 1) for _, e, _, _ in rows}
            radius = rng.randrange(3)

            def count(offset, sign):
                return sum(all(abs(offset[e] - p) <= radius + sign*h
                               for dev, e, p, h in rows if dev == d) for d in "ABC")

            grid = [dict(zip(domains, v)) for v in product(
                [Fraction(i, 2) for i in range(-2, 3)], repeat=len(domains))]
            for residual in (False, True):
                result = self.run_audit(rows, domains, radius, residual)
                a, b = (-1, 1) if residual else (0, 0)
                expected = [min(count(v, a) for v in grid), max(count(v, b) for v in grid)]
                self.assertEqual(result["covered_device_count_bounds"], expected, rows)
                witnesses = [{e: Fraction(v) for e, v in d.items()}
                             for d in result["witness_offsets_exact"]]
                self.assertEqual([count(witnesses[0], a), count(witnesses[1], b)], expected, rows)

    def test_work_cap_and_component_separation(self):
        domains = {f"e{i}": (-1, 1) for i in range(12)}
        # A single nontrivial box links all axes. A naive exhaustive search
        # would have 5**12 cells even though there is only one device.
        with self.assertRaisesRegex(ValueError, "exceeds work cap"):
            self.run_audit([("A", e, 0, 0) for e in domains], domains)
        result = self.run_audit([(e, e, 0, 0) for e in domains], domains)
        self.assertEqual(result["covered_device_count_bounds"], [0, 12])

    def test_cli_requires_manifest_and_opt_in(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
        with tempfile.TemporaryDirectory() as folder:
            roster, readings, epochs = (Path(folder, name) for name in ("p.csv", "r.csv", "e.csv"))
            roster.write_text("device,slot,prediction\nA,1,-1\nA,2,1\n")
            readings.write_text("device,slot,reading\nA,1,0\nA,2,0\n")
            epochs.write_text("device,slot,epoch,offset_lower,offset_upper\nA,1,x,-1,1\nA,2,y,-1,1\n")
            args = [sys.executable, str(script), str(roster), str(readings),
                    "--roster-sha256", hashlib.sha256(roster.read_bytes()).hexdigest(), "--radius", "0"]
            missing = subprocess.run(args+["--offset-low", "-1", "--offset-high", "1",
                                           "--joint-epochs"], capture_output=True)
            self.assertEqual(missing.returncode, 2)
            self.assertIn(b"requires --epochs", missing.stderr)
            args += ["--epochs", str(epochs), "--epochs-sha256",
                     hashlib.sha256(epochs.read_bytes()).hexdigest()]
            default = subprocess.run(args, capture_output=True)
            self.assertEqual(default.returncode, 2)
            self.assertIn(b"spans multiple epochs", default.stderr)
            accepted = subprocess.run(args+["--joint-epochs"], capture_output=True, check=True)
            self.assertEqual(json.loads(accepted.stdout)["coverage_bounds_exact"], ["0", "1"])
            links = Path(folder, "l.csv")
            links.write_text("epoch_a,epoch_b,max_difference\nx,y,1\n")
            linked_args = ["--links", str(links), "--links-sha256",
                           hashlib.sha256(links.read_bytes()).hexdigest()]
            refused = subprocess.run(args + linked_args, capture_output=True)
            self.assertEqual(refused.returncode, 2)
            self.assertIn(b"requires --joint-epochs", refused.stderr)
            linked = subprocess.run(args + ["--joint-epochs"] + linked_args,
                                    capture_output=True, check=True)
            self.assertEqual(json.loads(linked.stdout)["coverage_bounds_exact"], ["0", "0"])


class LinkedEpochAudit(unittest.TestCase):
    @staticmethod
    def run_audit(rows, domains, cap, radius="0", *, raw=None, digest=None, residuals=False):
        from tools.audit_device_shared_offset import audit_epochs
        roster = (ROSTER + "".join(f"{d},{i},{p}\n" for i, (d, e, p, h) in enumerate(rows))).encode()
        epoch = ("device,slot,epoch,offset_lower,offset_upper\n"
                 + "".join(f"{d},{i},{e},{domains[e][0]},{domains[e][1]}\n"
                           for i, (d, e, p, h) in enumerate(rows))).encode()
        y = READINGS + "".join(f"{d},{i},0\n" for i, (d, e, p, h) in enumerate(rows))
        links = raw if raw is not None else f"epoch_a,epoch_b,max_difference\nx,y,{cap}\n".encode()
        residual = ("device,slot,residual_limit\n"
                    + "".join(f"{d},{i},{h}\n" for i, (d, e, p, h) in enumerate(rows))).encode()
        sha = lambda v: hashlib.sha256(v).hexdigest()
        return audit_epochs(roster, sha(roster), io.StringIO(y), radius, epoch, sha(epoch),
                            joint_epochs=True, links_bytes=links, links_digest=digest or sha(links),
                            residuals_bytes=residual if residuals else None,
                            residuals_digest=sha(residual) if residuals else None)

    def test_coupled_counterexample_and_bad_inputs(self):
        domains = {"x": (-1, 1), "y": (-1, 1)}
        rows = [("a", "x", "-.875", 0), ("b", "y", ".875", 0)]
        out = self.run_audit(rows, domains, 1, ".125")
        self.assertEqual(out["coverage_bounds_exact"], ["0", "1/2"])
        self.assertEqual(out["cartesian_coverage_bounds_exact"], ["0", "1"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.run_audit(rows, domains, 1, digest="0" * 64)
        with self.assertRaisesRegex(ValueError, "exactly two epochs"):
            self.run_audit(rows[:1], domains, 1)
        with self.assertRaisesRegex(ValueError, "two distinct"):
            self.run_audit(rows, domains, 0, raw=b"epoch_a,epoch_b,max_difference\nx,x,1\n")
        with self.assertRaisesRegex(ValueError, "support is empty"):
            self.run_audit(rows, {"x": (-1, 0), "y": (1, 2)}, 0)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.run_audit(rows, domains, -1)

    def test_endpoint_and_equality_witnesses(self):
        from tools.audit_device_shared_offset import _linked_witness
        self.assertIsNone(_linked_witness((0, 2, False), (4, 6, False), 2))
        self.assertEqual(_linked_witness((2, 2, True), (4, 4, True), 2), (2, 4))
        self.assertEqual(_linked_witness((0, 2, False), (1, 1, True), 0), (1, 1))

    def test_against_exact_lattice_and_residual_extrema(self):
        from itertools import product
        rng = random.Random(4569)
        for _ in range(200):
            rows = [(rng.choice("ABC"), e, rng.randint(-2, 2), rng.randrange(2))
                    for e in "xy" * rng.randint(1, 3)]
            radius, cap = rng.randrange(3), rng.randrange(4)
            domains = {"x": (-2, 2), "y": (-2, 2)}
            out = self.run_audit(rows, domains, cap, str(radius), residuals=True)
            grid = [Fraction(i, 4) for i in range(-8, 9)]
            def count(offsets, sign):
                return sum(all(abs(offsets[e] - p) <= radius + sign * h
                               for name, e, p, h in rows if name == d)
                           for d in {r[0] for r in rows})
            admissible = [dict(zip("xy", (x, y))) for x, y in product(grid, repeat=2) if abs(x-y) <= cap]
            expect = [min(count(x, -1) for x in admissible), max(count(x, 1) for x in admissible)]
            self.assertEqual(out["covered_device_count_bounds"], expect)
            for sign, value, offsets in zip((-1, 1), expect, out["witness_offsets_exact"]):
                witness = {e: Fraction(t) for e, t in offsets.items()}
                self.assertTrue(all(-2 <= value <= 2 for value in witness.values()))
                self.assertLessEqual(abs(witness["x"] - witness["y"]), cap)
                self.assertEqual(count(witness, sign), value)

    def test_work_cap_applies_across_link_even_without_spanning_devices(self):
        rows = [(f"{e}{i}", e, i, 0) for e in "xy" for i in range(60)]
        with self.assertRaisesRegex(ValueError, "exceeds work cap"):
            self.run_audit(rows, {"x": (0, 60), "y": (0, 60)}, 0)


class WitnessDeviceAudit(unittest.TestCase):
    def test_cli_witness_membership_in_all_offset_modes(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_device_shared_offset.py"
        with tempfile.TemporaryDirectory() as folder:
            def write(name, body):
                path = Path(folder, name + ".csv")
                path.write_text(body, encoding="utf-8")
                return str(path), hashlib.sha256(path.read_bytes()).hexdigest()

            roster, digest = write("roster", ROSTER + "z,1,0\na,1,0\na,2,0\nm,1,3\n")
            readings, _ = write("readings", READINGS + "z,1,0\na,2,0\nm,1,0\na,1,0\n")
            rows = "z,1,x,-1,1\na,1,x,-1,1\na,2,{},-1,1\nm,1,y,-1,1\n"
            epoch_header = "device,slot,epoch,offset_lower,offset_upper\n"
            sep, sep_sha = write("separate", epoch_header + rows.format("x"))
            joint, joint_sha = write("joint", epoch_header + rows.format("y"))
            links, links_sha = write("links", "epoch_a,epoch_b,max_difference\nx,y,0\n")
            h, h_sha = write("residuals", "device,slot,residual_limit\nz,1,0\na,1,0\na,2,2\nm,1,0\n")
            base = [sys.executable, str(script), roster, readings, "--roster-sha256",
                    digest, "--radius", "1", "--residuals", h, "--residuals-sha256", h_sha]
            single = ["--offset-low", "-1", "--offset-high", "1"]
            separate = ["--epochs", sep, "--epochs-sha256", sep_sha]
            intact = ["--epochs", joint, "--epochs-sha256", joint_sha, "--joint-epochs"]
            linked = intact + ["--links", links, "--links-sha256", links_sha]

            def execute(flags):
                return json.loads(subprocess.run(base + flags, check=True, capture_output=True).stdout)

            for flags in (single, separate, intact, linked):
                with self.subTest(flags=flags):
                    out = execute(flags + ["--witness-devices"])
                    result = out.get("epochs", {"all": out})
                    for name, item in result.items():
                        evidence = item.pop("witness_devices")
                        expect = ([], []) if name == "y" else (["z"], ["a", "z"])
                        self.assertEqual(evidence["lower_covered_for_all_allowed_residuals"], expect[0])
                        self.assertEqual(evidence["upper_covered_for_some_allowed_residuals"], expect[1])
                        self.assertEqual(item["covered_device_count_bounds"], list(map(len, expect)))
                    self.assertEqual(out, execute(flags))
