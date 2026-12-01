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
