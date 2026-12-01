from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    from audit_rram_initial_state import audit
finally:
    sys.path.pop(0)


def fixture(steps, bands=(), initial=(0, 4)):
    return {
        "schema": "rram-initial-state-audit-v1",
        "rails": [0, 4],
        "increments": list(steps),
        "initial_state": list(initial),
        "observations": [
            {"applied_steps": n, "state_band": list(band)} for n, band in bands
        ],
    }


def run_direct(initial, commands):
    # Iterate the rail rule directly; no compact map or inverse.
    for step in commands:
        initial += step
        if initial < 0:
            initial = Fraction(0)
        if initial > 4:
            initial = Fraction(4)
    return initial


def span(xs):
    return [str(min(xs)), str(max(xs))] if xs else None


class InitialStateAudit(unittest.TestCase):
    def test_late_exact_read_can_leave_initial_state_ambiguous(self):
        out = audit(fixture((4, -2), [(2, (2, 2))]))
        self.assertTrue(out["final"]["unique_current_state"])
        self.assertFalse(out["final"]["unique_initial_state"])
        self.assertEqual(out["final"]["feasible_initial_band"], ["0", "4"])
        self.assertEqual(out["final"]["initial_band_width"], "4")
        self.assertIsNone(out["first_inconsistent_prefix"])

    def test_partially_saturated_endpoint_exact_read_is_one_sided(self):
        out = audit(fixture((2,), [(1, (4, 4))]))
        self.assertEqual(out["final"]["feasible_initial_band"], ["2", "4"])
        out = audit(fixture((-2,), [(1, (0, 0))]))
        self.assertEqual(out["final"]["feasible_initial_band"], ["0", "2"])

    def test_interior_read_and_earlier_observation_tighten_later_decisions(self):
        out = audit(fixture((2, -1, 4), [(1, ("7/2", "7/2")), (2, (2, 3))]))
        self.assertEqual(out["checkpoints"][0]["feasible_initial_band"], ["3/2", "3/2"])
        self.assertEqual(out["checkpoints"][1]["prior_compatible_state_band"], ["5/2", "5/2"])
        self.assertTrue(out["final"]["unique_initial_state"])
        self.assertEqual(out["final"]["compatible_state_band"], ["4", "4"])

    def test_individually_feasible_observations_can_jointly_conflict(self):
        out = audit(fixture((1, -1), [(0, (0, 0)), (1, (2, 2)), (2, (0, 3))]))
        self.assertEqual(out["first_inconsistent_prefix"], 1)
        self.assertEqual(out["checkpoints"][1]["prior_compatible_state_band"], ["1", "1"])
        self.assertIsNone(out["final"]["feasible_initial_band"])
        self.assertIsNone(out["final"]["compatible_state_band"])
        self.assertFalse(out["final"]["unique_current_state"])

    def test_half_tick_exhaustive_oracle(self):
        candidates = [Fraction(i, 2) for i in range(1, 8)]
        bands = [(0, "1/2"), ("1/2", "5/2"), (1, 3), ("7/2", "7/2"), (3, 4)]
        for commands in product((-4, -2, 0, 1, 4), repeat=3):
            for a, b in product(bands, repeat=2):
                out = audit(fixture(commands, [(1, a), (2, b)], ("1/2", "7/2")))
                compatible = candidates
                first = None
                for n, endpoints, record in zip((1, 2), (a, b), out["checkpoints"]):
                    lo, hi = map(Fraction, endpoints)
                    self.assertEqual(record["prior_compatible_state_band"],
                                     span([run_direct(x, commands[:n]) for x in compatible]))
                    compatible = [x for x in compatible if lo <= run_direct(x, commands[:n]) <= hi]
                    if not compatible and first is None:
                        first = n
                    self.assertEqual(record["feasible_initial_band"], span(compatible))
                    self.assertEqual(record["compatible_state_band"],
                                     span([run_direct(x, commands[:n]) for x in compatible]))
                self.assertEqual(out["first_inconsistent_prefix"], first)
                self.assertEqual(out["final"]["compatible_state_band"],
                                 span([run_direct(x, commands) for x in compatible]))

    def test_validation_and_no_observations(self):
        out = audit(fixture((1,), initial=("1/3", "2/3")))
        self.assertEqual(out["final"]["compatible_state_band"], ["4/3", "5/3"])
        self.assertEqual(out["final"]["initial_band_width"], "1/3")
        self.assertEqual(out["checkpoints"], [])
        for bad in [
            fixture((1,), [(1, (1, 2)), (1, (2, 3))]),
            fixture((1,), [(True, (1, 2))]),
            fixture((1,), [(2, (1, 2))]),
            fixture((1,), [(0, (True, 2))]),
            fixture((1,), [(0, ("1/0", 2))]),
            fixture((1,), initial=(-1, 3)),
            fixture((1,), initial=(1.0, 3)),
            fixture((1,), initial=(3, 2)),
            {**fixture((1,)), "measured_current": []},
        ]:
            with self.assertRaises(ValueError):
                audit(bad)

    def test_cli_roundtrip_and_duplicate_key(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "read-bands.json"
            raw = json.dumps(fixture((2,), [(1, (2, 3))])).encode()
            path.write_bytes(raw)
            cmd = [sys.executable, str(TOOLS / "audit_rram_initial_state.py"), str(path)]
            seen = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(seen.stdout)["sequence_sha256"],
                             hashlib.sha256(raw).hexdigest())
            self.assertEqual(json.loads(seen.stdout)["final"]["feasible_initial_band"], ["0", "1"])
            path.write_bytes(b'{"rails":[],"rails":[]}')
            bad = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual((bad.returncode, bad.stdout), (2, ""))
            self.assertIn("duplicate JSON key", bad.stderr)
