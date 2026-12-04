import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

from tools.audit_wgfmu_aperture_containment import audit


def payload(stamps, duration, role="START", plateau=(20, 40), offset=(-1, 1)):
    def us(x):
        return str(Fraction(x) / 1_000_000)
    return {"time_role": role, "attained_plateau_s": list(map(us, plateau)),
            "common_offset_s": list(map(us, offset)),
            "events": [{"event_id": "E"+str(i), "time_s": us(t), "aperture_s": us(duration)}
                       for i, t in enumerate(stamps)]}


class ApertureContainment(unittest.TestCase):
    def test_integration_beyond_nominal_timestamp(self):
        borderline = audit(payload([37], 4))
        self.assertEqual(borderline["status"], "CONTINGENT")
        self.assertEqual(borderline["events"][0]["attained_clock_envelope_s"],
                         ["9/250000", "21/500000"])
        boundary = audit(payload([35], 4))
        self.assertEqual(boundary["status"], "PASS")
        self.assertEqual(audit(payload([38], 4))["status"], "FAIL")
        self.assertEqual(audit(payload([36], 4))["status"], "CONTINGENT")

    def test_common_offset_cannot_be_chosen_independently(self):
        # Early event requires +1, late event requires -1.
        result = audit(payload([19, 37], 4))
        self.assertEqual(result["events"][0]["feasible_offset_s"], ["1/1000000"]*2)
        self.assertEqual(result["events"][1]["feasible_offset_s"], ["-1/1000000"]*2)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["limiting_events"], {"lower": "E0", "upper": "E1"})
        self.assertIsNone(result["feasible_common_offset_s"])

    def test_semantics_and_positive_width(self):
        for role, t in [("START", 35), ("CENTER", 37), ("END", 39)]:
            with self.subTest(role=role):
                result = audit(payload([t], 4, role))
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["events"][0]["reported_aperture_s"],
                                 ["7/200000", "39/1000000"])
        self.assertEqual(audit(payload([20], 21))["status"], "FAIL")
        self.assertIsNone(audit(payload([20], 21))["events"][0]["allowed_offset_s"])

    def test_exhaustive_finite_lattice_oracle(self):
        rng = random.Random(624)
        for trial in range(300):
            begin = rng.randrange(-5, 8)
            stop = begin + rng.randrange(1, 9)
            low = rng.randrange(-5, 1)
            high = low + rng.randrange(0, 9)
            stamps = [rng.randrange(-8, 12) for _ in range(rng.randrange(1, 5))]
            width = rng.randrange(1, 8)
            role = rng.choice(("START", "CENTER", "END"))
            result = audit(payload(stamps, width, role, (begin, stop), (low, high)))
            shift_space = [Fraction(a, 2) for a in range(2*low, 2*high+1)]
            valid = []
            for shift in shift_space:
                points = [tuple(t + shift + Fraction(i*width, 2) for i in
                                {"START": (0, 2), "CENTER": (-1, 1), "END": (-2, 0)}[role])
                          for t in stamps]
                if all(begin <= a <= b <= stop for a, b in points):
                    valid.append(shift)
            # All endpoints are on the half-microsecond lattice.
            expected = "PASS" if valid == shift_space else "CONTINGENT" if valid else "FAIL"
            span = [Fraction(x)*1_000_000 for x in result["feasible_common_offset_s"]] if valid else None
            self.assertEqual(result["status"], expected, trial)
            self.assertEqual(span, [valid[0], valid[-1]] if valid else None, trial)

    def test_validation_and_byte_pin(self):
        for bad in (payload([20], 0), payload([], 1), payload([20], 1, "NOMINAL"),
                    payload([20], 1, plateau=(20, 20)), payload([20], 1, offset=(1, -1))):
            with self.assertRaises(ValueError):
                audit(bad)
        row = payload([20], 1)
        row["events"] *= 2
        with self.assertRaises(ValueError):
            audit(row)

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"receipt.json"
            raw = json.dumps(payload([35], 4)).encode()
            p.write_bytes(raw)
            cmd = [sys.executable, str(root/"tools/audit_wgfmu_aperture_containment.py"), str(p),
                   "--expected-sha256", hashlib.sha256(raw).hexdigest()]
            passed = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(passed.stdout)["status"], "PASS")
            p.write_bytes(raw+b" ")
            blocked = subprocess.run(cmd, capture_output=True)
            self.assertEqual(blocked.returncode, 2)
            self.assertFalse(blocked.stdout)
