from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_switch_read_disturb_budget import audit

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_read_disturb_budget.py"


def slot(name, aperture, v=1, i="1/10", duration=1):
    return {"slot_id": name, "aperture_s": aperture, "abs_voltage_max_v": v,
            "abs_current_max_a": i, "duration_max_s": duration}


def make(base, added, limit=1, horizon=(0, 10)):
    return {"horizon_s": list(horizon), "energy_limit_j": limit,
            "schedules": {"baseline": base, "augmented": base+added}}


def encode(doc):
    raw = json.dumps(doc).encode()
    return raw, sha256(raw).hexdigest()


class ReadBudgetTests(unittest.TestCase):
    def test_bound_and_aperture_touch(self):
        out = audit(*encode(make([slot("old", [2, 4])],
                                 [slot("early", [0, 2], 2, "1/5", "1/2")], "3/10")))
        self.assertEqual(out["status"], "WITHIN_DECLARED_UPPER_LIMIT")
        self.assertEqual(out["additional_energy_upper_bound_j"], "1/5")
        self.assertEqual(out["schedules"]["augmented"]["all_slot_energy_upper_bound_j"], "3/10")
        self.assertEqual(out["schedules"]["augmented"]["all_slot_aperture_coverage_fraction"], "2/5")

    def test_unknown_not_zero(self):
        out = audit(*encode(make([slot("old", None, i=None)], [slot("new", [1, 2])])))
        self.assertEqual(out["status"], "HOLD_UNKNOWN_APERTURE_OR_BOUND")
        self.assertEqual(out["additional_energy_upper_bound_j"], "1/10")
        self.assertIsNone(out["schedules"]["augmented"]["all_slot_energy_upper_bound_j"])
        self.assertIsNone(out["schedules"]["augmented"]["all_slot_aperture_union_s"])
        self.assertEqual(out["schedules"]["augmented"]["unknown_aperture_slots"], ["old"])

    def test_nested_overlap_detected_and_union_not_double_counted(self):
        out = audit(*encode(make([slot("old", [0, 7])], [slot("nested", [1, 3]), slot("late", [4, 8])])))
        self.assertEqual(out["status"], "HOLD_OVERLAPPING_APERTURES")
        self.assertEqual(out["schedules"]["augmented"]["known_aperture_union_s"], "8")
        self.assertEqual(out["schedules"]["augmented"]["overlap_witnesses"], [["old","nested"],["old","late"]])

    def test_original_preservation_and_validity(self):
        x = make([slot("old", [1, 2])], [slot("early", [0, 1])])
        x["schedules"]["augmented"][0] = slot("old", [2, 3])
        with self.assertRaisesRegex(ValueError, "preserve"):
            audit(*encode(x))
        with self.assertRaisesRegex(ValueError, "duration"):
            audit(*encode(make([], [slot("bad", [0, 1], duration=2)])))
        with self.assertRaisesRegex(ValueError, "horizon"):
            audit(*encode(make([], [slot("bad", [9, 11])])))

    def test_integer_tick_enumeration_oracle(self):
        gen = random.Random(412)
        for _ in range(600):
            rows = []
            energy = Fraction(0)
            ticks = [0]*20
            for j in range(gen.randrange(1,9)):
                lo = gen.randrange(20)
                hi = gen.randrange(lo+1,21)
                v,i,dt = gen.randrange(6),gen.randrange(6),gen.randrange(0,hi-lo+1)
                rows.append(slot(str(j),[lo,hi],v,i,dt))
                for k in range(lo,hi):
                    ticks[k] += 1
                for _ in range(dt):
                    energy += sum(i for _ in range(v))
            limit = gen.randrange(30)
            out = audit(*encode(make(rows[:1],rows[1:] or [slot("dummy",[20,21],0,0,0)],
                                    limit,(0,21))))
            self.assertEqual(out["schedules"]["augmented"]["known_aperture_union_s"],
                             str(sum(x>0 for x in ticks)+int(len(rows)==1)))
            expect = ("HOLD_OVERLAPPING_APERTURES" if max(ticks)>1 else
                      "UPPER_BOUND_EXCEEDS_LIMIT" if energy>limit else "WITHIN_DECLARED_UPPER_LIMIT")
            self.assertEqual(out["status"],expect)
            self.assertEqual(out["schedules"]["augmented"]["all_slot_energy_upper_bound_j"],str(energy))

    def test_cli_distinguishes_budget_from_invalid_pin(self):
        raw,pin = encode(make([slot("old", [2, 4])], [slot("early", [0, 2])], "1/10"))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"plan.json"
            f.write_bytes(raw)
            cmd = [sys.executable,str(SCRIPT),str(f),"--expected-sha256",pin]
            p = subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(p.returncode,1,p.stderr)
            self.assertEqual(json.loads(p.stdout)["status"],"UPPER_BOUND_EXCEEDS_LIMIT")
            f.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,2)


if __name__ == "__main__":
    unittest.main()
