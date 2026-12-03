from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_paired_assignment_reference import audit

FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_paired_assignment_reference.py"


def receipt(rows, alpha="1/20"):
    raw = json.dumps({"paired_site_contrasts": rows, "alpha": alpha}).encode()
    return raw, sha256(raw).hexdigest()


class PairedAssignmentReference(unittest.TestCase):
    def test_wafer_level_control_rejects_zero_vs_naive(self):
        t = audit(*receipt([[1]*4 for _ in range(4)]))
        self.assertEqual(t["all_positive_assignment"], {"wafer_pair": "1/16", "chip_pair": "1/65536"})
        self.assertEqual(t["null_rejection"]["wafer_pair"]["wafer_pair"]["rate"], "0")
        self.assertEqual(t["null_rejection"]["wafer_pair"]["chip_pair"]["rate"], "5/16")

    def test_wrong_reference_can_fail_in_opposite_direction(self):
        rows = [[1,2,-1,2], [3,-2,1,2], [2,-2,1,-1], [-1,-1,3,1]]
        t = audit(*receipt(rows))
        self.assertEqual(t["all_positive_assignment"], {"wafer_pair": "1/8", "chip_pair": "6805/65536"})
        self.assertEqual(t["null_rejection"]["chip_pair"]["wafer_pair"]["reject_assignments"], 3953)
        self.assertEqual(t["null_rejection"]["chip_pair"]["chip_pair"]["reject_assignments"], 2095)

    def test_zero_tie_and_cli_pin(self):
        raw, pin = receipt([[0,0],[0,0]])
        with TemporaryDirectory() as d:
            p = Path(d)/"receipt.json"
            p.write_bytes(raw)
            args = [sys.executable, str(FILE), str(p), "--expected-sha256", pin]
            proc = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["all_positive_assignment"], {"wafer_pair":"1","chip_pair":"1"})
            p.write_bytes(raw+b" ")
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
        with self.assertRaises(ValueError):
            audit(*receipt([[1], [2,3]]))
        with self.assertRaises(ValueError):
            audit(*receipt([[False]]))

    def test_exhaustive_reference_for_small_designs(self):
        rng = random.Random(12604)
        for _ in range(400):
            rows = [[rng.randint(-3,3) for _ in range(3)] for __ in range(3)]
            actual = audit(*receipt(rows,"1/10"))
            sums = {"wafer_pair": [sum(x) for x in rows], "chip_pair": sum(rows, [])}
            truth = {key: [sum(a*b for a,b in zip(s,w)) for s in product((-1,1), repeat=len(w))]
                     for key,w in sums.items()}
            for k,a in truth.items():
                for ref,b in truth.items():
                    p = {s: sum(t>=s for t in b)/Fraction(len(b)) for s in set(a)}
                    wanted = Fraction(sum(p[s] <= Fraction(1,10) for s in a),len(a))
                    self.assertEqual(actual["null_rejection"][k][ref]["rate"], str(wanted))


if __name__ == "__main__":
    unittest.main()
