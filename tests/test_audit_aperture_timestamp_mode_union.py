from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_aperture_timestamp_mode_union import audit


def fixture(**kw):
    return {"capture_id": "capture", "tag": 10, "aperture": 20, "offset": [0, 0],
            "settled": [0, 20], "modes": ["START", "MIDPOINT", "END"],
            "reference_start": None, **kw}


class ApertureModeUnion(unittest.TestCase):
    def test_no_midpoint_assumption_and_settled_not_reference(self):
        row = audit({"captures": [fixture()]})["captures"][0]
        self.assertEqual(row["status"], "HOLD_APERTURE_MAY_ESCAPE")
        self.assertEqual(row["possible_aperture_union"], [["-10", "30"]])
        modes = {m["mode"]: m for m in row["modes"]}
        self.assertEqual(modes["MIDPOINT"]["occupied"], ["0", "20"])
        self.assertEqual(modes["END"]["outside_witness"], {"offset":"0", "aperture":["-10","10"]})
        self.assertEqual(modes["START"]["outside_witness"], {"offset":"0", "aperture":["10","30"]})

    def test_independent_start_reference_can_resolve_or_keep_mode(self):
        passed = audit({"captures": [fixture(offset=[-1,1], reference_start=[0,0])]})
        self.assertEqual(passed["status"], "PASS")
        self.assertEqual(passed["captures"][0]["possible_aperture_union"], [["0","20"]])
        held = audit({"captures": [fixture(reference_start=[3,3])]})
        self.assertEqual(held["captures"][0]["status"], "HOLD_NO_COMPATIBLE_MODE")
        self.assertEqual(held["captures"][0]["possible_aperture_union"], [])

    def test_exact_endpoint_oracle(self):
        shifts = {"START":0, "MIDPOINT":2, "END":4}
        for tag, offset, ref, plateau in product(
            range(3), [[-2,0],[-1,1],[0,0]], [None,[-1,1],[0,0],[1,4]], [[0,4],[-4,10]]
        ):
            row = fixture(tag=tag, aperture=4, offset=offset, reference_start=ref, settled=plateau)
            got = audit({"captures":[row]})["captures"][0]
            # Integer feasible start enumeration suffices for these exact extrema
            # because all intersection endpoints in this fixture are integers.
            seen = []
            for mode in got["modes"]:
                starts = {tag + x - shifts[mode["mode"]] for x in range(offset[0],offset[1]+1)}
                starts = {s for s in starts if ref is None or ref[0]<=s<=ref[1]}
                if not starts:
                    self.assertEqual(mode["status"], "EXCLUDED_BY_START_REFERENCE")
                    continue
                seen += list(starts)
                self.assertEqual(mode["occupied"], [str(min(starts)), str(max(starts)+4)])
                if mode["outside_witness"]:
                    a,b=map(Fraction,mode["outside_witness"]["aperture"])
                    self.assertIn(a,starts)
                    self.assertTrue(a<plateau[0] or b>plateau[1])
            desired = ("HOLD_NO_COMPATIBLE_MODE" if not seen else "PASS_ALL_COMPATIBLE"
                       if min(seen)>=plateau[0] and max(seen)+4<=plateau[1]
                       else "HOLD_APERTURE_MAY_ESCAPE")
            self.assertEqual(got["status"],desired)

    def test_invalid_choices_timestamp_uncertainty_and_duplicates(self):
        for patch in ({"modes":["START","START"]}, {"modes":["AUTO"]},
                      {"modes":[[]]}, {"offset":[2,1]}, {"aperture":0},
                      {"reference_start":[1,0]}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                audit({"captures":[fixture(**patch)]})
        with self.assertRaises(ValueError):
            audit({"captures":[fixture(), fixture()]})

    def test_cli_hash_and_status(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"plan.json"
            path.write_text(json.dumps({"captures":[fixture()]}))
            cmd = [sys.executable, "-m", "tools.audit_aperture_timestamp_mode_union", str(path),
                   "--expected-plan-sha256", sha256(path.read_bytes()).hexdigest()]
            self.assertEqual(subprocess.run(cmd,capture_output=True).returncode,1)
            path.write_bytes(path.read_bytes()+b" ")
            bad=subprocess.run(cmd,capture_output=True)
            self.assertEqual(bad.returncode,2)
            self.assertEqual(bad.stdout,b"")


if __name__ == "__main__":
    unittest.main()
