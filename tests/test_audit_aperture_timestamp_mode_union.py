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

    def test_shared_mode_uses_independent_reference_not_settled_window(self):
        a = fixture(capture_id="a", settled=[-10, 10])
        b = fixture(capture_id="b", reference_start=[-10, -10], settled=[-10, 10])
        self.assertEqual(audit({"captures":[a,b]})["status"], "HOLD")
        report = audit({"captures":[a,b], "mode_coupling":"SHARED_MODE"})
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["jointly_compatible_modes"], ["END"])
        self.assertEqual(report["captures"][0]["possible_aperture_union"], [["-10","10"]])
        self.assertEqual(report["captures"][0]["modes"][-1]["status"], "EXCLUDED_BY_SHARED_MODE")
        # Shrinking a test window does not eliminate END as an admissible world.
        a["settled"] = [10,30]
        report = audit({"captures":[a,b], "mode_coupling":"SHARED_MODE"})
        self.assertEqual(report["status"], "HOLD")
        self.assertEqual(report["jointly_compatible_modes"], ["END"])

    def test_shared_conflict_and_offsets_remain_independent(self):
        a = fixture(capture_id="a", modes=["START"], settled=[10,30])
        b = fixture(capture_id="b", modes=["END"], settled=[-10,10])
        self.assertEqual(audit({"captures":[a,b]})["status"], "PASS")
        plan = {"captures":[a,b], "mode_coupling":"SHARED_MODE"}
        report = audit(plan)
        self.assertEqual(report["status"], "HOLD")
        self.assertEqual(report["jointly_compatible_modes"], [])
        self.assertEqual([r["status"] for r in report["captures"]], ["HOLD_NO_COMPATIBLE_MODE"]*2)
        b.update(modes=["START"], offset=[100,100], settled=[110,130])
        self.assertEqual(audit(plan)["status"], "PASS")
        with self.assertRaises(ValueError):
            audit({**plan,"mode_coupling":True})

    def test_shared_exact_oracle_for_separate_references_offsets_and_grids(self):
        shifts = {"START":0, "MIDPOINT":2, "END":4}
        controls = list(product([[0,1],[-1,0],[2,2]], [None,[0,0],[-1,1]],
                                [[0,4],[-4,10]], [list(shifts),["MIDPOINT","END"]]))
        for spec_a, spec_b in product(controls, repeat=2):
            rows = [fixture(capture_id=id_, aperture=4, tag=i, offset=s[0],
                            reference_start=s[1], settled=s[2], modes=s[3])
                    for i,(id_,s) in enumerate(zip(("a","b"),(spec_a,spec_b)))]
            worlds = []
            for mode, shift in shifts.items():
                starts = [[r["tag"]+off-shift for off in range(r["offset"][0],r["offset"][1]+1)
                           if mode in r["modes"] and (r["reference_start"] is None or
                               r["reference_start"][0] <= r["tag"]+off-shift <= r["reference_start"][1])]
                          for r in rows]
                worlds.extend((mode, pair) for pair in product(*starts))
            desired = bool(worlds) and all(
                all(r["settled"][0] <= x and x+4 <= r["settled"][1] for r,x in zip(rows,pair))
                for _,pair in worlds)
            out = audit({"captures":rows,"mode_coupling":"SHARED_MODE"})
            self.assertEqual(out["jointly_compatible_modes"], sorted({m for m,_ in worlds}))
            self.assertEqual(out["status"] == "PASS", desired)

    def test_shared_constant_touching_and_empty(self):
        a = fixture(capture_id="a", tag=0, aperture=2, modes=["START"],
                    offset=[0,2], reference_start=[0,1], settled=[1,3])
        b = fixture(capture_id="b", tag=10, aperture=4, modes=["START"],
                    offset=[1,2], reference_start=[11,12], settled=[11,15])
        plan = {"captures": [a,b], "mode_coupling": "SHARED_MODE"}
        self.assertEqual(audit(plan)["status"], "HOLD")
        plan["offset_coupling"] = "SHARED_CONSTANT_OFFSET"
        got = audit(plan)
        self.assertEqual(got["status"], "PASS")
        self.assertEqual(got["jointly_compatible_offsets"], {"START":["1","1"]})
        self.assertEqual([r["possible_aperture_union"] for r in got["captures"]],
                         [[["1","3"]], [["11","15"]]])
        a["settled"] = [0,2]
        got = audit(plan)
        self.assertEqual(got["status"], "HOLD")
        self.assertEqual(got["jointly_compatible_offsets"], {"START":["1","1"]})
        self.assertEqual(got["captures"][0]["modes"][0]["outside_witness"],
                         {"offset":"1","aperture":["1","3"]})
        b["reference_start"] = ["11.1",12]
        self.assertEqual(audit(plan)["jointly_compatible_offsets"], {})
        self.assertEqual(audit(plan)["status"], "HOLD")
        self.assertEqual(audit(plan)["captures"][0]["modes"][0]["status"],
                         "EXCLUDED_BY_SHARED_OFFSET")

    def test_shared_offset_world_enumeration(self):
        shifts = {"START":0,"MIDPOINT":2,"END":4}
        choices = list(product(((0,1),(-1,0),(1,2)),
                               (None,(-1,0),(0,1),(1,2)),
                               ((0,4),(-4,10))))
        for a,b in product(choices,repeat=2):
            captures = [fixture(capture_id=str(i)+"a", tag=i, aperture=4,
                                offset=list(spec[0]), reference_start=(
                                   None if spec[1] is None else list(spec[1])),
                                settled=list(spec[2])) for i,spec in enumerate((a,b))]
            # Direct enumeration avoids projecting away the shared value.
            worlds = {m:[o for o in range(-1,3) if all(
                r["offset"][0]<=o<=r["offset"][1] and
                (r["reference_start"] is None or r["reference_start"][0]
                 <= r["tag"]+o-shift <= r["reference_start"][1])
                for r in captures)] for m,shift in shifts.items()}
            got = audit({"captures":captures,"mode_coupling":"SHARED_MODE",
                         "offset_coupling":"SHARED_CONSTANT_OFFSET"})
            self.assertEqual(got["jointly_compatible_offsets"],
                             {m:list(map(str,(min(xs),max(xs)))) for m,xs in worlds.items() if xs})
            expected = any(worlds.values()) and all(
                r["settled"][0]<=r["tag"]+o-shifts[m] and
                r["tag"]+o-shifts[m]+4<=r["settled"][1]
                for m,xs in worlds.items() for o in xs for r in captures)
            self.assertEqual(got["status"]=="PASS", expected)

    def test_shared_offset_requires_explicit_mode_and_valid_declaration(self):
        for extra in ({"offset_coupling":"SHARED_CONSTANT_OFFSET"},
                      {"mode_coupling":"SHARED_MODE","offset_coupling":True}):
            with self.assertRaises(ValueError):
                audit({"captures":[fixture()],**extra})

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
