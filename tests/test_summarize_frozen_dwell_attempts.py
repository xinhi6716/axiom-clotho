from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.summarize_frozen_dwell_attempts import summarize


def toy():
    return {"administrative_end_s": 2,
            "arms": {a: {"protocol_id": a + "_p",
                         "reads": [{"read_id": "early", "aperture_s": ["1/4", "1/2"]},
                                   {"read_id": "edge", "aperture_s": [2, 2]},
                                   {"read_id": "late", "aperture_s": [3, 4]}]}
                     for a in ("short", "long")},
            "roster": [{"attempt_id": t, "device_id": d, "arm": a}
                       for t, d, a in [("s1","d1","short"),("s2","d1","short"),
                                       ("s3","d2","short"),("l1","d1","long"),
                                       ("l2","d3","long"),("l3","d3","long")]]}


def att(aid, *flags):
    return {"attempt_id": aid, "protocol_id": ("short" if aid[0] == "s" else "long") + "_p",
            "rows": [{"read_id": rid, "flag": flag} for rid, flag in flags]}


class FrozenDwell(unittest.TestCase):
    def test_all_assigned_bounds_and_device_scope(self):
        p = toy()
        r = {"attempts": [att("s1", ("early", True)),
                          att("s2", ("edge", False)),
                          att("l1", ("edge", False), ("late", True)),
                          att("l2", ("early", True), ("late", False)),
                          att("l3", ("early", False), ("late", True))]}
        out = summarize(p, r)
        self.assertEqual(out["status"], "INCOMPLETE")
        self.assertEqual(out["administrative_end_s"], "2")
        self.assertEqual(out["arms"]["short"]["observed_positive"], ["1/3","2/3"])
        self.assertEqual(out["arms"]["long"]["observed_positive"], ["0","2/3"])
        self.assertEqual(out["arms"]["short"]["devices"]["d1"]["observed_positive"], ["1/2","1/2"])
        self.assertEqual(out["arms"]["long"]["devices"]["d3"]["unresolved"], 2)
        observed = {a["attempt_id"]: (a["state"], a["label"]) for a in out["attempts"]}
        self.assertEqual(observed, {"s1":("LEFT","EVENT"),
                                    "s2":("RIGHT_ADMINISTRATIVE","NO_EVENT"),
                                    "s3":("OMITTED_ATTEMPT","UNKNOWN"),
                                    "l1":("RIGHT_ADMINISTRATIVE","NO_EVENT"),
                                    "l2":("CONTRADICTION","UNKNOWN"),
                                    "l3":("UNRESOLVED","UNKNOWN")})

    def test_administrative_extent_and_complete(self):
        p = toy()
        r = {"attempts":[att(t["attempt_id"], ("early", False), ("edge", True))
                         for t in p["roster"]]}
        out = summarize(p, r)
        self.assertEqual(out["status"], "COMPLETE")
        self.assertEqual(out["arms"]["short"]["observed_positive"], ["1","1"])
        self.assertTrue(all(a["state"] == "INTERVAL" for a in out["attempts"]))
        p["administrative_end_s"] = "3/2"
        out = summarize(p, r)
        self.assertEqual(out["status"], "INCOMPLETE")
        self.assertEqual(out["arms"]["short"]["observed_positive"], ["0","1"])

    def test_bad_structural_receipts_fail_closed(self):
        p = toy()
        extra = deepcopy(att("s1")); extra["protocol_id"] = "long_p"
        for r in ({"attempts":[extra]}, {"attempts":[att("s1"), att("s1")]},
                  {"attempts":[att("s4")]}, {"attempts":[att("s1", ("unknown_id", False))]},
                  {"attempts":[att("l2", ("edge", 1))]}):
            with self.subTest(receipt=r), self.assertRaises(ValueError):
                summarize(p,r)

    def test_invalid_frozen_rosters_fail_even_if_omitted(self):
        p = toy()
        p["roster"][-1]["attempt_id"] = "s1"
        with self.assertRaises(ValueError):
            summarize(p, {"attempts":[]})
        p = toy()
        p["arms"]["long"]["reads"].reverse()
        with self.assertRaises(ValueError):
            summarize(p, {"attempts":[]})

    def test_cli_pinned_complete_and_all_omitted(self):
        p, r = toy(), {"attempts":[]}
        script = Path(__file__).resolve().parents[1] / "tools" / "summarize_frozen_dwell_attempts.py"
        with tempfile.TemporaryDirectory() as d:
            files, digests = [], []
            for name, obj in (("plan",p),("receipt",r)):
                path = Path(d)/(name+".json")
                data = json.dumps(obj).encode()
                path.write_bytes(data)
                files.append(str(path)); digests.append(sha256(data).hexdigest())
            args = [sys.executable,str(script),*files,
                    "--expected-plan-sha256",digests[0],"--expected-receipt-sha256"]
            ok = subprocess.run(args+[digests[1]],capture_output=True,text=True)
            self.assertEqual(ok.returncode,0,ok.stderr)
            out = json.loads(ok.stdout)
            self.assertEqual(out["plan_sha256"], digests[0])
            self.assertEqual(out["status"], "INCOMPLETE")
            self.assertEqual(out["arms"]["long"]["observed_positive"], ["0","1"])
            self.assertEqual(subprocess.run(args+["0"*64],capture_output=True).returncode,2)
