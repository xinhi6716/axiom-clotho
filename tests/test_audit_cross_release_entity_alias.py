from copy import deepcopy
from hashlib import sha256
import itertools
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.audit_cross_release_entity_alias import audit


ROLES = ("TRAIN", "CALIBRATION", "VALIDATION", "TEST")
TOOL = Path(__file__).resolve().parents[1] / "tools/audit_cross_release_entity_alias.py"


def example():
    return {
        "canonical_entities": ["PHY-1", "PHY-2"],
        "aliases": [
            {"release_id": "v1", "nominal_id": "N100", "entity_id": "PHY-1", "evidence_sha256": "a"*64},
            {"release_id": "v2", "nominal_id": "N110", "entity_id": "PHY-1", "evidence_sha256": "b"*64},
            {"release_id": "v2", "nominal_id": "N100", "entity_id": "PHY-2", "evidence_sha256": "c"*64},
        ],
        "rows": [
            {"role": "TRAIN", "release_id": "v1", "nominal_id": "N100"},
            {"role": "TEST", "release_id": "v2", "nominal_id": "N110"},
        ],
    }


class DirectReleaseAudit(TestCase):
    def test_renamed_entity_leaks_but_reused_nominal_string_does_not(self):
        x = example()
        result = audit(x)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["reason_codes"], ["PHYSICAL_ENTITY_CROSSES_SPLITS"])
        conflict = result["cross_role_entities"][0]
        self.assertEqual(conflict["entity_id"], "PHY-1")
        self.assertEqual(conflict["by_role"]["TEST"][0]["evidence_sha256"], "b"*64)
        x["rows"][1]["nominal_id"] = "N100"
        self.assertEqual(audit(x)["status"], "PASS")

    def test_unknown_retains_denominator_and_one_role_is_not_a_split(self):
        x = example()
        x["rows"][1]["release_id"] = "unbound"
        result = audit(x)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["reason_codes"], ["UNKNOWN_NOMINAL_KEYS"])
        self.assertEqual(result["memberships_by_role"], {"TRAIN": 1, "TEST": 1})
        self.assertEqual(result["resolved_membership_count"], 1)
        x["rows"].pop()
        self.assertEqual(audit(x)["reason_codes"], ["NEED_AT_LEAST_TWO_NONEMPTY_ROLES"])

    def test_direct_resolution_rejects_chain_cycle_and_contradiction(self):
        for mutation in ("CHAIN", "AMBIGUITY", "REPEAT", "REPEATED_ENTITY", "BAD_DIGEST"):
            x = example()
            if mutation == "CHAIN":
                x["aliases"][0]["entity_id"] = x["aliases"][1]["nominal_id"]
            elif mutation in ("AMBIGUITY","REPEAT"):
                new = deepcopy(x["aliases"][0])
                if mutation == "AMBIGUITY":
                    new["entity_id"] = "PHY-2"
                x["aliases"].append(new)
            elif mutation == "REPEATED_ENTITY":
                x["canonical_entities"].append("PHY-1")
            elif mutation == "BAD_DIGEST":
                x["aliases"][0]["evidence_sha256"] = ""
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                audit(x)

    def test_two_aliases_in_one_role_count_once(self):
        x = example()
        x["rows"][1]["role"] = "TRAIN"
        x["rows"].append({"role":"CALIBRATION","release_id":"v2","nominal_id":"N100"})
        result = audit(x)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["memberships_by_role"], {"TRAIN":2,"CALIBRATION":1})
        self.assertEqual(result["resolved_entity_counts_by_role"], {"TRAIN":1,"CALIBRATION":1})

    def test_independent_pairwise_overlap_oracle(self):
        rng = Random(417)
        for _ in range(400):
            x = example()
            x["rows"] = []
            selected = rng.sample(list(itertools.product(ROLES, range(4))), rng.randint(1,16))
            keys = [("v1","N100",1),("v2","N110",1),("v2","N100",2),("v3","N100",0)]
            for role, idx in selected:
                release, nominal, _ = keys[idx]
                x["rows"].append({"role":role,"release_id":release,"nominal_id":nominal})
            by_role = {r:{keys[idx][2] for role,idx in selected if role==r}-{0} for r in ROLES}
            conflicts = set().union(*(by_role[i]&by_role[j] for i,j in itertools.combinations(ROLES,2)))
            expected_ok = not conflicts and not any(idx==3 for _,idx in selected) and len({r for r,_ in selected})>=2
            result = audit(x)
            self.assertEqual(result["status"]=="PASS", expected_ok)
            self.assertEqual({f"PHY-{i}" for i in conflicts},{r["entity_id"] for r in result["cross_role_entities"]})

    def test_cli_independently_pins_both_inputs(self):
        x = example()
        x["rows"][1]["nominal_id"] = "N100"
        names = ("links", "memberships")
        values = ({k:v for k,v in x.items() if k!="rows"}, {"rows":x["rows"]})
        with TemporaryDirectory() as d:
            paths = [Path(d)/n for n in names]
            raw = [json.dumps(v).encode() for v in values]
            for p,b in zip(paths,raw):
                p.write_bytes(b)
            cmd = [sys.executable,str(TOOL),*map(str,paths)]
            for name,b in zip(names,raw):
                cmd += ["--expected-"+name+"-sha256",sha256(b).hexdigest()]
            yes = subprocess.run(cmd,capture_output=True,check=False,text=True)
            self.assertEqual(yes.returncode,0,yes.stdout)
            for p,b in zip(paths,raw):
                p.write_bytes(b+b" ")
                no = subprocess.run(cmd,capture_output=True,check=False,text=True)
                self.assertEqual(no.returncode,2,no.stdout)
                self.assertEqual(json.loads(no.stdout)["status"],"HOLD")
                p.write_bytes(b)
