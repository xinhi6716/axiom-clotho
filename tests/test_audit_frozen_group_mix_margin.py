from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_frozen_group_mix_margin import audit


def fixture():
    groups = [{"group_id": g, "weight_lo": "1/4", "weight_hi": "3/4"} for g in "AB"]
    plan = {"max_loss": 1, "groups": groups, "cases": [
        {"case_id": "01", "group_id": "A"}, {"case_id": "02", "group_id": "B"}]}
    evidence = {"rows": [{"case_id": "01", "candidate_loss": [0, 0], "baseline_loss": [1, 1]},
                         {"case_id": "02", "candidate_loss": [1, 1], "baseline_loss": [0, 0]}]}
    return plan, evidence


class GroupMix(unittest.TestCase):
    def test_mixture_can_reverse_comparison_without_changing_data(self):
        a, b = fixture()
        value = audit(a, b)
        self.assertEqual((value["lower"], value["upper"], value["status"]),
                         ("-1/2", "1/2", "UNRESOLVED"))
        self.assertEqual(value["min_weights"], {"A": "3/4", "B": "1/4"})
        self.assertEqual(value["max_weights"], {"A": "1/4", "B": "3/4"})
        a["groups"][0]["weight_lo"] = "2/3"
        self.assertEqual(audit(a, b)["status"], "CANDIDATE_LOWER_FOR_ALL")

    def test_missing_assigned_cases_are_not_dropped_and_rows_are_sorted(self):
        a, b = fixture()
        a["cases"].append({"case_id": "03", "group_id": "A"})
        report = audit(a, b)
        self.assertEqual(report["groups"][0], {"group_id": "A", "planned": 2,
                         "has_unobserved_loss": 1, "difference_lower": "-1", "difference_upper": "0"})
        for value in (a["cases"], a["groups"], b["rows"]):
            value.reverse()
        self.assertEqual(audit(a, b), report)

    def test_exact_witnesses_match_exhaustive_small_mixtures_and_outcomes(self):
        a, b = fixture()
        for row_ranges in product(((0, 0), (0, 1), (1, 1)), repeat=4):
            for i, row in enumerate(b["rows"]):
                row.update(candidate_loss=list(row_ranges[2*i]), baseline_loss=list(row_ranges[2*i+1]))
            r = audit(a, b)
            vals = []
            for p in (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
                vals.extend(p*(c0-b0)+(1-p)*(c1-b1) for c0,b0,c1,b1 in product(*row_ranges))
            self.assertEqual(Fraction(r["lower"]), min(vals))
            self.assertEqual(Fraction(r["upper"]), max(vals))
            for field, which in (("min_weights", "lower"), ("max_weights", "upper")):
                w = {k: Fraction(v) for k, v in r[field].items()}
                self.assertEqual(sum(w.values()), 1)
                self.assertEqual(sum(w[g["group_id"]] * Fraction(g["difference_" + which])
                                     for g in r["groups"]), Fraction(r[which]))

    def test_impossible_weights_duplicate_roster_and_bad_lo_hi_rejected(self):
        a, b = fixture()
        impossible = deepcopy(a)
        for g in impossible["groups"]:
            g.update(weight_lo="2/3")
        for plan, evidence in ((impossible, b), (dict(a, cases=a["cases"]*2), b),
                               (a, {"rows": b["rows"]*2}),
                               (a, {"rows": [{"case_id": "missing", "candidate_loss": None,
                                              "baseline_loss": None}]}),
                               (a, {"rows": [{"case_id": "01", "candidate_loss": [1, 0],
                                              "baseline_loss": None}]})):
            with self.assertRaises(ValueError):
                audit(plan, evidence)

    def test_cli_pins_real_bytes(self):
        a, b = fixture()
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d)/"plan.json", Path(d)/"evidence.json"]
            cmd = [sys.executable, "-m", "tools.audit_frozen_group_mix_margin", *map(str, paths)]
            for name, obj, path in zip(("plan", "evidence"), (a, b), paths, strict=True):
                raw = json.dumps(obj).encode()
                path.write_bytes(raw)
                cmd += ["--expected-" + name + "-sha256", sha256(raw).hexdigest()]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            paths[1].write_bytes(paths[1].read_bytes()+b" ")
            r = subprocess.run(cmd, capture_output=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(r.stdout, b"")


if __name__ == "__main__":
    unittest.main()
