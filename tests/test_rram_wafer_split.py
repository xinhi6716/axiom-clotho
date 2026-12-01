from itertools import product
import json
from pathlib import Path
import sys
import tempfile
import unittest

from test_rram_group_split import cli

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from preflight_rram_group_split import wafer_support


def make(chip, rows):
    return [(chip, k, 0, "episode", "condition") for k in range(rows)]


class WaferGroupTests(unittest.TestCase):
    def test_three_role_literal_oracle(self):
        roles = {"fit": make("a", 1)+make("b", 2), "calibration": make("c", 3),
                 "evaluation": make("d", 4)+make("e", 5)}
        pairs = (("fit", "calibration"), ("fit", "evaluation"), ("calibration", "evaluation"))
        possible = (("L1","W1"),("L1","W2"),("L2","W1"),("L2","W2"))
        for choices in product(possible, repeat=5):
            lookup = dict(zip("abcde", choices))
            got = wafer_support(roles, lookup)
            pass_all = True
            for one, two in pairs:
                shared = set()
                right = 0
                for b in roles[two]:
                    if any(lookup[a[0]] == lookup[b[0]] for a in roles[one]):
                        shared.add(lookup[b[0]])
                        right += 1
                self.assertEqual(got["role_pairs"][one+"_vs_"+two],
                                 {"shared_wafer_units":len(shared),"right_rows_on_shared_wafers":right})
                pass_all &= not shared
            self.assertEqual(got["all_declared_wafer_roles_disjoint"], pass_all)

    def test_real_cli_partitions_scoped_wafers_and_checks_roster(self):
        fit, evaluation, calibration = make("a", 1), make("b", 2), make("c", 1)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/"wafer.csv"
            flag = ("--require-disjoint-wafers", str(file))
            def checked(rows, expected, *extra):
                file.write_text("chip,lot,wafer\n"+rows, encoding="utf-8")
                proc = cli(fit, evaluation, "chip", *flag, *extra, calibration=calibration)
                self.assertEqual(proc.returncode, expected, proc.stderr)
                self.assertNotIn("privateW", proc.stdout+proc.stderr)
                return json.loads(proc.stdout) if proc.stdout else None
            report = checked("a,lot1,privateW\nb,lot2,privateW\nc,lot1,w2\n", 0)
            self.assertTrue(report["declared_wafer_support"]["all_declared_wafer_roles_disjoint"])
            leaked = checked("a,lot1,privateW\nb,lot2,privateW\nc,lot2,privateW\n", 1)
            self.assertEqual(leaked["declared_wafer_support"]["role_pairs"]["calibration_vs_evaluation"],
                             {"shared_wafer_units":1,"right_rows_on_shared_wafers":2})
            for rows in ("a,l,w\nb,l,x\n", "a,l,w\nb,l,x\nc,l,unknown\n",
                         "a,l,w\nb,l,x\nc,l,y\nc,s,y\n", "a,l,w\nb,l,x\nc,l,y\nd,l,z\n"):
                self.assertIsNone(checked(rows, 2))
