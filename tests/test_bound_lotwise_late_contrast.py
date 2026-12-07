from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.bound_lotwise_late_contrast import audit


def receipt(*lots):
    return dict(
        roster_id="roster-v1", endpoint_scope_id="fixed-100ks",
        a_condition_id="condition-A", b_condition_id="condition-B",
        frozen_disjoint_exhaustive_lots=True, primary_outcomes_defined_binary=True,
        lots=[
            dict(lot_id=f"lot-{i}", cells=[
                dict(cell_id=f"cell-{i}-{j}", a_primary=a, b_primary=b)
                for j, (a, b) in enumerate(lot)
            ]) for i, lot in enumerate(lots)
        ],
    )


def literal(rows, assignment):
    numbers = iter(assignment)
    terms = [
        [tuple(next(numbers) if outcome is None else outcome for outcome in cell)
         for cell in lot] for lot in rows
    ]
    sums = [sum(a-b for a,b in lot) for lot in terms]
    lots = [Fraction(s,len(lot)) for s,lot in zip(sums,terms)]
    return (sum(lots)/len(lots), Fraction(sum(sums),sum(map(len,terms))),
            min(lots), max(lots))


class LotwiseContrastTest(unittest.TestCase):
    @staticmethod
    def with_total(data, total, **changes):
        data["pooled_primary_total"] = {k:data[k] for k in (
            "roster_id", "endpoint_scope_id", "a_condition_id", "b_condition_id")}
        data["pooled_primary_total"].update(
            same_frozen_roster_primary_outcomes=True, signed_primary_total=total, **changes)
        return data

    def test_conditional_total_extrema_and_replay_on_all_literal_completions(self):
        cell_types = tuple(product((0,1,None), repeat=2))
        for triad in product(cell_types, repeat=3):
            rows = (triad[:1], triad[1:])
            triples = []
            for missing in product((0,1),repeat=sum(x is None for c in triad for x in c)):
                pos = iter(missing)
                sums = []
                for lot in rows:
                    cells = [[next(pos) if x is None else x for x in cell] for cell in lot]
                    sums.append(sum(a-b for a,b in cells))
                triples.append((sum(sums), Fraction(sums[0],1), Fraction(sums[1],2)))
            doc = receipt(*rows)
            default = audit(doc)
            for count in sorted({g[0] for g in triples}):
                eligible = [(a,b) for x,a,b in triples if x == count]
                means = [(a+b)/2 for a,b in eligible]
                out = audit(self.with_total(doc,count))
                conditioned = out.pop("given_pooled_primary_total")
                self.assertEqual(out,default)
                self.assertEqual(conditioned["equal_lot_bounds"],[str(min(means)),str(max(means))])
                self.assertEqual(conditioned["per_lot_bounds_in_input_order"],
                    [[str(min(s)),str(max(s))] for s in zip(*eligible)])
                uniform = ("A_GREATER" if all(min(x)>0 for x in eligible) else
                           "B_GREATER" if all(max(x)<0 for x in eligible) else None)
                self.assertEqual(conditioned["all_lots_strict_direction"],uniform)
                for end, expected in (("lower",min(means)),("upper",max(means))):
                    witness = {(r["cell_id"],r["arm"]):r["value"]
                               for r in conditioned["endpoint_witnesses"][end]}
                    miss = [(f"cell-{i}-{j}",arm) for i,lot in enumerate(rows)
                            for j,cell in enumerate(lot) for x,arm in zip(cell,("A","B"))
                            if x is None]
                    self.assertEqual(set(witness), set(miss))
                    actual = literal(rows,[witness[k] for k in miss])
                    self.assertEqual((actual[0],actual[1]),(expected,Fraction(count,3)))

    def test_total_qualifies_same_original_roster_and_wrong_total_can_remain_feasible(self):
        rows = ([(None,None),(0,1)], [(1,1),(None,None),(1,0)])
        doc = receipt(*rows)
        out = audit(self.with_total(doc,1))
        self.assertEqual(out["given_pooled_primary_total"]["equal_lot_bounds"],["1/12","1/6"])
        for key,wrong in (("roster_id","wrong"),("endpoint_scope_id","wrong"),
                          ("a_condition_id","wrong"),("b_condition_id","wrong"),
                          ("same_frozen_roster_primary_outcomes",False),
                          ("signed_primary_total",True),("signed_primary_total",3)):
            obj=self.with_total(receipt(*rows),1)
            obj["pooled_primary_total"][key]=wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(obj)

    def test_pooled_can_reverse_equal_lot(self):
        r = audit(receipt([(1,0)], [(0,1),(0,1),(1,1)]))
        self.assertEqual(r["equal_lot"], {"bounds": ["1/6"]*2, "direction": "A_GREATER"})
        self.assertEqual(r["pooled_cell"], {"bounds": ["-1/4"]*2, "direction": "B_GREATER"})
        self.assertEqual(r["all_lots"], {
            "strict_direction":None, "all_a_greater_possible":False,
            "all_b_greater_possible":False, "minimum_lot_bounds":["-2/3"]*2,
            "maximum_lot_bounds":["1"]*2,
        })

    def test_one_lot_and_no_primary_substitution(self):
        r = audit(receipt([(None,0),(1,1)]))
        self.assertEqual(r["enrolled_cells"], 2)
        self.assertEqual(r["lot_results"][0]["missing_primary_outcomes"], 1)
        self.assertEqual(r["equal_lot"], r["pooled_cell"])
        self.assertEqual(r["equal_lot"], {"bounds": ["0","1/2"], "direction": None})
        self.assertIsNone(r["all_lots"]["strict_direction"])
        self.assertTrue(r["all_lots"]["all_a_greater_possible"])

    def test_equal_lot_direction_is_not_uniform(self):
        r = audit(receipt([(1,0)], [(None,0),(1,None)]))
        self.assertEqual(r["equal_lot"]["direction"], "A_GREATER")
        self.assertIsNone(r["all_lots"]["strict_direction"])

    def test_strict_uniform_b_and_exact_tie(self):
        r = audit(receipt([(0,1),(0,None)], [(0,1)]))
        self.assertEqual(r["all_lots"]["strict_direction"], "B_GREATER")
        r = audit(receipt([(0,0),(1,1)]))
        self.assertEqual(r["equal_lot"]["direction"], "TIE")
        self.assertIsNone(r["all_lots"]["strict_direction"])

    def test_frozen_scope_and_unique_identity(self):
        bad = [
            {"frozen_disjoint_exhaustive_lots": 1},
            {"primary_outcomes_defined_binary": False},
            {"a_condition_id":"condition-B"},
            {"roster_id":" roster-v1"},
            {"lots":[]},
            {"x":True},
        ]
        for updates in bad:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                audit({**receipt([(1,0)]), **updates})
        original = receipt([(1,0)], [(None,0)])
        for parent, index, patch in (
            ("cell",1,{"cell_id":"cell-0-0"}),
            ("cell",1,{"a_primary":True}),
            ("cell",1,{"a_primary":-1}),
            ("cell",1,{"retry":1}),
            ("lot",1,{"lot_id":"lot-0"}),
            ("lot",1,{"cells":[]}),
        ):
            r = deepcopy(original)
            entry = r["lots"][index]
            if parent == "cell":
                entry = entry["cells"][0]
            entry.update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                audit(r)

    def test_all_729_receipts_against_literal_completions(self):
        for vals in product((0,1,None), repeat=6):
            cells = tuple(zip(vals[::2],vals[1::2]))
            rows = (cells[:1],cells[1:])
            r = audit(receipt(*rows))
            truth = [literal(rows, world) for world in product((0,1), repeat=vals.count(None))]
            metrics = (
                r["equal_lot"]["bounds"], r["pooled_cell"]["bounds"],
                r["all_lots"]["minimum_lot_bounds"], r["all_lots"]["maximum_lot_bounds"],
            )
            for bounds, column in zip(metrics, zip(*truth)):
                self.assertEqual(tuple(map(Fraction,bounds)), (min(column), max(column)))
            self.assertEqual(r["all_lots"]["all_a_greater_possible"], any(w[2]>0 for w in truth))
            self.assertEqual(r["all_lots"]["all_b_greater_possible"], any(w[3]<0 for w in truth))
            expected = ("A_GREATER" if all(w[2]>0 for w in truth) else
                        "B_GREATER" if all(w[3]<0 for w in truth) else None)
            self.assertEqual(r["all_lots"]["strict_direction"], expected)
            expected_ids = [(f"cell-{i}-{j}", arm)
                            for i, lot in enumerate(rows) for j, cell in enumerate(lot)
                            for arm, value in zip(("A","B"), cell) if value is None]
            tie = r["equal_lot_zero_attainability"]
            if any(w[0] == 0 for w in truth):
                self.assertEqual(tie["status"], "ATTAINABLE")
                self.assertEqual([(w["cell_id"],w["arm"]) for w in tie["witness"]], expected_ids)
                self.assertEqual(literal(rows,[w["value"] for w in tie["witness"]])[0],0)
            else:
                self.assertEqual(tie["status"], "UNATTAINABLE")
                self.assertIsNone(tie["witness"])
                contrasts = [w[0] for w in truth]
                if min(contrasts) < 0 < max(contrasts):
                    nearest = tie["nearest_signed"]
                    self.assertEqual(nearest["status"], "ATTAINABLE_ON_BOTH_SIDES")
                    for side, value in (("negative", max(x for x in contrasts if x < 0)),
                                        ("positive", min(x for x in contrasts if x > 0))):
                        self.assertEqual(Fraction(nearest[side]["contrast"]), value)
                        w = nearest[side]["witness"]
                        self.assertEqual([(x["cell_id"],x["arm"]) for x in w], expected_ids)
                        self.assertEqual(literal(rows, [x["value"] for x in w])[0], value)
                else:
                    self.assertNotIn("nearest_signed", tie)
            for key, fn, idx in (("lower",min,0),("upper",max,1)):
                witness = r["endpoint_witnesses"][key]
                self.assertEqual([(w["cell_id"],w["arm"]) for w in witness],expected_ids)
                got = literal(rows,[w["value"] for w in witness])
                self.assertEqual(got,tuple(Fraction(b[idx]) for b in metrics))

    def test_interval_crosses_zero_but_discrete_tie_impossible(self):
        r = audit(receipt([(1,0),(1,1)], [(0,1),(0,1),(None,0)]))
        self.assertEqual(r["equal_lot"], {"bounds":["-1/12","1/12"], "direction":None})
        tie = r["equal_lot_zero_attainability"]
        self.assertEqual(tie["status"], "UNATTAINABLE")
        self.assertIsNone(tie["witness"])
        self.assertEqual(tie["nearest_signed"]["negative"]["contrast"], "-1/12")
        self.assertEqual(tie["nearest_signed"]["positive"]["contrast"], "1/12")

    def test_nearest_signed_not_merely_endpoint_and_separately_capped(self):
        rows = ([(0,0),(0,1)], [(0,0),(1,0),(None,None)])
        got = audit(receipt(*rows))
        self.assertEqual(got["equal_lot"], {"bounds":["-1/4","1/12"], "direction":None})
        nearest = got["equal_lot_zero_attainability"]["nearest_signed"]
        for side, contrast in (("negative", "-1/12"), ("positive", "1/12")):
            self.assertEqual(nearest[side]["contrast"], contrast)
            w = nearest[side]["witness"]
            self.assertEqual([(x["cell_id"], x["arm"]) for x in w],
                             [("cell-1-2","A"), ("cell-1-2","B")])
            self.assertEqual(literal(rows, [x["value"] for x in w])[0], Fraction(contrast))
        with patch("tools.bound_lotwise_late_contrast.MAX_NEAREST_WORK", 2):
            capped = audit(receipt(*rows))
        self.assertEqual(capped["equal_lot"], got["equal_lot"])
        self.assertEqual(capped["equal_lot_zero_attainability"], {
            "status":"UNATTAINABLE", "witness":None, "nearest_signed":{
                "status":"UNASSESSED_WORK_LIMIT", "negative":None, "positive":None}})

    def test_work_cap_is_unassessed_not_unattainable(self):
        rows = ([(None,None)], [(None,0),(None,1)])
        with patch("tools.bound_lotwise_late_contrast.MAX_ZERO_WORK", 0):
            r = audit(receipt(*rows))
            self.assertEqual(r["equal_lot_zero_attainability"],
                             {"status":"UNASSESSED_WORK_LIMIT", "witness":None})
            self.assertEqual(r["equal_lot"], {"bounds":["-3/4","3/4"], "direction":None})
            endpoint = audit(receipt([(None,0)]))
            self.assertEqual(endpoint["equal_lot_zero_attainability"],
                             {"status":"ATTAINABLE",
                              "witness":[{"cell_id":"cell-0-0","arm":"A","value":0}]})

    def test_cli_duplicate_key_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"r.json"
            file.write_text('{"roster_id":"scope-1","roster_id":"scope-2"}')
            script = Path(__file__).resolve().parents[1]/"tools"/"bound_lotwise_late_contrast.py"
            p = subprocess.run([sys.executable,str(script),str(file)], capture_output=True)
            self.assertEqual(p.returncode, 2)
            self.assertEqual(p.stdout, b"")
            self.assertIn(b"duplicate JSON field",p.stderr)
