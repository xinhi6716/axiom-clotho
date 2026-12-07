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

    def range_receipt(self, rows, range_):
        doc = self.with_total(receipt(*rows), 0)
        evidence = doc["pooled_primary_total"]
        del evidence["signed_primary_total"]
        evidence["signed_primary_total_range"] = range_
        return doc

    def test_qualified_uncertain_total_keeps_allowed_ties_and_different_endpoint_totals(self):
        rows = ([(0,1),(None,None)], [(1,0),(1,0),(None,None)])
        broad = audit(self.range_receipt(rows,[1,2]))["given_pooled_primary_total"]
        self.assertEqual(broad["equal_lot_bounds"], ["0","1/3"])
        self.assertIsNone(broad["equal_lot_direction"])
        clear = audit(self.range_receipt(rows,[2,3]))["given_pooled_primary_total"]
        self.assertEqual(clear["equal_lot_bounds"], ["1/4","1/2"])
        self.assertEqual(clear["equal_lot_direction"], "A_GREATER")
        over = audit(self.range_receipt(rows,[-3,9]))["given_pooled_primary_total"]
        self.assertEqual(over["declared_signed_pooled_total_range"],[-3,9])
        self.assertEqual(over["feasible_signed_pooled_total_range"],[-1,3])

    def test_range_exact_bounds_equal_literal_finite_worlds_and_witnesses(self):
        for left,right in product(tuple(product((0,1,None),repeat=2)), repeat=2):
            rows = ([left], [right,(0,0)])
            missing = [(f"cell-{i}-{j}",arm) for i,lot in enumerate(rows)
                       for j,cell in enumerate(lot) for x,arm in zip(cell,("A","B")) if x is None]
            worlds = [literal(rows,w) for w in product((0,1),repeat=len(missing))]
            for lo in range(-3,4):
                for hi in range(lo,4):
                    possible = [x for x in worlds if lo <= x[1]*3 <= hi]
                    doc = self.range_receipt(rows,[lo,hi])
                    if not possible:
                        with self.assertRaisesRegex(ValueError, "incompatible"):
                            audit(doc)
                        continue
                    r = audit(doc)["given_pooled_primary_total"]
                    self.assertEqual(r["feasible_signed_pooled_total_range"],
                                     [int(f(x[1] for x in possible)*3) for f in (min,max)])
                    tie = r["equal_lot_zero_attainability"]
                    expect = any(x[0]==0 for x in possible)
                    self.assertEqual(tie["status"], "ATTAINABLE" if expect else "UNATTAINABLE")
                    if expect:
                        w = {(x["cell_id"],x["arm"]):x["value"] for x in tie["witness"]}
                        self.assertEqual(set(w),set(missing))
                        exact = literal(rows,[w[k] for k in missing])
                        self.assertEqual((exact[0],exact[1]*3),(0,tie["witness_signed_pooled_total"]))
                    else:
                        self.assertIsNone(tie["witness"])
                        negative = [x[0] for x in possible if x[0] < 0]
                        positive = [x[0] for x in possible if x[0] > 0]
                        if negative and positive:
                            self.assertEqual(tie["nearest_signed"]["status"],
                                             "ATTAINABLE_ON_BOTH_SIDES")
                            for side,value in (("negative",max(negative)),("positive",min(positive))):
                                edge=tie["nearest_signed"][side]
                                w={(x["cell_id"],x["arm"]):x["value"] for x in edge["witness"]}
                                self.assertEqual(set(w),set(missing))
                                exact=literal(rows,[w[k] for k in missing])
                                self.assertEqual((Fraction(edge["contrast"]),exact[0]),(value,value))
                                self.assertEqual(exact[1]*3,edge["witness_signed_pooled_total"])
                                self.assertIn(exact,possible)
                        else:
                            self.assertNotIn("nearest_signed",tie)
                    for end, bound, pooled in zip(("lower","upper"), (min,max),
                                                   r["feasible_signed_pooled_total_range"]):
                        want = bound(x[0] for x in possible)
                        self.assertEqual(Fraction(r["equal_lot_bounds"][end=="upper"]), want)
                        choices = {(x["cell_id"],x["arm"]):x["value"]
                                   for x in r["endpoint_witnesses"][end]}
                        self.assertEqual(set(choices),set(missing))
                        w = literal(rows,[choices[k] for k in missing])
                        self.assertEqual((w[0],w[1]),(want,Fraction(pooled,3)))

    def test_total_scope_can_remove_an_otherwise_attainable_tie_without_strict_direction(self):
        # All unknown endpoints: zero is achievable overall. The scoped total
        # +1, with three cells vs one, admits positive and negative equal-lot
        # contrast but not zero (a tie would require an even total).
        rows=([(None,None)],[(None,None),(None,None),(None,None)])
        doc=self.with_total(receipt(*rows),1)
        got=audit(doc)
        self.assertEqual(got["equal_lot_zero_attainability"]["status"],"ATTAINABLE")
        conditional=got["given_pooled_primary_total"]
        self.assertEqual(conditional["equal_lot_bounds"],["-1/6","1/2"])
        self.assertIsNone(conditional["equal_lot_direction"])
        tie=conditional["equal_lot_zero_attainability"]
        self.assertEqual({k:v for k,v in tie.items() if k!="nearest_signed"},
            {"status":"UNATTAINABLE","witness_signed_pooled_total":None,"witness":None})
        self.assertEqual(tie["nearest_signed"]["negative"]["contrast"],"-1/6")
        self.assertEqual(tie["nearest_signed"]["positive"]["contrast"],"1/6")
        for side in ("negative","positive"):
            observed=tie["nearest_signed"][side]
            self.assertEqual(observed["witness_signed_pooled_total"],1)
            actual=literal(rows,[w["value"] for w in observed["witness"]])
            self.assertEqual((str(actual[0]),actual[1]*4),(observed["contrast"],1))
        with patch("tools.bound_lotwise_late_contrast.MAX_CONDITIONAL_NEAREST_WORK",0):
            capped=audit(doc)["given_pooled_primary_total"]["equal_lot_zero_attainability"]
        self.assertEqual(capped["status"],"UNATTAINABLE")
        self.assertEqual(capped["nearest_signed"],
                         {"status":"UNASSESSED_WORK_LIMIT","negative":None,"positive":None})
        with patch("tools.bound_lotwise_late_contrast.MAX_CONDITIONAL_ZERO_WORK",0):
            limited=audit(doc)["given_pooled_primary_total"]
        self.assertEqual(limited["equal_lot_bounds"],conditional["equal_lot_bounds"])
        self.assertEqual(limited["equal_lot_zero_attainability"]["status"],"UNASSESSED_WORK_LIMIT")

    def test_common_conditioned_lot_direction_needs_joint_not_marginal_feasibility(self):
        rows=([(None,0)],[(None,0),(0,0)])
        got=audit(self.with_total(receipt(*rows),1))["given_pooled_primary_total"]
        self.assertEqual(got["per_lot_bounds_in_input_order"],[["0","1"],["0","1/2"]])
        self.assertEqual(got["equal_lot_direction"],"A_GREATER")
        self.assertIsNone(got["all_lots_strict_direction"])
        self.assertFalse(got["all_lots_common_sign_feasibility"]["a_greater"]["possible"])
        larger=audit(self.range_receipt(rows,[1,2]))["given_pooled_primary_total"]
        tag=larger["all_lots_common_sign_feasibility"]["a_greater"]
        self.assertTrue(tag["possible"])
        self.assertEqual(tag["witness_signed_pooled_total"],2)
        self.assertEqual([x["value"] for x in tag["witness"]],[1,1])

    def test_common_conditional_sign_against_literal_finite_worlds(self):
        for first,second in product(tuple(product((0,1,None),repeat=2)), repeat=2):
            rows=([first],[second,(0,0)])
            missing=[(f"cell-{i}-{j}",a) for i,lot in enumerate(rows)
                     for j,cell in enumerate(lot) for x,a in zip(cell,("A","B")) if x is None]
            worlds=[literal(rows,w) for w in product((0,1),repeat=len(missing))]
            for lo in range(-3,4):
                for hi in range(lo,4):
                    eligible=[w for w in worlds if lo <= w[1]*3 <= hi]
                    if not eligible:
                        continue
                    common=audit(self.range_receipt(rows,[lo,hi]))[
                        "given_pooled_primary_total"]["all_lots_common_sign_feasibility"]
                    for name, criterion in (("a_greater",lambda w:w[2]>0),
                                             ("b_greater",lambda w:w[3]<0)):
                        got=common[name]
                        self.assertEqual(got["possible"],any(criterion(w) for w in eligible))
                        if got["possible"]:
                            tags={(x["cell_id"],x["arm"]):x["value"] for x in got["witness"]}
                            self.assertEqual(set(tags),set(missing))
                            w=literal(rows,[tags[k] for k in missing])
                            self.assertTrue(criterion(w))
                            self.assertIn(w,eligible)
                            self.assertEqual(w[1]*3,got["witness_signed_pooled_total"])
                        else:
                            self.assertIsNone(got["witness"])

    def test_opposing_lots_require_strict_signs_in_one_completion(self):
        rows=([(None,0)],[(0,None),(0,0)],[(None,0)])
        fixed=self.with_total(receipt(*rows),2)
        out=audit(fixed)["given_pooled_primary_total"]
        self.assertFalse(out["opposing_strict_lot_signs_feasibility"]["possible"])
        self.assertEqual(out["equal_lot_direction"],"A_GREATER")
        out=audit(self.range_receipt(rows,[1,2]))["given_pooled_primary_total"]
        witness=out["opposing_strict_lot_signs_feasibility"]
        self.assertTrue(witness["possible"])
        self.assertEqual((witness["a_lot_input_index"],witness["b_lot_input_index"]),(0,1))
        self.assertEqual(witness["witness_signed_pooled_total"],1)
        self.assertTrue(all(a["value"] == 1 for a in witness["witness"]))
        self.assertEqual(out["equal_lot_direction"],"A_GREATER")

    def test_opposing_lots_replay_all_eligible_two_lot_patterns(self):
        cells=tuple(product((0,1,None),repeat=2))
        for a,b in product(cells,repeat=2):
            rows=([a],[b,(0,0)])
            miss=[(f"cell-{i}-0",arm) for i,pair in enumerate((a,b))
                  for x,arm in zip(pair,("A","B")) if x is None]
            worlds={}
            for assignment in product((0,1), repeat=len(miss)):
                d=dict(zip(miss,assignment))
                choices=[[d[(f"cell-{i}-0",arm)] if x is None else x
                          for x,arm in zip(pair,("A","B"))] for i,pair in enumerate((a,b))]
                sums=tuple(pos-neg for pos,neg in choices)
                worlds[assignment]=sums
            for n in range(-2,3):
                eligible=[v for v in worlds.values() if sum(v)==n]
                if not eligible:
                    continue
                out=audit(self.with_total(receipt(*rows),n))["given_pooled_primary_total"]
                w=out["opposing_strict_lot_signs_feasibility"]
                self.assertEqual(w["possible"],any(min(v)<0<max(v) for v in eligible))
                if w["possible"]:
                    values={(d["cell_id"],d["arm"]):d["value"] for d in w["witness"]}
                    self.assertEqual(set(values),set(miss))
                    re=worlds[tuple(values[k] for k in miss)]
                    self.assertEqual(sum(re),w["witness_signed_pooled_total"])
                    self.assertGreater(re[w["a_lot_input_index"]],0)
                    self.assertLess(re[w["b_lot_input_index"]],0)
                else:
                    self.assertIsNone(w["witness"])

    def test_total_range_fail_closed_for_malformed_or_dual_specification(self):
        for supplied in ((0,1),[True,1],[2,1],[0],[0,4097],None):
            with self.subTest(supplied=supplied), self.assertRaises(ValueError):
                audit(self.range_receipt(([(None,0)],),supplied))
        doc = self.range_receipt(([(None,0)],),[0,1])
        doc["pooled_primary_total"]["signed_primary_total"] = 1
        with self.assertRaises(ValueError):
            audit(doc)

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
