from fractions import Fraction
from itertools import product
import unittest

from tools.audit_late_revision_crosswalk import audit, SCOPE


S = {key:key for key in SCOPE}
CELLS = list("abcd")


def fixture(vals, pairs=None, total=None):
    out = dict(
        roster=dict(**S, source_id="scope", cells=CELLS, n_a=2,
                    missing_outcomes_are_defined_binary=True),
        early=dict(**S, source_id="early-ledger", versions=[
            dict(version_id="0", a_cells=list("ab")),dict(version_id="1", a_cells=list("ac"))]),
        late=dict(**S, source_id="late-ledger", versions=[
            dict(version_id=str(i),outcomes=dict(zip(CELLS,row))) for i,row in enumerate(vals)]),
        crosswalk=dict(**S, source_id="independent-mapping", independently_certified=True,
                       exhaustive=True, pairs=pairs if pairs is not None else [["0","1"],["1","0"],["1","2"]]),
    )
    if total is not None:
        out["aggregate"] = dict(**S, source_id="late-total", independently_certified=True,
                                total_success=total)
    return out


class ExplicitCrosswalk(unittest.TestCase):
    def test_nonmatching_local_versions_and_total_conflicts(self):
        data = fixture([(1,0,0,0),(1,0,0,0),(0,1,0,0)])
        out = audit(data)
        self.assertIsNone(out["direction"])
        self.assertEqual(out["endpoint_witnesses"]["lower"]["early_version"],"1")
        self.assertEqual(out["endpoint_witnesses"]["lower"]["late_version"],"2")
        self.assertEqual(out["contrast_bounds"], {"lower_inclusive":"-1/2","upper_inclusive":"1/2"})
        data = fixture([(None,1,0,0),(1,0,0,0),(1,1,1,0)], total=1)
        self.assertEqual(audit(data)["incompatible_pairs"], 1)
        data["aggregate"]["total_success"] = 4
        with self.assertRaisesRegex(ValueError, "counts conflict"):
            audit(data)

    def test_against_literal_completions(self):
        groups = {"0":set("ab"),"1":set("ac")}
        for values in product((0,1,None),repeat=4):
            late = (values, (1,0,None,0), (None,1,None,0))
            for total in [None,*range(5)]:
                data = fixture(late,total=total)
                choices = []
                for e,l in data["crosswalk"]["pairs"]:
                    for v in product((0,1),repeat=4):
                        if any(q is not None and z!=q for z,q in zip(v,late[int(l)])):
                            continue
                        if total is not None and sum(v)!=total:
                            continue
                        successes = sum(y for x,y in zip(CELLS,v) if x in groups[e])
                        miss = [sum(y for x,y,z in zip(CELLS,v,late[int(l)]) if z is None
                                    and ((x in groups[e])==a)) for a in (True,False)]
                        choices.append((Fraction(2*successes-sum(v),2),e,l,sum(v),miss))
                if not choices:
                    with self.assertRaisesRegex(ValueError, "counts conflict"):
                        audit(data)
                    continue
                out = audit(data)
                for side,fn in (("lower",min),("upper",max)):
                    w = out["endpoint_witnesses"][side]
                    edge = fn(x[0] for x in choices)
                    self.assertEqual(edge,Fraction(out["contrast_bounds"][side+"_inclusive"]))
                    self.assertIn((edge,w["early_version"],w["late_version"],w["total_success"],
                                   w["missing_success"]),choices)

    def test_rejects_empty_or_unqualified_edges_and_wrong_coverage(self):
        for update in (dict(exhaustive=False),dict(independently_certified=1),
                       dict(source_id="late-ledger"),dict(pairs=[]),
                       dict(pairs=[["0","unknown"]]),dict(pairs=[["0","1"]]*2)):
            data = fixture([(None,)*4]*3)
            data["crosswalk"].update(update)
            with self.assertRaises(ValueError):
                audit(data)
        data = fixture([(None,)*4]*3)
        data["late"]["versions"][0]["outcomes"].pop("a")
        with self.assertRaises(ValueError):
            audit(data)


if __name__ == "__main__":
    unittest.main()
