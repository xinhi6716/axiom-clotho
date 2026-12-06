from fractions import Fraction
from itertools import product
import unittest

from tools.audit_late_membership_exchange import audit, SCOPE


def fixture(values, total=None, edges=None):
    scope = {k: k for k in SCOPE}
    out = dict(observed=dict(**scope, observation_source_id="readouts",
                             missing_outcomes_are_defined_binary=True,
                             cells=[dict(cell_id=str(i), recorded_stratum="A" if i<2 else "B",
                                         late=v) for i,v in enumerate(values)]),
               membership=dict(**scope, source_id="roster", independently_certified=True,
                               n_a=2, max_exchanges=1))
    if total is not None:
        out["aggregate"] = dict(**scope, source_id="late-count", independently_certified=True,
                                total_success=total)
    if edges is not None:
        out["membership"]["allowed_swaps"] = [list(edge) for edge in edges]
    return out


class MembershipExchange(unittest.TestCase):
    def test_same_late_total_different_early_membership_reverses_order(self):
        data = fixture([None,None,None,None,1], 1)
        result = audit(data)
        self.assertEqual(result["contrast_bounds"], {"lower_inclusive":"-1/3","upper_inclusive":"1/2"})
        self.assertIsNone(result["direction"])
        self.assertEqual(result["candidate_membership_count"], 7)
        self.assertEqual(result["endpoint_witnesses"]["upper"]["missing_success"], [0,0])
        data["membership"]["max_exchanges"] = 0
        self.assertEqual(audit(data)["direction"], "B_GREATER")

    def test_literal_completions_and_restricted_graph(self):
        for values in product((0,1,None), repeat=5):
            completions = [y for y in product((0,1), repeat=5)
                           if all(v is None or v==y[i] for i,v in enumerate(values))]
            for total in [None,*range(6)]:
                for edges in (None, (("0","3"),), ()):
                    data = fixture(values, total, edges)
                    truths = {None:{0,1}}
                    for x,y in (edges if edges is not None else product("01","234")):
                        truths[(x,y)] = ({0,1}-{int(x)})|{int(y)}
                    rows = [(swap, bits, Fraction(sum(bits[i] for i in A), 2)
                                         -Fraction(sum(bits[i] for i in set(range(5))-A), 3))
                            for swap,A in truths.items()
                            for bits in completions if total is None or sum(bits)==total]
                    if not rows:
                        with self.assertRaises(ValueError):
                            audit(data)
                        continue
                    out = audit(data)
                    for side,pick in (("lower",min),("upper",max)):
                        bound = pick(row[2] for row in rows)
                        self.assertEqual(Fraction(out["contrast_bounds"][side+"_inclusive"]),bound)
                        w = out["endpoint_witnesses"][side]
                        swap = tuple(w["swap"]) if w["swap"] else None
                        self.assertTrue(any(
                            s==swap and d==bound and sum(bits)==w["total_success"] and
                            [sum(bits[i] for i,v in enumerate(values) if v is None and
                             ((i in truths[s])==is_a)) for is_a in (True,False)] == w["missing_success"]
                            for s,bits,d in rows))

    def test_rejects_incoherent_membership_and_aggregate(self):
        for patch in ({"n_a":3},{"source_id":"readouts"},{"visit_id":"other"},{"max_exchanges":True},
                      {"allowed_swaps":[["2","0"]]},{"allowed_swaps":[["0","2"],["0","2"]]}):
            data = fixture([None]*5, 2)
            data["membership"].update(patch)
            with self.assertRaises(ValueError):
                audit(data)
        data = fixture([None]*5, 2)
        data["aggregate"]["source_id"] = "roster"
        with self.assertRaisesRegex(ValueError, "distinct"):
            audit(data)


if __name__ == "__main__":
    unittest.main()
