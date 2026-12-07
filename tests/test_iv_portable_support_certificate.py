"""Replay conservative certificate decisions without private source rows."""
from itertools import product
import json
import unittest

from tools.iv_portable_support_certificate import certify, query_certificate, validate_certificate
from tools.iv_residual_support_gate import gate


def known(d, p, x, intervals=None):
    return {"device_id": d, "process_id": p, "features": list(x),
            "branches": {"b": [[-2, -1], [1, 2]] if intervals is None else intervals}}


def query(x, v=1, d="held", b="b"):
    return {"device_id": d, "branch_id": b, "voltage_v": v, "features": list(x)}


def design(cells, scales=(1,), r=1, k=2, knots=(1, 1.5, 0, -1)):
    return {"cells": cells, "feature_scales": list(scales), "radius": r,
            "min_processes": k, "grid": [{"branch": "b", "voltage": v} for v in knots]}


class CertificateTests(unittest.TestCase):
    def test_marginal_midpoint_false_positive(self):
        plan = design([[[0, 1]], [[.5, .5]]], r=.6)
        src = [known("a", "p1", [0]), known("b", "p2", [1])]
        c = certify(plan, src)
        self.assertEqual(c["eligible"], [[False]*4, [True, True, False, True]])
        self.assertTrue(query_certificate(c, [query([.5])])[0]["eligible"])
        only_wide = certify({**plan, "cells": [[[0, 1]]]}, src)
        self.assertFalse(query_certificate(only_wide, [query([.5])])[0]["eligible"])

    def test_no_stitching_of_devices_in_one_process(self):
        src = [known("a", "p1", [0]), known("b", "p1", [1])]
        plan = design([[[0, 1]]], r=.4, k=1)
        c = certify(plan, src)
        self.assertFalse(any(c["eligible"][0]))
        old = {k: plan[k] for k in ("feature_scales", "radius", "min_processes")}
        res = gate(old, src, [query([x], d=f"h{i}") for i,x in enumerate((0,.5,1))])
        self.assertEqual([r["eligible"] for r in res], [True, False, True])

    def test_only_exact_grid_and_no_bridging_or_extrapolation(self):
        src = [known("a", "p1", [0]), known("b", "p2", [1])]
        c = certify(design([[[0, 1]], [[-1, 0]]]), src)
        self.assertEqual(c["eligible"], [[True, True, False, True], [False]*4])
        checks = [query([.5], v) for v in (1, 1.375, 0, -1)]
        self.assertEqual([x["reason"] for x in query_certificate(c, checks)],
                         ["SUPPORTED", "OUTSIDE_FROZEN_GRID", "UNCERTIFIED_CELL_KNOT", "SUPPORTED"])
        self.assertEqual(query_certificate(c, [query([4])])[0]["reason"], "OUTSIDE_FROZEN_CELLS")

    def test_distinct_process_and_single_device_voltage_witness(self):
        # One nearby device and one voltage-supported but distant sibling in
        # p1 may not combine; labels p2 devices still count as only one process.
        src = [known("a", "p1", [0], [[0,0]]), known("b", "p1", [4]),
               known("c", "p2", [0]), known("d", "p2", [.1])]
        c = certify(design([[[0, .1]]], r=.5), src)
        self.assertEqual(c["eligible"], [[False]*4])

    def test_state_contains_only_frozen_design_and_binary_decisions(self):
        plan = design([[[0, 1]]])
        state = certify(plan, [known("privateA", "secret1", [0]),
                               known("privateB", "secret2", [1])])
        raw = json.dumps(state)
        for label in ("private", "secret", "process", "marginal", "radius"):
            self.assertNotIn(label, raw)
        self.assertEqual(set(state), {"schema_version", "cells", "grid", "eligible"})
        self.assertEqual(validate_certificate(json.loads(raw)), state)
        self.assertEqual(certify(plan, [])["eligible"], [[False]*4])

    def test_schema_failures(self):
        p = design([[[0, 1]]])
        s = certify(p, [])
        for bad in ({**s,"unknown":42}, {**s,"eligible":[[0]*4]},
                    {**s,"eligible":[[True]]}, {**s,"cells":[[[1,0]]]},
                    {**s,"grid":[{"branch":"b","voltage":float("nan")}]},
                    {**s,"schema_version":None}):
            with self.assertRaises(ValueError):
                validate_certificate(bad)
        for probes in ([dict(query([0]),current_a=0.0)],
                       [query([0]),query([0])],
                       [query([0]),query([.5],1.5)],
                       [query([0,0])]):
            with self.assertRaises(ValueError):
                query_certificate(s, probes)
        with self.assertRaises(ValueError):
            certify({**p,"min_processes":True}, [])
        with self.assertRaises(ValueError):
            certify({**p,"cells":[[[0, 1]],[[0, 1]]]}, [])

    def test_exhaustive_2d_subset_at_exact_knots(self):
        plan = design([[[i, i+1],[j,j+1]] for i,j in product(range(-1,2),repeat=2)],
                      scales=(1, .5),r=1.5,knots=(-1, 0, 1, 3))
        points = list(product((-1, .5, 2), repeat=2))
        probes = [query(f, v, d=f"held{i}") for i,f in
                  enumerate(product((-1,-.5,0,.5,1,1.5,2), repeat=2))
                  for v in (-1,0,1,3)]
        gate_plan = {k: plan[k] for k in ("feature_scales","radius","min_processes")}
        true = 0
        for m in range(0, 1 << len(points), 9):
            src = [known(f"d{i}", f"p{i//3}", f, [[-1,1]] if i%2 else [[-1,0],[1,3]])
                   for i,f in enumerate(points) if m & (1<<i)]
            if not src:
                continue
            c = certify(plan, src)
            out = query_certificate(c, probes)
            ref = gate(gate_plan, src, probes)
            self.assertEqual([tuple(x[k] for k in ("device_id","branch_id","voltage_v")) for x in out],
                             [tuple(x[k] for k in ("device_id","branch_id","voltage_v")) for x in ref])
            for a,b in zip(out, ref, strict=True):
                if a["eligible"]:
                    true += 1
                    self.assertTrue(b["eligible"])
        self.assertGreater(true, 20)


if __name__ == "__main__":
    unittest.main()
