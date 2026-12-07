from copy import deepcopy
from itertools import product
from random import Random
import unittest

from tools.iv_residual_support_gate import gate


PLAN = {"feature_scales": [1, 1], "radius": .25, "min_processes": 2}


def row(d, p, x, branches=None):
    return {"device_id": d, "process_id": p, "features": list(x),
            "branches": {"up": [[-1, 1]]} if branches is None else branches}


def query(x, v=0, branch="up", d="held"):
    return {"device_id": d, "branch_id": branch, "voltage_v": v, "features": list(x)}


class ResidualSupportGate(unittest.TestCase):
    def test_marginals_alone_admit_a_false_joint_match(self):
        known = [row("d0", "p0", (0, 0)), row("d1", "p1", (1, 1))]
        result, = gate(PLAN, known, [query((0, 1))])
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"], "INSUFFICIENT_LOCAL_PROCESS_SUPPORT")
        self.assertEqual(result["supporting_process_ids"], [])

    def test_single_device_must_witness_joint_voltage_and_features(self):
        known = [row("d0", "p0", (0, 0), {"up": [[0, 0]]}),
                 row("d1", "p0", (1, 1)),
                 row("d2", "p1", (0, 0))]
        result, = gate(PLAN, known, [query((0, 0), v=1)])
        self.assertEqual(result["supporting_process_ids"], ["p1"])
        self.assertFalse(result["eligible"])

    def test_separate_processes_and_closed_intervals_not_hulls(self):
        points = {"up": [[-1, -.5], [.5, 1]]}
        known = [row("a", "Z", (0, 0), deepcopy(points)),
                 row("b", "Z", (0, 0), deepcopy(points)),
                 row("c", "A", (0, 0), {"up": [[-1, 1]]})]
        outcomes = gate(PLAN, known, [query((0, 0), v) for v in (-.5, 0, .5)])
        self.assertEqual([r["eligible"] for r in outcomes], [True, False, True])
        self.assertEqual(outcomes[1]["supporting_process_ids"], ["A"])
        self.assertEqual(outcomes[0]["supporting_process_ids"], ["A", "Z"])
        self.assertEqual(gate(PLAN, known[:-1], [query((0, 0), .5)])[0]
                         ["supporting_process_ids"], ["Z"])

    def test_marginal_extrapolation_rejected_even_if_all_local(self):
        plan = {**PLAN, "radius": 5}
        known = [row("d0", "p0", (0, 0)), row("d1", "p1", (1, 1))]
        result, = gate(plan, known, [query((1.1, 1))])
        self.assertEqual(result["reason"], "OUTSIDE_TRAINING_FEATURE_MARGINALS")

    def test_asymmetric_features_and_train_order(self):
        plan = {**PLAN, "feature_scales": [.5, 2], "radius": 1}
        known = [row("d0", "p0", (0, 0)), row("d1", "p1", (1, 4))]
        good, bad = [query(x, d=d) for x, d in [((.5, 2), "h0"), ((.6, 2), "h1")]]
        far = query((.5, 2), branch="unseen")
        result = gate(plan, known, [good, bad, far])
        self.assertEqual(result, gate(plan, list(reversed(known)), [good, bad, far]))
        self.assertEqual([r["eligible"] for r in result], [True, False, False])
        self.assertEqual(result[1]["supporting_process_ids"], ["p1"])

    def test_input_validation_fails_closed(self):
        known = [row("a", "p", (0, 0)), row("b", "q", (0, 0))]
        held = query((0, 0))
        bad_train = [
            [known[0], known[0]], [{**known[0], "current_a": 0}],
            [row("a", "unknown", (0, 0))], [row("a", "p", (0, 0), {"up": [[1, -1]]})],
            [row("a", "p", (0, 0), {"up": [[-1, 0], [0, 1]]})],
            [row("a", "p", (0, 0), {"up": [[0, 1], [-2, -1]]})],
        ]
        bad_held = [
            [held, held], [held, query((0, 1), 1)], [query((0, 0), d="a")],
            [{**held, "current_a": 0}], [query((0, 0), float("nan"))],
        ]
        bad_plans = [
            {**PLAN, "radius": float("inf")}, {**PLAN, "feature_scales": [1, 0]},
            {**PLAN, "min_processes": True}, {**PLAN, "unknown": 0},
        ]
        for p, k, q in [*((PLAN, k, [held]) for k in bad_train),
                        *((PLAN, known, q) for q in bad_held),
                        *((p, known, [held]) for p in bad_plans)]:
            with self.subTest(p=p, k=k, q=q), self.assertRaises(ValueError):
                gate(p, k, q)

    def test_against_independent_exhaustive_product_and_random_membership_oracle(self):
        rng = Random(913)
        radius = .5  # Exact binary inputs isolate set logic.
        for _ in range(45):
            known = [row(
                f"d{i}", f"p{rng.randrange(3)}",
                (rng.choice([-1, -.5, 0, .5, 1]), rng.choice([-1, -.5, 0, .5, 1])),
                {"up": rng.choice([[[-1, 1]], [[-1, -.5], [.5, 1]], [[0, 0]]])},
            ) for i in range(7)]
            coords = list(product([-1, -.5, 0, .5, 1], repeat=3))
            queries = [query((x, y), v, d=f"held{i}") for i, (x, y, v) in enumerate(coords)]
            result = gate({**PLAN, "radius": radius}, known, queries)
            for r, (x, y, v) in zip(result, coords, strict=True):
                local = {d["process_id"] for d in known
                         if max(abs(x - d["features"][0]), abs(y - d["features"][1])) <= radius
                         and any(a <= v <= b for a, b in d["branches"]["up"])}
                in_marginal = all(
                    min(d["features"][j] for d in known) <= f <=
                    max(d["features"][j] for d in known) for j, f in enumerate((x, y))
                )
                if not in_marginal:
                    local = set()
                self.assertEqual(r["supporting_process_ids"], sorted(local))
                self.assertEqual(r["eligible"], len(local) >= 2)
