import random
import unittest

from groupbench.group_time_lineage import audit_split_raw_ancestors as audit


class SplitRawAncestorsTests(unittest.TestCase):
    def test_distinct_siblings_and_diamond_share_one_raw_state(self):
        nodes = [("raw-hidden", None), ("other", None), ("unused", None),
                 ("a", ("raw-hidden",)), ("b", ("raw-hidden",)),
                 ("c", ("a", "b")), ("d", ("b", "other"))]
        roles = [("different-a", "a", "train"), ("different-b", "c", "calibration"),
                 ("different-c", "d", "evaluation")]
        got = audit(nodes[::-1], row_assignments=roles)
        self.assertEqual(got["raw_ancestors_by_role"],
                         {"train": 1, "calibration": 1, "evaluation": 2})
        self.assertEqual(got["raw_ancestors_shared"],
                         {"train_calibration": 1, "train_evaluation": 1,
                          "calibration_evaluation": 1, "all_three": 1})
        self.assertEqual(got["raw_ancestors_used"], 2)
        self.assertNotIn("raw-hidden", str(got))
        self.assertIs(got["independent_ancestry_verified"], False)

    def test_invalid_declarations_fail_including_unused_cycle(self):
        roles = [("one", "first", "train"), ("two", "later", "evaluation")]
        graph = [("first", None), ("later", None)]
        for nodes, rows in [
            (graph + [("self", ("self",))], roles),
            (graph + [("missing", ("other",))], roles),
            (graph + [("duplicate", ("first", "first"))], roles),
            (graph + [("empty-derived", ())], roles),
            (graph + [("first", None)], roles),
            (graph, roles + [("one", "later", "train")]),
            (graph, [roles[0], ("two", "later", "test")]),
            (graph, roles[:1]),
        ]:
            with self.assertRaises(ValueError):
                audit(nodes, row_assignments=rows)

    def test_oracle_forward_ancestor_closures(self):
        rng = random.Random(2942)
        role_names = ["train", "calibration", "evaluation"]
        for _ in range(60):
            nodes = []
            closures = {}
            direct = [set(), set(), set()]
            roles = []
            for idx in range(25):
                k = str(idx)
                parents = tuple(rng.sample(list(closures), min(idx, rng.randrange(4)))) if idx else ()
                nodes.append((k, parents or None))
                closures[k] = set().union(*(closures[p] for p in parents)) if parents else {k}
                role = idx if idx < 3 else rng.randrange(3)
                direct[role].update(closures[k])
                roles.append(("row-" + k, k, role_names[role]))
            rng.shuffle(nodes)
            got = audit(nodes, row_assignments=roles)
            a, b, c = direct
            self.assertEqual(got["raw_ancestors_shared"],
                             dict(zip(("train_calibration", "train_evaluation",
                                       "calibration_evaluation", "all_three"),
                                      map(len, (a & b, a & c, b & c, a & b & c)))))
            self.assertEqual(got["raw_ancestors_used"], len(a | b | c))
