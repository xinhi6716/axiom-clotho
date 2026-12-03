from collections import deque
from itertools import combinations
import json
import random
import unittest

from tools.audit_trace_scenario_edge_consensus import audit, edge_consensus
from test_audit_trace_provenance_scenarios import fixture, item, pin


def edge_list(groups):
    return {(a,b,g) for g, traces in groups.items() for a,b in combinations(sorted(traces), 2)}


def shortest(edges, source, targets):
    queue = deque([(source,0)])
    seen = {source}
    while queue:
        x,d = queue.popleft()
        if x in targets:
            return d
        for a,b,_ in edges:
            y = b if a == x else a if b == x else None
            if y is not None and y not in seen:
                seen.add(y)
                queue.append((y,d+1))
    return None


class ConsensusTest(unittest.TestCase):
    def test_same_pair_distinct_group_key_is_not_shared(self):
        w = {"0":{("device","alpha"):["T","H"]},
             "1":{("device","beta"):["T","H"]}}
        rows, forest = edge_consensus(["T","H"], ["T"], ["H"], w)
        self.assertEqual(rows[0]["scenario_shortest_distances"], {"0":1,"1":1})
        self.assertEqual(rows[0]["classification"], "ALL_WORLDS_REACH_NO_COMMON_LABELED_ROUTE")
        self.assertEqual(forest, [])

    def test_common_path_can_be_longer_than_each_world_optimum(self):
        a,b = ("digest","x"),("root","y")
        w = {"0":{a:["T","B"],b:["B","H"],("device","alpha"):["T","H"]},
             "1":{a:["T","B"],b:["B","H"],("device","beta"):["T","H"]}}
        rows, forest = edge_consensus(["T","B","H"], ["T"], ["H"], w)
        self.assertEqual(rows[0]["common_shortest_distance"], 2)
        self.assertEqual(rows[0]["scenario_shortest_distances"], {"0":1,"1":1})
        self.assertEqual([x["next_trace_id"] for x in forest], ["H",None,"B"])

    def test_pinned_receipts(self):
        split, policy = fixture()
        raw = json.dumps(policy).encode()
        self.assertFalse(audit(split,pin(split),raw,pin(raw),"train","test")[
            "any_coherent_scenario_reaches_held"])
        policy["1"] = policy["0"].copy()
        v = policy["0"]["devices"]["csv"].replace("test,C,ns,c","test,C,ns,a")
        policy["0"]["devices"] = item(v)
        policy["1"]["devices"] = item(v)
        raw = json.dumps(policy).encode()
        result = audit(split,pin(split),raw,pin(raw),"train","test")
        self.assertEqual(result["training_traces"][0]["common_shortest_distance"], 1)
        self.assertTrue(result["any_coherent_scenario_reaches_held"])
        with self.assertRaises(ValueError):
            audit(split,pin(split),raw,"0"*64,"train","test")

    def test_independent_explicit_annotated_edge_intersection(self):
        rng = random.Random(4303)
        nodes = ["T1","T2","B1","B2","B3","H1","H2"]
        training, held = nodes[:2], nodes[-2:]
        for _ in range(1300):
            worlds = {str(j): {(rng.choice(("root","device","digest")), str(k)):
                                rng.sample(nodes, rng.randrange(1,6))
                                for k in range(rng.randrange(1,8))}
                      for j in range(rng.randrange(1,5))}
            edges = {sid:edge_list(groups) for sid, groups in worlds.items()}
            common = set.intersection(*edges.values())
            rows, forest = edge_consensus(nodes,training,held,worlds)
            witness = {x["trace_id"]:x for x in forest}
            for row in rows:
                t = row["trace_id"]
                distances = {sid:shortest(es,t,held) for sid,es in edges.items()}
                d = shortest(common,t,held)
                self.assertEqual(row["scenario_shortest_distances"],distances)
                self.assertEqual(row["common_shortest_distance"],d)
                if d is not None:
                    self.assertEqual(row["classification"],"COMMON_LABELED_ROUTE")
                    for remaining in range(d,0,-1):
                        node = witness[t]
                        self.assertEqual(node["distance_to_held"],remaining)
                        y,e = node["next_trace_id"],node["evidence"]
                        self.assertIn((*sorted((t,y)), (e["kind"],*e["key_parts"])),common)
                        t = y
                    self.assertIn(t,held)
                else:
                    flags = [x is not None for x in distances.values()]
                    self.assertEqual(row["classification"],"ALL_WORLDS_REACH_NO_COMMON_LABELED_ROUTE"
                                     if all(flags) else "SOME_WORLDS_REACH" if any(flags) else "NO_WORLD_REACHES")


if __name__ == "__main__":
    unittest.main()
