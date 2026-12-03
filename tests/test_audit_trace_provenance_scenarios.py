from hashlib import sha256
from itertools import combinations
import json
import random
import unittest

from tools.audit_trace_provenance_scenarios import audit, scenario_reachability


def pin(raw):
    return sha256(raw).hexdigest()


def item(csv):
    return {"csv": csv, "sha256": pin(csv.encode())}


def fixture():
    roster = [("train","A"),("validation","B"),("test","C")]
    split = ("split,trace_id\n"+"".join(f"{s},{t}\n" for s,t in roster)).encode()
    graph = "trace_id,parent_trace_id\nA,\nB,\nC,\n"
    ds = ["split,trace_id,trace_sha256\n" +
          "".join(f"{s},{t},{d*64}\n" for (s,t),d in zip(roster, x))
          for x in ("aab","abc")]
    vs = ["split,trace_id,device_namespace,device_id\n"+
          "".join(f"{s},{t},ns,{d}\n" for (s,t),d in zip(roster, x))
          for x in ("abc","abb")]
    policy = {str(i):{"ancestry":item(graph),"digests":item(ds[i]),"devices":item(vs[i])}
              for i in range(2)}
    return split, policy


def disjoint_reach(edges):
    seen = {"H"}
    while True:
        before = len(seen)
        for a,b in edges:
            if a in seen or b in seen:
                seen.update((a,b))
        if len(seen) == before:
            return seen


class TraceScenarioTest(unittest.TestCase):
    def test_mixed_valid_steps_do_not_form_coherent_path(self):
        split, policy = fixture()
        raw = json.dumps(policy).encode()
        got = audit(split,pin(split),raw,pin(raw),"train","test")
        self.assertFalse(got["any_coherent_scenario_reaches_held"])
        self.assertEqual(got["training_reached_by_coherent_scenario"], {"0":[],"1":[]})
        self.assertEqual(got["training_traces"][0]["classification"], "MIXED_EDGE_UNION_ONLY")
        forest = {r["trace_id"]:r for r in got["mixed_edge_union_only_witness_forest"]}
        self.assertEqual((forest["A"]["evidence"]["scenario_id"], forest["B"]["evidence"]["scenario_id"]), ("0","1"))
        self.assertEqual(forest["A"]["distance_to_held"],2)

    def test_same_group_keys_dont_combine_disjoint_memberships(self):
        nodes = ("T","X","Y","H")
        g = ("digest","same-label")
        _, rows, forest = scenario_reachability(nodes, ("T",), ("H",),
                  {"A":{g:["T","X"]},"B":{g:["Y","H"]}})
        self.assertFalse(rows[0]["reached_in_edge_union"])
        self.assertFalse(forest)

    def test_fail_closed_pins_roster_and_duplicate_json(self):
        split, policy = fixture()
        raw = json.dumps(policy).encode()
        with self.assertRaises(ValueError):
            audit(split,pin(split),raw,b"a"*64,"train","test")
        policy["0"]["digests"]["sha256"] = "0"*64
        raw = json.dumps(policy).encode()
        with self.assertRaises(ValueError):
            audit(split,pin(split),raw,pin(raw),"train","test")
        split, policy = fixture()
        for lay in ("digests", "devices"):
            policy["1"][lay] = item(policy["1"][lay]["csv"].replace("test,C,", "test,D,"))
        raw = json.dumps(policy).encode()
        with self.assertRaisesRegex(ValueError, "scored roster"):
            audit(split,pin(split),raw,pin(raw),"train","test")
        dup = b'{"a":0,"a":0}'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit(split,pin(split),dup,pin(dup),"train","test")

    def test_exact_independent_clique_closure_and_mixed_witnesses(self):
        rng = random.Random(4212)
        nodes = ["T1","T2","B1","B2","B3","H"]
        for _ in range(1100):
            worlds, edges = {}, {}
            for j in range(rng.randrange(1,5)):
                key = str(j)
                groups = {(rng.choice(("digest","device","root")), str(q)): rng.sample(nodes, rng.randrange(1,4))
                          for q in range(rng.randrange(1,8))}
                worlds[key] = groups
                edges[key] = {tuple(sorted(pair)) for grp in groups.values()
                              for pair in combinations(grp,2)}
            expected = {k:disjoint_reach(e) for k,e in edges.items()}
            union = disjoint_reach(set.union(*edges.values()))
            result, rows, forest = scenario_reachability(nodes, nodes[:2], ["H"], worlds)
            fmap = {r["trace_id"]: r for r in forest}
            for row in rows:
                t = row["trace_id"]
                hit = [k for k,v in expected.items() if t in v]
                self.assertEqual(row["reached_scenarios"],hit)
                self.assertEqual(row["reached_in_edge_union"],t in union)
                self.assertEqual({k for k,v in result.items() if t in v},set(hit))
                if t in union and not hit:
                    self.assertEqual(row["classification"],"MIXED_EDGE_UNION_ONLY")
                    traversed = set()
                    while t != "H":
                        now = fmap[t]
                        step = now["evidence"]
                        dest = now["next_trace_id"]
                        proof = worlds[step["scenario_id"]][(step["kind"],*step["key_parts"])]
                        self.assertTrue({t,dest} <= set(proof))
                        self.assertNotIn(t,traversed)
                        traversed.add(t)
                        t=dest
                else:
                    self.assertEqual(row["classification"],"EVERY_COHERENT_SCENARIO" if len(hit)==len(worlds)
                                     else "SOME_COHERENT_SCENARIOS" if hit else "NOT_REACHED_IN_DECLARATIONS")


if __name__ == "__main__":
    unittest.main()
