from collections import deque
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from test_audit_trace_fused_exposure import example, receipts
from tools.audit_trace_layer_sufficiency import audit

LAYER_SETS = [frozenset(c) for n in range(4)
              for c in combinations(("digest", "device", "root"), n)]


class LayerSufficiencyTest(unittest.TestCase):
    def test_three_layers_then_two_distinct_explanations_with_same_necessary_layer(self):
        split, graph, dh, dv = example()
        out = audit(*receipts(split, graph, dh, dv), "train", "held")
        rows = {r["trace_id"]: r for r in out["training_traces"]}
        self.assertEqual(rows["T"]["minimal_sufficient_layer_sets"], [["digest", "device", "root"]])
        self.assertFalse(rows["U"]["reached_in_full_graph"])
        self.assertEqual(rows["U"]["necessary_layers_across_all_routes_to_any_held_trace"], [])
        # T must traverse its digest through X. X can proceed through the device
        # to H, or a second root to Z, neither locked to the other route.
        dv["H"] = dv["X"]
        graph["S"] = []
        graph["X"] = ["S"]
        graph["Z"] = ["S"]
        out = audit(*receipts(split, graph, dh, dv), "train", "held")
        rows = {r["trace_id"]: r for r in out["training_traces"]}
        self.assertEqual(rows["T"]["minimal_sufficient_layer_sets"],
                         [["digest", "device"], ["digest", "root"]])
        self.assertEqual(rows["T"]["necessary_layers_across_all_routes_to_any_held_trace"], ["digest"])
        self.assertEqual(rows["X"]["minimal_sufficient_layer_sets"], [["device"], ["root"]])
        self.assertEqual(rows["X"]["necessary_layers_across_all_routes_to_any_held_trace"], [])

    def test_independent_path_oracle(self):
        rng = random.Random(108112)
        for _ in range(1150):
            keys = [f"n{i}" for i in range(rng.randrange(4, 10))]
            split = dict(zip(keys[1:], ["train", "held"] +
                             [rng.choice(["train", "held", "aux"]) for _ in keys[3:]]))
            graph = {k: rng.sample(keys[:i], rng.randrange(min(2, i)+1))
                     for i, k in enumerate(keys)}
            dh = {k: rng.randrange(5) for k in split}
            dv = {k: (str(rng.randrange(2)), str(rng.randrange(3))) for k in split}

            def roots(k):
                return set().union(*(roots(x) for x in graph[k])) if graph[k] else {k}

            root = {k: roots(k) for k in split}
            adj = {
                a: {b: {kind for kind, is_edge in (
                    ("root", root[a] & root[b]), ("device", dv[a] == dv[b]),
                    ("digest", dh[a] == dh[b])) if is_edge}
                    for b in split if a != b}
                for a in split
            }

            def reachable(a, layers):
                todo, seen = deque([a]), {a}
                while todo:
                    x = todo.popleft()
                    if split[x] == "held":
                        return True
                    for b, edge_types in adj[x].items():
                        if b not in seen and layers & edge_types:
                            seen.add(b)
                            todo.append(b)
                return False

            report = audit(*receipts(split, graph, dh, dv), "train", "held")
            expected = {a: [s for s in LAYER_SETS if reachable(a,s)]
                        for a in split if split[a] == "train"}
            self.assertEqual(len(report["layer_subset_summary"]), 8)
            for s in report["layer_subset_summary"]:
                self.assertEqual(s["reached_training_trace_count"],
                                 sum(frozenset(s["layers"]) in cand for cand in expected.values()))
            self.assertEqual(set(expected), {r["trace_id"] for r in report["training_traces"]})
            for row in report["training_traces"]:
                choices = expected[row["trace_id"]]
                minima = {c for c in choices if not any(low < c for low in choices)}
                necessary = set.intersection(*(set(m) for m in minima)) if minima else set()
                self.assertEqual({frozenset(m) for m in row["minimal_sufficient_layer_sets"]}, minima)
                self.assertEqual(set(row["necessary_layers_across_all_routes_to_any_held_trace"]), necessary)
                self.assertEqual(row["reached_in_full_graph"], bool(choices))
            self.assertEqual(report["paired_splits_declared_disjoint_under_fusion"],
                             not any(expected.values()))

    def test_pin_roster_and_cli_status(self):
        raw = receipts(*example())
        with self.assertRaises(ValueError):
            audit(raw[0], "0"*64, *raw[2:], "train", "held")
        with self.assertRaises(ValueError):
            audit(*raw, "train", "train")
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            cmd = [sys.executable, str(root / "tools/audit_trace_layer_sufficiency.py"),
                   "--training-split", "train", "--held-split", "held"]
            for idx, name in enumerate(("splits", "ancestry", "digests", "devices")):
                f = Path(d) / (name + ".csv")
                f.write_bytes(raw[2 * idx])
                cmd.extend(["--" + name, str(f), "--" + name + "-sha256", raw[2 * idx + 1]])
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads(result.stdout)["paired_splits_declared_disjoint_under_fusion"])
            cmd[-1] = "1" * 64
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
