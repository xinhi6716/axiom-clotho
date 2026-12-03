from collections import deque
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_trace_fused_exposure import audit


def manifest(header, rows):
    buf = io.StringIO(newline="")
    out = csv.writer(buf)
    out.writerow(header)
    out.writerows(rows)
    raw = buf.getvalue().encode()
    return raw, hashlib.sha256(raw).hexdigest()


def receipts(split, graph, digests, devices):
    return [
        x for args in (
            (("split", "trace_id"), [(s, n) for n, s in split.items()]),
            (("trace_id", "parent_trace_id"),
             [(n, p) for n, parents in graph.items() for p in (parents or [""])]),
            (("split", "trace_id", "trace_sha256"),
             [(s, n, f"{digests[n]:064x}") for n, s in split.items()]),
            (("split", "trace_id", "device_namespace", "device_id"),
             [(s, n, *devices[n]) for n, s in split.items()]),
        ) for x in manifest(*args)]


def example():
    split = {"T": "train", "X": "train", "Y": "validation", "H": "held", "Z": "held",
             "U": "train"}
    graph = {"R": [], "T": [], "X": [], "Y": ["R"], "H": ["R"], "Z": [], "U": []}
    digests = {"T": 1, "X": 1, "Y": 2, "H": 3, "Z": 4, "U": 5}
    devices = {"T": ("a", "t"), "X": ("a", "bridge"), "Y": ("a", "bridge"),
               "H": ("a", "h"), "Z": ("a", "z"), "U": ("b", "z")}
    return split, graph, digests, devices


def collapsed_clique_oracle(split, graph, digests, devices):
    def roots(n):
        if graph[n]:
            return set().union(*(roots(p) for p in graph[n]))
        return {n}

    root_at = {n: roots(n) for n in split}

    def edge(a, b, layer):
        return {"digest": digests[a] == digests[b], "device": devices[a] == devices[b],
                "root": bool(root_at[a] & root_at[b])}[layer]

    def distances(layers):
        ans = {n: 0 for n, s in split.items() if s == "held"}
        q = deque(ans)
        while q:
            n = q.popleft()
            for m in split:
                if m not in ans and any(edge(n, m, layer) for layer in layers):
                    ans[m] = ans[n] + 1
                    q.append(m)
        return ans

    layers = ("root", "digest", "device")
    return distances(layers), {key: distances([key]) for key in layers}, root_at


class FusedExposureTest(unittest.TestCase):
    def test_three_layers_needed_and_namespace_distinct(self):
        payload = receipts(*example())
        out = audit(*payload, "train", "held")
        self.assertEqual(out["training_requiring_multiple_layers"], ["T", "X"])
        self.assertEqual(out["training_reached_by_one_layer"], {"device": [], "digest": [], "root": []})
        self.assertEqual(out["global_multi_device_digest_group_count"], 1)
        nodes = {x["trace_id"]: x for x in out["shortest_witness_forest"]}
        chain = []
        here = "T"
        while nodes[here]["evidence"] is not None:
            chain.append(nodes[here]["evidence"]["kind"])
            here = nodes[here]["next_trace_id"]
        self.assertEqual(chain, ["digest", "device", "root"])
        self.assertEqual(here, "H")
        self.assertEqual(nodes["T"]["distance_to_held"], 3)
        self.assertNotIn("U", nodes)

    def test_same_layer_transitive_is_not_multilayer(self):
        split, graph, dh, dv = example()
        graph["T"] = ["R2"]
        graph["R2"] = []
        graph["Y"].append("R2")
        out = audit(*receipts(split, graph, dh, dv), "train", "held")
        self.assertIn("T", out["training_reached_by_one_layer"]["root"])
        self.assertNotIn("T", out["training_requiring_multiple_layers"])

    def test_clique_oracle_and_witnesses(self):
        rng = random.Random(61497)
        for _ in range(1450):
            all_ids = [f"n{i}" for i in range(rng.randrange(5, 11))]
            score = all_ids[2:]
            split = dict(zip(score, ["train", "held"] +
                         [rng.choice(["train", "held", "validation"]) for _ in score[2:]]))
            graph = {n: rng.sample(all_ids[:i], rng.randint(0, min(2, i)))
                     for i, n in enumerate(all_ids)}
            dh = {n: rng.randrange(6) for n in split}
            dv = {n: (str(rng.randrange(2)), str(rng.randrange(4))) for n in split}
            expected, one, roots = collapsed_clique_oracle(split, graph, dh, dv)
            actual = audit(*receipts(split, graph, dh, dv), "train", "held")
            train = {n for n, s in split.items() if s == "train"}
            fused = sorted(train & expected.keys())
            self.assertEqual(actual["training_reached_in_fused_graph"], fused)
            self.assertEqual(actual["training_requiring_multiple_layers"],
                             [n for n in fused if all(n not in layer for layer in one.values())])
            for k in one:
                self.assertEqual(actual["training_reached_by_one_layer"][k],
                                 sorted(train & one[k].keys()))
            forest = {x["trace_id"]: x for x in actual["shortest_witness_forest"]}
            self.assertTrue(set(fused) <= forest.keys())
            for a, row in forest.items():
                self.assertEqual(row["distance_to_held"], expected[a])
                b = row["next_trace_id"]
                if b is None:
                    self.assertEqual(split[a], "held")
                    continue
                self.assertEqual(forest[b]["distance_to_held"] + 1, expected[a])
                key = row["evidence"]["key_parts"]
                kind = row["evidence"]["kind"]
                if kind == "root":
                    self.assertIn(key[0], roots[a] & roots[b])
                elif kind == "device":
                    self.assertEqual(key, dv[a])
                    self.assertEqual(key, dv[b])
                else:
                    self.assertEqual(int(key[0], 16), dh[a])
                    self.assertEqual(int(key[0], 16), dh[b])

    def test_clean_scoped_routine_and_row_order(self):
        split, graph, dh, dv = example()
        graph["Y"] = []
        before = audit(*receipts(split, graph, dh, dv), "train", "held")
        after = audit(*receipts(dict(reversed(list(split.items()))),
                               dict(reversed(list(graph.items()))), dh, dv), "train", "held")
        self.assertTrue(before["paired_splits_declared_disjoint_under_fusion"])
        self.assertEqual(before["shortest_witness_forest"], [])
        before.pop("manifest_sha256")
        after.pop("manifest_sha256")
        self.assertEqual(before, after)

    def test_manifest_mismatch_and_cycle_fail_closed(self):
        raw = receipts(*example())
        with self.assertRaises(ValueError):
            audit(raw[0], "0"*64, *raw[2:], "train", "held")
        with self.assertRaises(ValueError):
            audit(*raw, "train", "train")
        split, graph, dh, dv = example()
        graph["R"] = ["H"]
        with self.assertRaises(ValueError):
            audit(*receipts(split, graph, dh, dv), "train", "held")
        split, graph, dh, dv = example()
        del split["T"]
        inconsistent = receipts(split, graph, dh, dv)
        with self.assertRaisesRegex(ValueError, "exact scored"):
            audit(*raw[:4], *inconsistent[4:], "train", "held")

    def test_cli_accept_returns_flag_and_pin_error(self):
        raw = receipts(*example())
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            cmd = [sys.executable, str(root / "tools/audit_trace_fused_exposure.py"),
                   "--training-split", "train", "--held-split", "held"]
            for idx, name in enumerate(("splits", "ancestry", "digests", "devices")):
                f = Path(d) / (name + ".csv")
                f.write_bytes(raw[2 * idx])
                cmd.extend(["--" + name, str(f), "--" + name + "-sha256", raw[2 * idx + 1]])
            result = subprocess.run(cmd, capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("T", json.loads(result.stdout)["training_requiring_multiple_layers"])
            cmd[-1] = "1" * 64
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
