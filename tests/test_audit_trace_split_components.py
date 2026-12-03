import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_trace_split_components import audit


def encoded(header, rows):
    raw = (header + "\n" + "".join(",".join(row) + "\n" for row in rows)).encode()
    return raw, hashlib.sha256(raw).hexdigest()


def manifests(roster, dag):
    return (*encoded("split,trace_id", [(split, trace) for trace, split in roster.items()]),
            *encoded("trace_id,parent_trace_id",
                     [(trace, p) for trace, parents in dag.items() for p in parents or [""]]))


class TestSplitComponents(unittest.TestCase):
    def test_transitive_and_unscored_bridge(self):
        dag = {"r0": [], "r1": [], "r2": [], "a": ["r0"], "b": ["r0", "r1"],
               "c": ["r1"], "d": ["r2"], "not_scored": ["r1", "r2"]}
        roster = {"a": "test", "b": "train", "c": "test", "d": "validation"}
        result = audit(*manifests(roster, dag))
        self.assertEqual(result["component_count"], 2)
        self.assertEqual(result["minimum_trace_split_reassignments"], 1)
        self.assertEqual(result["mixed_components"], [{
            "trace_ids": ["a", "b", "c"],
            "trace_counts_by_original_split": {"test": 2, "train": 1},
            "minimum_trace_split_reassignments": 1,
            "equally_nearest_original_splits": ["test"],
            "lexical_tie_witness_split": "test",
        }])
        del roster["b"]
        self.assertEqual(audit(*manifests(roster, dag))["component_count"], 3)

    def test_tie_repetition_and_malformed(self):
        dag = {"r": [], "a": ["r"], "b": ["r"], "c": ["a", "b"], "d": ["c", "a"]}
        data = manifests({"a": "z", "d": "a"}, dag)
        row = audit(*data)["mixed_components"][0]
        self.assertEqual(row["equally_nearest_original_splits"], ["a", "z"])
        self.assertEqual(row["lexical_tie_witness_split"], "a")
        self.assertEqual(row["trace_ids"], ["a", "d"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit(data[0], "0" * 64, *data[2:])
        bad = dict(dag, not_scored=["not_scored"])
        with self.assertRaisesRegex(ValueError, "cycle"):
            audit(*manifests({"a": "z", "d": "a"}, bad))

    def test_random_layouts_against_brute_assignments(self):
        rng = random.Random(20261203)
        for _ in range(1000):
            names = list("abcdef")
            dag = {t: [p for p in names[:i] if rng.randrange(3) == 0]
                   for i, t in enumerate(names)}
            population = rng.sample(names, rng.randrange(2, 7))
            roles = ["test", "train"] + (["validation"] if len(population) >= 3 else [])
            labels = roles + [rng.choice(roles) for _ in population[len(roles):]]
            roster = dict(zip(population, labels))

            def roots(trace):
                return set.union(*(roots(p) for p in dag[trace])) if dag[trace] else {trace}

            links = {(i, j) for i, j in itertools.combinations(range(len(population)), 2)
                     if roots(population[i]) & roots(population[j])}
            best = min(sum(a != b for a, b in zip(c, labels))
                       for c in itertools.product(roles, repeat=len(population))
                       if all(c[i] == c[j] for i, j in links))
            result = audit(*manifests(roster, dag))
            self.assertEqual(result["minimum_trace_split_reassignments"], best)
            reordered = audit(*manifests(
                dict(reversed(list(roster.items()))),
                {t: list(reversed(dag[t])) for t in reversed(dag)},
            ))
            self.assertEqual({k: v for k, v in result.items() if not k.endswith("sha256")},
                             {k: v for k, v in reordered.items() if not k.endswith("sha256")})

    def test_entry_point(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_trace_split_components.py"
        with tempfile.TemporaryDirectory() as temp:
            a, ap, b, bp = manifests({"x": "train", "y": "test"},
                                      {"r": [], "x": ["r"], "y": ["r"]})
            s, g = Path(temp, "splits.csv"), Path(temp, "ancestry.csv")
            s.write_bytes(a)
            g.write_bytes(b)
            args = [sys.executable, str(script), "--splits", str(s),
                    "--splits-sha256", ap, "--ancestry", str(g), "--ancestry-sha256", bp]
            r = subprocess.run(args, capture_output=True, text=True, check=False)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertEqual(json.loads(r.stdout)["minimum_trace_split_reassignments"], 1)
            args[-1] = "0" * 64
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
