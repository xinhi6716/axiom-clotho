import hashlib
from itertools import combinations
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools.audit_trace_training_quarantine import audit

CLI = Path(__file__).resolve().parents[1] / "tools/audit_trace_training_quarantine.py"


def manifest(header, rows):
    raw = ("\n".join([header] + [",".join(row) for row in rows]) + "\n").encode()
    return raw, hashlib.sha256(raw).hexdigest()


def inputs(splits, graph):
    return (*manifest("split,trace_id", splits), *manifest("trace_id,parent_trace_id", graph))


class TrainingQuarantineTest(unittest.TestCase):
    def test_bridge_is_removed_but_its_unused_ancestry_is_not_deleted(self):
        graph = [("a", ""), ("b", ""), ("bridge", "a"), ("bridge", "b"),
                 ("t", "b"), ("h", "a"), ("val", "b")]
        split = [("fit", "bridge"), ("fit", "t"), ("test", "h"), ("val", "val")]
        report = audit(*inputs(split, graph), "fit", "test")
        self.assertEqual(report["minimum_training_quarantine_count"], 1)
        self.assertEqual(report["hypothetical_training_retained_count"], 1)
        self.assertEqual(report["training_quarantine"], [
            {"training_trace_id": "bridge", "shared_root_count": 1,
             "declared_root_witness": "a", "protected_trace_witness": "h"}
        ])
        self.assertEqual(report["original_pair_shared_roots"], [
            {"root_trace_id": "a", "witness_trace_by_split": {"fit": "bridge", "test": "h"}}
        ])

    def test_random_minimum_independent_roots_and_subset_enumerator(self):
        rng = random.Random(2102)
        for _ in range(1600):
            nodes = [f"n{i}" for i in range(8)]
            parents = {n: [p for p in nodes[:i] if rng.randrange(4) == 0]
                       for i, n in enumerate(nodes)}
            grd = [(n, p) for n, ps in parents.items() for p in (ps or [""])]
            train, held = nodes[:4], nodes[4:7]
            splits = [("train", n) for n in train] + [("held", n) for n in held]
            rng.shuffle(grd)
            rng.shuffle(splits)
            def roots(t):
                return set().union(*(roots(p) for p in parents[t])) if parents[t] else {t}
            hr = set().union(*(roots(n) for n in held))
            expected = []
            for k in range(len(train)+1):
                for drop in combinations(train, k):
                    if all(not (roots(t) & hr) for t in train if t not in drop):
                        expected.append(drop)
                if expected:
                    break
            got = audit(*inputs(splits, grd), "train", "held")
            actual = got["training_quarantine"]
            self.assertEqual(expected, [tuple(row["training_trace_id"] for row in actual)])
            self.assertEqual(got["hypothetical_training_is_empty"], len(actual)==len(train))
            for row in actual:
                t = row["training_trace_id"]
                common = sorted(roots(t) & hr)
                self.assertEqual(row["shared_root_count"], len(common))
                self.assertEqual(row["declared_root_witness"], common[0])
                self.assertEqual(row["protected_trace_witness"],
                                 min(h for h in held if common[0] in roots(h)))

    def test_bad_pins_roles_and_unscored_cycle(self):
        g = [("a", ""), ("h", "a")]
        s = [("fit", "a"), ("held", "h")]
        sp, sh, gp, gh = inputs(s, g)
        for data, roles in (
            ((sp, sh, gp+b"\n", gh), ("fit", "held")),
            ((sp+b"\n", sh, gp, gh), ("fit", "held")),
            ((sp, sh, gp, gh), ("fit", "fit")),
            ((sp, sh, gp, gh), ("fit", "missing")),
            (inputs(s, g+[("d", "e"), ("e", "d")]), ("fit", "held")),
        ):
            with self.assertRaises(ValueError):
                audit(*data, *roles)

    def test_cli_statuses(self):
        splits = [("fit", "a"), ("test", "h")]
        with tempfile.TemporaryDirectory() as td:
            s, g = Path(td)/"split", Path(td)/"graph"
            for changed, expected in [(False, 0), (True, 1), (None, 2)]:
                graph = [("a", ""), ("h", "a" if changed is not False else "")]
                sp, sh, gp, gh = inputs(splits, graph)
                s.write_bytes(sp)
                g.write_bytes(gp)
                q = subprocess.run([sys.executable, str(CLI), "--splits", str(s),
                    "--splits-sha256", sh, "--ancestry", str(g), "--ancestry-sha256",
                    gh if changed is not None else "0"*64, "--training-split", "fit",
                    "--protected-split", "test"], text=True, capture_output=True)
                self.assertEqual(q.returncode, expected, q.stderr)
                if changed is not None:
                    self.assertEqual(json.loads(q.stdout)["original_pair_root_disjoint"], not changed)
