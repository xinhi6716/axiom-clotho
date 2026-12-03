import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_trace_split_ancestry import audit


def manifest(header, rows):
    blob = (header + "\n" + "".join(",".join(row) + "\n" for row in rows)).encode()
    return blob, hashlib.sha256(blob).hexdigest()


def args(splits, graph):
    return (*manifest("split,trace_id", splits),
            *manifest("trace_id,parent_trace_id", graph))


class TraceAncestryTests(unittest.TestCase):
    def test_diamond_and_original_vs_transformed(self):
        splits = [("eval", "d"), ("train", "r"), ("eval", "e"), ("val", "s")]
        graph = [("u", ""), ("r", ""), ("s", ""), ("a", "r"), ("b", "r"),
                 ("d", "a"), ("d", "b"), ("d", "s"), ("e", "a")]
        got = audit(*args(splits, graph))
        self.assertEqual(got["cross_split_roots"], [
            {"root_trace_id": "r", "witness_trace_by_split": {"eval": "d", "train": "r"}},
            {"root_trace_id": "s", "witness_trace_by_split": {"eval": "d", "val": "s"}},
        ])
        self.assertEqual((got["declared_roots"], got["used_roots"]), (3, 2))
        self.assertEqual(got, audit(*args(splits[::-1], graph[::-1])) |
                         {k: got[k] for k in ("split_manifest_sha256", "ancestry_manifest_sha256")})

    def test_invalid_and_tamper(self):
        splits = [("train", "r"), ("test", "s")]
        graph = [("r", ""), ("s", "")]
        for roles, rows in [
            (splits + [("val", "r")], graph),
            (splits + [("val", "missing")], graph),
            (splits, graph + [("x", "missing")]),
            (splits, graph + [("x", "y"), ("y", "x")]),
            (splits, graph + [("s", "r")]),
            (splits, graph + [("s", "")]),
            (splits, graph + [("x", "../etc")]),
        ]:
            with self.subTest(roles=roles, rows=rows), self.assertRaises(ValueError):
                audit(*args(roles, rows))
        a, ap, b, bp = args(splits, graph)
        for inputs in [(a + b"\n", ap, b, bp), (a, ap, b + b"\n", bp)]:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit(*inputs)

    def test_oracle(self):
        rng = random.Random(193)
        for _ in range(1200):
            splits, graph, parents = [], [], {}
            for i in range(12):
                name = "x" + str(i)
                choices = rng.sample(list(parents), min(i, rng.randrange(4)))
                parents[name] = choices
                graph.extend((name, p) for p in choices or [""])
                split = ("train", "test")[i] if i < 2 else rng.choice(["train", "test", "cal", None])
                if split:
                    splits.append((split, name))

            witnesses = {}
            for split, node in splits:
                stack = [node]
                while stack:
                    n = stack.pop()
                    if parents[n]:
                        stack.extend(parents[n])
                    else:
                        d = witnesses.setdefault(n, {})
                        d[split] = min(d.get(split, node), node)
            rng.shuffle(graph)
            expected = [{"root_trace_id": root, "witness_trace_by_split": roles}
                        for root, roles in sorted(witnesses.items()) if len(roles) > 1]
            result = audit(*args(splits, graph))
            self.assertEqual(result["cross_split_roots"], expected)
            self.assertEqual(result["used_roots"], len(witnesses))

    def test_cli_clean_cross_and_missing(self):
        code = Path(__file__).resolve().parents[1] / "tools/audit_trace_split_ancestry.py"
        roles = [("train", "a"), ("test", "b")]
        for expected, graph in [(0, [("a", ""), ("b", "")]),
                                (1, [("a", ""), ("b", "a")]),
                                (2, [("a", "")])]:
            x, xp, y, yp = args(roles, graph)
            with TemporaryDirectory() as d:
                first, second = Path(d) / "x.csv", Path(d) / "y.csv"
                first.write_bytes(x)
                second.write_bytes(y)
                got = subprocess.run([sys.executable, str(code), "--splits", str(first),
                                      "--ancestry", str(second), "--splits-sha256", xp,
                                      "--ancestry-sha256", yp], capture_output=True, text=True)
            self.assertEqual(got.returncode, expected, got.stderr)
            if expected < 2:
                self.assertEqual(json.loads(got.stdout)["cross_split_root_count"], expected)
