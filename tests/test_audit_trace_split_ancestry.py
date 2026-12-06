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


class RootOriginTests(unittest.TestCase):
    SETUP = args([("train", "derived2"), ("train", "derived1"),("test","eval")],
                 [("derived1","mid"),("mid","hidden"),("derived2","hidden"),
                  ("eval","other"),("hidden",""),("other",""),("unused","")])

    def with_origins(self, rows):
        raw, pin = manifest("root_trace_id,origin_split", rows)
        return audit(*self.SETUP, origin_raw=raw, origin_pin=pin)

    def test_unscored_held_root_can_be_used_without_cross_split_overlap(self):
        old = audit(*self.SETUP)
        self.assertTrue(old["declared_ancestry_disjoint"])
        self.assertNotIn("declared_ancestry_ready", old)
        strict = self.with_origins([("unused","test"),("hidden","test"),("other","test")])
        self.assertTrue(strict["declared_ancestry_disjoint"])
        self.assertTrue(strict["root_origins_complete"])
        self.assertEqual(strict["root_origin_violations"], [
            {"root_trace_id":"hidden","origin_split":"test",
             "out_of_origin_witness_by_split":{"train":"derived1"}}])
        self.assertFalse(strict["declared_ancestry_ready"])

    def test_full_roster_and_exact_owner_allocation(self):
        good = self.with_origins([("other","test"),("hidden","train"),("unused","val")])
        self.assertTrue(good["declared_ancestry_ready"])
        self.assertEqual(good["root_origin_violations"],[])
        incomplete = self.with_origins([("other","test"),("hidden","train"),("mid","train")])
        self.assertEqual(incomplete["root_origin_missing_roots"],["unused"])
        self.assertEqual(incomplete["root_origin_unexpected_roots"],["mid"])
        self.assertFalse(incomplete["declared_ancestry_ready"])
        for rows in ([("hidden","train"),("hidden","test")],
                     [("../bad","train")], [("hidden","bad split")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.with_origins(rows)
        raw,pin=manifest("root_trace_id,origin_split",[("hidden","train")])
        for kw in (dict(origin_raw=raw), dict(origin_pin=pin),
                   dict(origin_raw=raw,origin_pin="0"*64)):
            with self.assertRaises(ValueError):
                audit(*self.SETUP,**kw)

    def test_independent_assignments_over_multi_root_graph(self):
        from itertools import product
        roles=[("train","a"),("test","b"),("cal","c")]
        roots=("r","s","t")
        for masks in product(range(1,8),repeat=len(roles)):
            reach={n:{root for i,root in enumerate(roots) if mask & (1<<i)}
                   for (_,n),mask in zip(roles,masks)}
            graph=[(r,"") for r in roots]+[(x,p) for x,ps in reach.items() for p in ps]
            for owners in (("train","test","cal"),("test","cal","train")):
                lookup=dict(zip(roots,owners))
                raw,pin=manifest("root_trace_id,origin_split",list(lookup.items()))
                out=audit(*args(roles,graph),origin_raw=raw,origin_pin=pin)
                expected={r:{s:n for s,n in roles if r in reach[n] and lookup[r]!=s} for r in roots}
                self.assertEqual({v["root_trace_id"]:v["out_of_origin_witness_by_split"]
                                   for v in out["root_origin_violations"]},
                                 {r:m for r,m in expected.items() if m})
                self.assertEqual(out["declared_ancestry_ready"], not any(expected.values()))

    def test_cli_origin_mismatch_returns_one_and_bad_pin_returns_two(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as tmp:
            ps,pg,po=[Path(tmp)/n for n in ("splits","graph","origins")]
            x,xp,y,yp=self.SETUP
            ps.write_bytes(x);pg.write_bytes(y)
            command=[sys.executable,str(script),"--splits",str(ps),"--splits-sha256",xp,
                     "--ancestry",str(pg),"--ancestry-sha256",yp,"--root-origins",str(po)]
            for owner,status in (("train",0),("test",1),("test",2)):
                raw,pin=manifest("root_trace_id,origin_split",
                                 [("hidden",owner),("other","test"),("unused","test")])
                po.write_bytes(raw)
                r=subprocess.run([*command,"--root-origins-sha256",pin if status<2 else "0"*64],
                                 capture_output=True,text=True)
                self.assertEqual(r.returncode,status,r.stderr)
                if status<2:
                    self.assertEqual(json.loads(r.stdout)["declared_ancestry_ready"],status==0)
                else:
                    self.assertEqual(r.stdout,"")


class RootDigestTests(unittest.TestCase):
    SETUP = RootOriginTests.SETUP
    digest1 = "1"*64
    digest2 = "2"*64

    def check_digests(self, rows, **kwargs):
        raw, pin = manifest("root_trace_id,root_sha256", rows)
        return audit(*self.SETUP, digest_raw=raw, digest_pin=pin, **kwargs)

    def test_unscored_aliases_cross_splits_through_descendants(self):
        origin = manifest("root_trace_id,origin_split",
                          [("hidden", "train"), ("unused", "val"), ("other", "test")])
        old = audit(*self.SETUP, origin_raw=origin[0], origin_pin=origin[1])
        self.assertTrue(old["declared_ancestry_ready"])
        report = self.check_digests([("unused", self.digest1), ("other", self.digest1),
                                     ("hidden", self.digest1)], origin_raw=origin[0],
                                    origin_pin=origin[1])
        self.assertTrue(report["declared_ancestry_disjoint"])
        self.assertTrue(report["declared_root_origin_partition_holds"])
        self.assertFalse(report["declared_ancestry_ready"])
        self.assertEqual(report["cross_split_root_digest_aliases"], [{
            "root_sha256": self.digest1, "witness_trace_by_root_and_split":
            {"hidden": {"train": "derived1"}, "other": {"test": "eval"}}
        }])

    def test_unused_and_same_split_aliases_are_not_reported_as_cross_split(self):
        report = self.check_digests([("hidden", self.digest1), ("unused", self.digest1),
                                     ("other", self.digest2)])
        self.assertTrue(report["declared_ancestry_ready"])
        self.assertEqual(report["cross_split_root_digest_aliases"], [])
        setup = args([("train", "a"), ("train", "b"), ("test", "t")],
                     [("a", "r"), ("b", "s"), ("t", "u"), ("r", ""), ("s", ""), ("u", "")])
        raw,pin = manifest("root_trace_id,root_sha256",
                           [("r", self.digest1), ("s", self.digest1), ("u", self.digest2)])
        self.assertTrue(audit(*setup, digest_raw=raw, digest_pin=pin)["declared_ancestry_ready"])

    def test_inventory_complete_and_pinned(self):
        out = self.check_digests([("hidden", self.digest1), ("mid", self.digest2),
                                  ("other", self.digest2)])
        self.assertEqual(out["root_digest_missing_roots"], ["unused"])
        self.assertEqual(out["root_digest_unexpected_roots"], ["mid"])
        self.assertFalse(out["declared_ancestry_ready"])
        for rows in ([("hidden", self.digest1), ("hidden", self.digest1)],
                     [("other","F"*64)], [("hidden","garbage")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.check_digests(rows)
        raw,pin = manifest("root_trace_id,root_sha256", [("hidden", self.digest1)])
        for kw in (dict(digest_raw=raw), dict(digest_pin=pin),
                   dict(digest_raw=raw,digest_pin="0"*64)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                audit(*self.SETUP, **kw)

    def test_alias_oracle_for_every_small_digest_and_dag_assignment(self):
        from itertools import product
        roots=("r","s","t")
        roles=[("train","a"),("test","b")]
        for masks in product(range(1,8),repeat=2):
            reach={n:{root for i,root in enumerate(roots) if mask & (1<<i)}
                   for (_,n),mask in zip(roles,masks)}
            graph=[(r,"") for r in roots]+[(x,p) for x,ps in reach.items() for p in ps]
            for labels in product((self.digest1,self.digest2),repeat=len(roots)):
                raw,pin=manifest("root_trace_id,root_sha256", list(zip(roots,labels)))
                expected = {}
                for digest in set(labels):
                    members={r:{s:n for s,n in roles if r in reach[n]}
                             for r,d in zip(roots,labels) if d==digest}
                    members={r:rs for r,rs in members.items() if rs}
                    if len(members)>1 and set().union(*(set(v) for v in members.values()))=={"train","test"}:
                        expected[digest]=members
                out=audit(*args(roles,graph),digest_raw=raw,digest_pin=pin)
                self.assertEqual({a["root_sha256"]:a["witness_trace_by_root_and_split"]
                                  for a in out["cross_split_root_digest_aliases"]}, expected)
                self.assertEqual(out["declared_ancestry_ready"],
                                 not expected and not(reach["a"] & reach["b"]))

    def test_cli_distinct_root_bytes_and_aliases_and_stale_pin(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as tmp:
            ps,pg,pd=[Path(tmp)/n for n in ("splits","graph","digests")]
            x,xp,y,yp=self.SETUP
            ps.write_bytes(x); pg.write_bytes(y)
            command=[sys.executable,str(script),"--splits",str(ps),"--splits-sha256",xp,
                     "--ancestry",str(pg),"--ancestry-sha256",yp,"--root-digests",str(pd)]
            for other,status in ((self.digest2,0),(self.digest1,1),(self.digest1,2)):
                raw,pin=manifest("root_trace_id,root_sha256",
                                 [("hidden",self.digest1),("other",other),("unused",self.digest1)])
                pd.write_bytes(raw)
                r=subprocess.run([*command,"--root-digests-sha256",pin if status<2 else "0"*64],
                                 capture_output=True,text=True)
                self.assertEqual(r.returncode,status,r.stderr)
                if status<2:
                    self.assertEqual(json.loads(r.stdout)["declared_ancestry_ready"],status==0)
                else:
                    self.assertEqual(r.stdout,"")
