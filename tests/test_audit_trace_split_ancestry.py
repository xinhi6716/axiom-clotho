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


class RootDeviceTests(unittest.TestCase):
    SETUP = RootOriginTests.SETUP
    HEADER = "root_trace_id,device_id,device_split"
    GOOD = [("hidden", "chip1", "train"), ("other", "chip2", "test"),
            ("unused", "chip1", "train")]

    def check_devices(self, rows, **kwargs):
        raw, pin = manifest(self.HEADER, rows)
        return audit(*self.SETUP, device_raw=raw, device_pin=pin, **kwargs)

    def test_distinct_bytes_can_still_leak_one_device(self):
        blob, sha = manifest("root_trace_id,root_sha256",
                             [("hidden", "1"*64), ("other", "2"*64), ("unused", "3"*64)])
        opts = dict(digest_raw=blob, digest_pin=sha)
        self.assertTrue(audit(*self.SETUP, **opts)["declared_ancestry_ready"])
        rows = [("hidden", "chip1", "train"), ("other", "chip1", "test"),
                ("unused", "chip1", "train")]
        out = self.check_devices(rows, **opts)
        self.assertTrue(out["declared_root_digest_partition_holds"])
        self.assertFalse(out["declared_ancestry_ready"])
        self.assertEqual(out["root_device_assignment_conflicts"],
                         [{"device_id": "chip1", "declared_splits": ["test", "train"]}])
        self.assertEqual(out["root_device_partition_violations"], [])

    def test_same_owner_checks_unscored_roots_and_descendants(self):
        self.assertTrue(self.check_devices(self.GOOD)["declared_ancestry_ready"])
        rows = [("hidden", "chip1", "test"), ("other", "chip2", "test"),
                ("unused", "chip1", "test")]
        out = self.check_devices(rows)
        self.assertFalse(out["declared_ancestry_ready"])
        self.assertEqual(out["root_device_assignment_conflicts"], [])
        self.assertEqual(out["root_device_partition_violations"], [
            {"root_trace_id": "hidden", "device_id": "chip1", "device_split": "test",
             "out_of_device_split_witness_by_split": {"train": "derived1"}}])
        rows = [*self.GOOD[:2], ("unused", "chip1", "test")]
        self.assertFalse(self.check_devices(rows)["declared_ancestry_ready"])

    def test_registry_requires_exact_coverage_valid_keys_and_pin(self):
        out = self.check_devices([*self.GOOD[:2], ("mid", "chip1", "train")])
        self.assertEqual(out["root_device_missing_roots"], ["unused"])
        self.assertEqual(out["root_device_unexpected_roots"], ["mid"])
        self.assertFalse(out["declared_ancestry_ready"])
        for bad in [(*self.GOOD, self.GOOD[0]), [("hidden", "../device", "train")],
                    [("hidden", "chip1", "bad split")]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.check_devices(bad)
        raw, pin = manifest(self.HEADER, self.GOOD)
        for kw in (dict(device_raw=raw), dict(device_pin=pin),
                   dict(device_raw=raw, device_pin="0"*64)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                audit(*self.SETUP, **kw)

    def test_exact_owner_and_witness_oracle(self):
        from itertools import product
        roots = ("r", "s", "t")
        roles = [("train", "a"), ("test", "b")]
        for masks in product(range(1, 8), repeat=2):
            reach = {trace: {r for i, r in enumerate(roots) if mask & (1 << i)}
                     for (_, trace), mask in zip(roles, masks)}
            graph = [(r, "") for r in roots] + [(trace, r) for trace, rs in reach.items() for r in rs]
            for labels in product(product(("chip1", "chip2"), ("train", "test")), repeat=3):
                raw, pin = manifest(self.HEADER, [(r, *lab) for r, lab in zip(roots, labels)])
                out = audit(*args(roles, graph), device_raw=raw, device_pin=pin)
                conflicts = {d for d in ("chip1", "chip2")
                             if {s for dev, s in labels if dev == d} == {"train", "test"}}
                outside = {r: {s: n for s, n in roles if s != owner and r in reach[n]}
                           for r, (_, owner) in zip(roots, labels)}
                self.assertEqual({c["device_id"] for c in out["root_device_assignment_conflicts"]},
                                 conflicts)
                self.assertEqual({v["root_trace_id"]: v["out_of_device_split_witness_by_split"]
                                  for v in out["root_device_partition_violations"]},
                                 {r: w for r, w in outside.items() if w})
                self.assertEqual(out["declared_ancestry_ready"],
                                 not (conflicts or any(outside.values()) or reach["a"] & reach["b"]))

    def test_cli_pass_hold_and_invalid_pin(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as tmp:
            ps, pg, pd = [Path(tmp)/n for n in ("splits", "graph", "devices")]
            x, xp, y, yp = self.SETUP
            ps.write_bytes(x)
            pg.write_bytes(y)
            command = [sys.executable, str(script), "--splits", str(ps), "--splits-sha256", xp,
                       "--ancestry", str(pg), "--ancestry-sha256", yp, "--root-devices", str(pd)]
            for owner, status in (("train", 0), ("test", 1), ("test", 2)):
                rows = [*self.GOOD[:2], ("unused", "chip1", owner)]
                raw, pin = manifest(self.HEADER, rows)
                pd.write_bytes(raw)
                proc = subprocess.run([*command, "--root-devices-sha256", pin if status < 2 else "0"*64],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, status, proc.stderr)
                self.assertEqual(json.loads(proc.stdout)["declared_ancestry_ready"] if status < 2
                                 else proc.stdout, status == 0 if status < 2 else "")


class ScoredDeviceRosterTests(unittest.TestCase):
    HEADER = "split,device_id"
    PLAN = [("train", "chip1"), ("test", "chip2"), ("test", "chip3")]
    REGISTRY = [("hidden", "chip1", "train"), ("other", "chip2", "test"),
                ("unused", "chip3", "test")]

    def check_roster(self, plan=PLAN, registry=REGISTRY, setup=RootDeviceTests.SETUP):
        device_raw, device_pin = manifest(RootDeviceTests.HEADER, registry)
        scored_device_raw, scored_device_pin = manifest(self.HEADER, plan)
        return audit(*setup, device_raw=device_raw, device_pin=device_pin,
                     scored_device_raw=scored_device_raw, scored_device_pin=scored_device_pin)

    def test_dormant_replacement_and_repeated_acquisitions(self):
        dev, pin = manifest(RootDeviceTests.HEADER, self.REGISTRY)
        self.assertTrue(audit(*RootDeviceTests.SETUP, device_raw=dev, device_pin=pin)
                        ["declared_ancestry_ready"])
        lost = self.check_roster()
        self.assertTrue(lost["declared_root_device_partition_holds"])
        self.assertFalse(lost["declared_ancestry_ready"])
        self.assertEqual(lost["scored_device_roster_missing_by_split"], {"test": ["chip3"]})
        self.assertEqual(lost["observed_scored_devices_by_split"], {"test": 1, "train": 1})
        swapped = self.check_roster(registry=[self.REGISTRY[0], ("other", "chip4", "test"),
                                             self.REGISTRY[2]])
        self.assertTrue(swapped["declared_root_device_partition_holds"])
        self.assertEqual(swapped["scored_device_roster_missing_by_split"], {"test": ["chip2", "chip3"]})
        self.assertEqual(swapped["scored_device_roster_unexpected_witness_by_split"],
                         {"test": {"chip4": "eval"}})
        complete = args([("train", "hidden"), ("train", "z"), ("test", "other"), ("test", "unused")],
                        [("hidden", ""), ("z", ""), ("other", ""), ("unused", "")])
        got = self.check_roster(registry=[*self.REGISTRY, ("z", "chip1", "train")], setup=complete)
        self.assertEqual(got["observed_scored_devices_by_split"], {"test": 2, "train": 1})
        self.assertTrue(got["declared_ancestry_ready"])

    def test_missing_registry_of_scored_ancestor_cannot_certify_an_exact_roster(self):
        setup = args([("train", "hidden"), ("test", "other"), ("test", "u")],
                     [("hidden", ""), ("other", ""), ("u", "")])
        got = self.check_roster(plan=self.PLAN[:2], registry=self.REGISTRY[:2], setup=setup)
        self.assertEqual(got["scored_device_roster_missing_by_split"], {})
        self.assertEqual(got["scored_device_roster_unexpected_witness_by_split"], {})
        self.assertEqual(got["scored_device_roster_unresolved_roots"], ["u"])
        self.assertFalse(got["declared_scored_device_roster_matches"])
        self.assertFalse(got["declared_ancestry_ready"])

    def test_roster_validation_and_exact_role_set_matches(self):
        from itertools import product
        assignment = ("train", "test", "test", "cal")
        names = ("a", "b", "c", "d")
        registry = [(r, "device_" + r, role) for r, role in zip(names, assignment)]
        graph = [(r, "") for r in names]
        for observed, expected in product(range(1, 16), repeat=2):
            got = {(s, "device_"+r): r for i, (r, s) in enumerate(zip(names, assignment))
                   if observed & (1 << i)}
            want = {(s, "device_"+r) for i, (r, s) in enumerate(zip(names, assignment))
                    if expected & (1 << i)}
            if len({s for s, _ in got}) < 2 or len({s for s, _ in want}) < 2:
                continue
            out = self.check_roster(sorted(want), registry,
                                    args([(s, got[s, d]) for s, d in got], graph))
            missing = {(s, d) for s, devices in out["scored_device_roster_missing_by_split"].items()
                       for d in devices}
            unexpected = {(s, d): r for s, w in out["scored_device_roster_unexpected_witness_by_split"].items()
                          for d, r in w.items()}
            self.assertEqual(missing, want - got.keys())
            self.assertEqual(unexpected, {k: got[k] for k in got.keys()-want})
            self.assertEqual(out["declared_ancestry_ready"], want == got.keys())
        for invalid in (self.PLAN+[("cal","chip3")], [("train","chip1")],
                        [("train","chip1"),("test","../bad")]):
            with self.assertRaises(ValueError):
                self.check_roster(plan=invalid)

    def test_cli_distinguishes_pass_hold_and_tampered_roster(self):
        script = Path(__file__).resolve().parents[1]/"tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as tmp:
            ps, pg, pd, pr = [Path(tmp)/n for n in ("splits", "graph", "devices", "roster")]
            x, xp, y, yp = RootDeviceTests.SETUP
            ps.write_bytes(x)
            pg.write_bytes(y)
            dr, dp = manifest(RootDeviceTests.HEADER, self.REGISTRY)
            pd.write_bytes(dr)
            command = [sys.executable, str(script), "--splits", str(ps), "--splits-sha256", xp,
                       "--ancestry", str(pg), "--ancestry-sha256", yp,
                       "--root-devices", str(pd), "--root-devices-sha256", dp,
                       "--scored-devices", str(pr)]
            for plan, status in ((self.PLAN[:2], 0), (self.PLAN, 1), (self.PLAN, 2)):
                raw, pin = manifest(self.HEADER, plan)
                pr.write_bytes(raw)
                proc = subprocess.run([*command,"--scored-devices-sha256", pin if status < 2 else "0"*64],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, status, proc.stderr)
            raw,pin = manifest(self.HEADER, self.PLAN)
            with self.assertRaisesRegex(ValueError, "root device manifest"):
                audit(*RootDeviceTests.SETUP, scored_device_raw=raw, scored_device_pin=pin)
            with self.assertRaisesRegex(ValueError, "required together"):
                audit(*RootDeviceTests.SETUP, scored_device_raw=raw)


class ScoredTraceTargetTests(unittest.TestCase):
    GRAPH = [("a",""), ("b",""), ("c",""), ("a2",""),
             ("train1","c"), ("eval1","a"), ("eval1","a2"), ("eval2","b")]
    SPLITS = [("train","train1"), ("eval","eval1"), ("eval","eval2")]
    ROOTS = [("a","devA","eval"), ("a2","devA","eval"),
             ("b","devB","eval"), ("c","devC","train")]
    COHORT = [("eval","devA"), ("eval","devB"), ("train","devC")]
    TARGETS = [("train1","devC"), ("eval1","devA"), ("eval2","devB")]

    def check(self, graph=GRAPH, roots=ROOTS, targets=TARGETS):
        rr,rp = manifest("root_trace_id,device_id,device_split", roots)
        cr,cp = manifest("split,device_id", self.COHORT)
        tr,tp = manifest("trace_id,device_id", targets)
        return audit(*args(self.SPLITS, graph), device_raw=rr, device_pin=rp,
                     scored_device_raw=cr, scored_device_pin=cp,
                     scored_trace_device_raw=tr, scored_trace_device_pin=tp)

    def test_frozen_cohort_can_pass_while_one_scored_trace_uses_foreign_device(self):
        report = self.check()
        self.assertTrue(report["declared_ancestry_ready"])
        self.assertTrue(report["declared_scored_trace_device_attribution_holds"])
        report = self.check(graph=self.GRAPH + [("eval1","b")])
        self.assertTrue(report["declared_scored_device_roster_matches"])
        self.assertTrue(report["declared_root_device_partition_holds"])
        self.assertFalse(report["declared_ancestry_ready"])
        self.assertEqual(report["scored_trace_device_violations"],
                         [{"trace_id":"eval1", "split":"eval", "target_device":"devA",
                           "foreign_root_witness":"b", "foreign_device":"devB",
                           "unresolved_root_witness":None}])

    def test_missing_foreign_and_unresolved_are_distinct_failures(self):
        report = self.check(roots=self.ROOTS[1:],
                            targets=[("train1","devC"), ("eval1","devB"), ("new","devB")])
        self.assertEqual(report["scored_trace_device_missing_traces"], ["eval2"])
        self.assertEqual(report["scored_trace_device_unexpected_traces"], ["new"])
        self.assertFalse(report["declared_scored_trace_device_attribution_holds"])
        row = report["scored_trace_device_violations"][0]
        self.assertEqual((row["foreign_root_witness"], row["unresolved_root_witness"]), ("a2","a"))

    def test_pin_namespace_and_duplicate_validation(self):
        rr,rp = manifest("root_trace_id,device_id,device_split", self.ROOTS)
        tr,tp = manifest("trace_id,device_id", self.TARGETS)
        base = args(self.SPLITS, self.GRAPH)
        with self.assertRaisesRegex(ValueError, "required together"):
            audit(*base, scored_trace_device_raw=tr)
        with self.assertRaisesRegex(ValueError, "requires an independently pinned root device"):
            audit(*base, scored_trace_device_raw=tr, scored_trace_device_pin=tp)
        with self.assertRaisesRegex(ValueError, "does not match external pin"):
            audit(*base, device_raw=rr, device_pin=rp,
                  scored_trace_device_raw=tr, scored_trace_device_pin="0"*64)
        with self.assertRaisesRegex(ValueError, "repeated trace"):
            self.check(targets=self.TARGETS+[self.TARGETS[1]])

    def test_bitmap_witnesses_agree_with_independent_small_dag_oracle(self):
        from itertools import combinations, product
        root_ids = ["a","a2","b"]
        supports = [p for k in range(1,4) for p in combinations(root_ids, k)]
        stable = [r for r in self.GRAPH if r[0] not in ("eval1","eval2")]
        for e1,e2,target1,target2,missing in product(supports,supports,
                                                    ("devA","devB"), ("devA","devB"),
                                                    (None,*root_ids)):
            graph = stable + [("eval1",r) for r in e1] + [("eval2",r) for r in e2]
            registry = [row for row in self.ROOTS if row[0] != missing]
            ownership = {r:d for r,d,_ in registry}
            out = self.check(graph,registry,[("train1","devC"),("eval1",target1),("eval2",target2)])
            oracle = {}
            for label,parents,target in (("eval1",e1,target1),("eval2",e2,target2)):
                foreign = min((r for r in parents if r in ownership and ownership[r]!=target),
                              default=None)
                absent = min((r for r in parents if r not in ownership),default=None)
                if foreign or absent:
                    oracle[label] = (foreign, absent)
            got = {r["trace_id"]:(r["foreign_root_witness"],r["unresolved_root_witness"])
                   for r in out["scored_trace_device_violations"]}
            self.assertEqual(got, oracle)
            self.assertEqual(out["declared_scored_trace_device_attribution_holds"], not oracle)


class ScoredTraceRootTests(unittest.TestCase):
    HEADER = "trace_id,root_trace_id"
    SPLITS = [("train", "train1"), ("eval", "eval1")]
    GRAPH = [("a", ""), ("b", ""), ("c", ""), ("d", ""),
             ("x", "a"), ("y", "b"), ("train1", "d"), ("eval1", "x"), ("eval1", "y")]
    PLAN = [("train1", "d"), ("eval1", "a"), ("eval1", "b")]

    def check(self, graph=GRAPH, plan=PLAN, **kwargs):
        raw, pin = manifest(self.HEADER, plan)
        return audit(*args(self.SPLITS, graph), scored_trace_root_raw=raw,
                     scored_trace_root_pin=pin, **kwargs)

    def test_same_device_substitution_passes_attribution_but_not_frozen_roots(self):
        graph = [("y", "c") if r == ("y", "b") else r for r in self.GRAPH]
        dr, dp = manifest("root_trace_id,device_id,device_split",
                          [("a", "one", "eval"), ("b", "one", "eval"),
                           ("c", "one", "eval"), ("d", "two", "train")])
        tr, tp = manifest("trace_id,device_id", [("eval1", "one"), ("train1", "two")])
        kw = dict(device_raw=dr, device_pin=dp, scored_trace_device_raw=tr, scored_trace_device_pin=tp)
        self.assertTrue(audit(*args(self.SPLITS, graph), **kw)["declared_ancestry_ready"])
        self.assertTrue(self.check(**kw)["declared_ancestry_ready"])
        got = self.check(graph=graph, **kw)
        self.assertTrue(got["declared_scored_trace_device_attribution_holds"])
        self.assertTrue(got["declared_ancestry_disjoint"])
        self.assertFalse(got["declared_ancestry_ready"])
        self.assertEqual(got["scored_trace_root_violations"], [
            {"trace_id": "eval1", "split": "eval", "missing_root_count": 1,
             "first_missing_root": "b", "unexpected_root_count": 1, "first_unexpected_root": "c"}])

    def test_plan_membership_diagnostics_and_lexical_witnesses(self):
        from itertools import combinations, product
        roots = ("a", "b", "c")
        subsets = [v for n in range(1, 4) for v in combinations(roots, n)]
        stable = [r for r in self.GRAPH if r[0] not in ("x", "y", "eval1")]
        for want, have in product(subsets, subsets):
            # Fan-out and reconvergence does not double-count a reachable root.
            graph = stable + [("x", r) for r in have] + [("y", have[0]),
                        ("eval1", "y"), ("eval1", "x")]
            plan = [("train1", "d")] + [("eval1", r) for r in want]
            out = self.check(graph[::-1], plan[::-1])
            missing, unexpected = set(want) - set(have), set(have) - set(want)
            self.assertEqual(out["declared_ancestry_ready"], not (missing or unexpected))
            if missing or unexpected:
                row = out["scored_trace_root_violations"][0]
                self.assertEqual((row["missing_root_count"], row["first_missing_root"],
                                  row["unexpected_root_count"], row["first_unexpected_root"]),
                                 (len(missing), min(missing, default=None),
                                  len(unexpected), min(unexpected, default=None)))
        report = self.check(plan=[("new", "b"), ("eval1", "x"), ("eval1", "z")])
        self.assertEqual(report["scored_trace_root_missing_traces"], ["train1"])
        self.assertEqual(report["scored_trace_root_unexpected_traces"], ["new"])
        self.assertEqual(report["scored_trace_root_violations"][0]["missing_root_count"], 2)
        self.assertEqual(report["scored_trace_root_violations"][0]["first_missing_root"], "x")

    def test_cli_roster_pin_status_and_legacy(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as directory:
            sp, gp, rp = (Path(directory) / n for n in ("s.csv", "g.csv", "r.csv"))
            sr, ss, gr, gs = args(self.SPLITS, self.GRAPH)
            sp.write_bytes(sr)
            gp.write_bytes(gr)
            cmd = [sys.executable, str(script), "--splits", str(sp), "--splits-sha256", ss,
                   "--ancestry", str(gp), "--ancestry-sha256", gs]
            old = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(old.returncode, 0)
            self.assertNotIn("declared_ancestry_ready", json.loads(old.stdout))
            for plan, code, stale in ((self.PLAN, 0, False), (self.PLAN[:-1], 1, False),
                                      (self.PLAN, 2, True), (self.PLAN+[self.PLAN[0]], 2, False)):
                raw, pin = manifest(self.HEADER, plan)
                rp.write_bytes(raw)
                got = subprocess.run([*cmd, "--scored-trace-roots", str(rp),
                                      "--scored-trace-roots-sha256", "0"*64 if stale else pin],
                                     capture_output=True, text=True)
                self.assertEqual(got.returncode, code, got.stderr)
            with self.assertRaisesRegex(ValueError, "required together"):
                audit(*args(self.SPLITS, self.GRAPH), scored_trace_root_raw=raw)


class ForbiddenDependenciesTests(unittest.TestCase):
    HEADER = "scored_trace_id,forbidden_ancestor_trace_id"
    SPLITS = [("train", "fit"), ("eval", "probe")]
    GRAPH = [("train0", ""), ("eval0", ""), ("probe", "eval0"), ("refinement", "train0"),
             ("a", "refinement"), ("b", "refinement"), ("fit", "a"), ("fit", "b")]

    def check(self, pairs, graph=GRAPH, **kwargs):
        raw, pin = manifest(self.HEADER, pairs)
        return audit(*args(self.SPLITS, graph), forbidden_raw=raw, forbidden_pin=pin, **kwargs)

    def test_transitive_refinement_wrong_despite_exact_raw_roots(self):
        rr, rp = manifest("trace_id,root_trace_id", [("fit", "train0"), ("probe", "eval0")])
        opts = dict(scored_trace_root_raw=rr, scored_trace_root_pin=rp)
        self.assertTrue(audit(*args(self.SPLITS, self.GRAPH), **opts)["declared_ancestry_ready"])
        out = self.check([("fit", "refinement")], graph=self.GRAPH[::-1], **opts)
        self.assertTrue(out["declared_scored_trace_root_membership_holds"])
        self.assertFalse(out["declared_ancestry_ready"])
        self.assertEqual(out["forbidden_dependency_violations"], [
            {"scored_trace_id": "fit", "split": "train", "forbidden_ancestor_trace_id": "refinement",
             "shortest_witness_path": ["fit", "a", "refinement"]}])
        short = self.check([("fit", "refinement")], graph=self.GRAPH+[("fit", "refinement")])
        self.assertEqual(short["forbidden_dependency_violations"][0]["shortest_witness_path"],
                         ["fit", "refinement"])
        clean = self.check([("probe", "refinement"), ("fit", "probe")])
        self.assertTrue(clean["declared_ancestry_ready"])

    def test_unresolved_or_invalid_policy_is_not_ready(self):
        out = self.check([("a", "refinement"), ("fit", "unknown")])
        self.assertFalse(out["declared_ancestry_ready"])
        self.assertEqual(out["forbidden_dependency_violations"], [])
        self.assertEqual([(row["scored_trace_missing"], row["forbidden_ancestor_missing"])
                          for row in out["forbidden_dependency_unresolved_pairs"]],
                         [(True, False), (False, True)])
        for pairs in ([], [("fit", "fit")], [("fit", "../bad")], [("fit", "a")]*2):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                self.check(pairs)
        raw, pin = manifest(self.HEADER, [("fit", "refinement")])
        with self.assertRaisesRegex(ValueError, "required together"):
            audit(*args(self.SPLITS, self.GRAPH), forbidden_raw=raw)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit(*args(self.SPLITS, self.GRAPH), forbidden_raw=raw+b"\n", forbidden_pin=pin)

    def test_exhaustive_small_dag_against_all_path_oracle(self):
        from itertools import combinations, product
        nodes = ("train0", "ref", "a", "fit")
        edges = [(q, p) for p, q in combinations(nodes, 2)]
        for mask in product((0, 1), repeat=len(edges)):
            parents = {q: [p for on, (node, p) in zip(mask, edges) if on and node == q]
                       for q in nodes}
            graph = [("probe", "")] + [(q, p) for q in nodes for p in parents[q] or [""]]

            def paths(node, target):
                if node == target:
                    return [[node]]
                return [[node] + tail for p in parents[node] for tail in paths(p, target)]

            out = self.check([("fit", t) for t in nodes[:-1]], graph)
            expected = {t: min(paths("fit", t), key=lambda v: (len(v), v))
                        for t in nodes[:-1] if paths("fit", t)}
            got = {v["forbidden_ancestor_trace_id"]: v["shortest_witness_path"]
                   for v in out["forbidden_dependency_violations"]}
            self.assertEqual(got, expected)
            self.assertEqual(out["declared_ancestry_ready"], not expected)

    def test_cli_enforces_and_preserves_report_mode(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as directory:
            sp, gp, p = (Path(directory) / n for n in ("s", "g", "forbidden"))
            sr, ss, gr, gs = args(self.SPLITS, self.GRAPH)
            sp.write_bytes(sr)
            gp.write_bytes(gr)
            cmd = [sys.executable, str(script), "--splits", str(sp), "--splits-sha256", ss,
                   "--ancestry", str(gp), "--ancestry-sha256", gs]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            for forbidden, code, stale in (("probe", 0, False), ("refinement", 1, False),
                                           ("unknown", 1, False), ("probe", 2, True)):
                raw, pin = manifest(self.HEADER, [("fit", forbidden)])
                p.write_bytes(raw)
                out = subprocess.run([*cmd, "--forbidden-dependencies", str(p),
                                      "--forbidden-dependencies-sha256", "0"*64 if stale else pin],
                                     capture_output=True, text=True)
                self.assertEqual(out.returncode, code, out.stderr)


class RequiredDependenciesTests(unittest.TestCase):
    HEADER = "scored_trace_id,required_ancestor_trace_id"
    SPLITS = [("train", "fit"), ("eval", "probe")]
    GRAPH = [("train0", ""), ("eval0", ""), ("probe", "eval0"),
             ("sealed", "train0"), ("shim", "sealed"),
             ("other", "train0"), ("fit", "shim")]

    def check(self, pairs, graph=GRAPH, **kw):
        raw, pin = manifest(self.HEADER, pairs)
        return audit(*args(self.SPLITS, graph), required_raw=raw, required_pin=pin, **kw)

    def test_frozen_calibration_cannot_be_bypassed_despite_exact_raw_roots(self):
        raw, pin = manifest("trace_id,root_trace_id", [("fit", "train0"), ("probe", "eval0")])
        fr, fp = manifest("scored_trace_id,forbidden_ancestor_trace_id", [("fit", "other")])
        prior = dict(scored_trace_root_raw=raw, scored_trace_root_pin=pin,
                     forbidden_raw=fr, forbidden_pin=fp)
        pairs = [("fit", "sealed")]
        self.assertTrue(self.check(pairs, graph=self.GRAPH[::-1], **prior)["declared_ancestry_ready"])
        bypass = self.GRAPH[:-1] + [("fit", "train0")]
        self.assertTrue(audit(*args(self.SPLITS, bypass), **prior)["declared_ancestry_ready"])
        out = self.check(pairs, bypass, **prior)
        self.assertFalse(out["declared_ancestry_ready"])
        self.assertEqual(out["required_dependency_violations"],
                         [{"scored_trace_id": "fit", "split": "train",
                           "required_ancestor_trace_id": "sealed"}])
        self.assertEqual(out["required_dependency_unresolved_pairs"], [])
        self.assertTrue(self.check(pairs, self.GRAPH + [("fit", "train0")],
                                   **prior)["declared_ancestry_ready"])
        self.assertFalse(self.check(pairs, self.GRAPH + [("fit", "other")],
                                    **prior)["declared_ancestry_ready"])

    def test_unresolved_roles_and_malformed_or_unpinned_inputs(self):
        out = self.check([("fit", "train0"), ("fit", "missing"), ("shim", "sealed")])
        self.assertFalse(out["declared_ancestry_ready"])
        self.assertEqual(out["required_dependency_violations"], [])
        self.assertEqual([(r["scored_trace_missing"], r["required_ancestor_missing"],
                           r["required_ancestor_is_root"])
                          for r in out["required_dependency_unresolved_pairs"]],
                         [(False, True, False), (False, False, True), (True, False, False)])
        for pairs in ([], [("fit", "fit")], [("fit", "../bad")], [("fit", "sealed")]*2):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                self.check(pairs)
        raw, pin = manifest(self.HEADER, [("fit", "sealed")])
        with self.assertRaisesRegex(ValueError, "required together"):
            audit(*args(self.SPLITS, self.GRAPH), required_raw=raw)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            audit(*args(self.SPLITS, self.GRAPH), required_raw=raw+b"\n", required_pin=pin)

    def test_small_dag_requires_strict_reachable_nonroot(self):
        from itertools import combinations, product
        nodes = ("train0", "sealed", "shim", "fit")
        edges = [(q, p) for p, q in combinations(nodes, 2)]
        for mask in product((0, 1), repeat=len(edges)):
            parents = {q: [p for on, (node, p) in zip(mask, edges) if on and node == q]
                       for q in nodes}
            graph = [("probe", "")] + [(q, p) for q in nodes for p in parents[q] or [""]]

            def reaches(node, target):
                return any(p == target or reaches(p, target) for p in parents[node])

            candidates = ("sealed", "shim")
            out = self.check([("fit", t) for t in candidates], graph)
            unresolved = {t for t in candidates if not parents[t]}
            violations = {t for t in candidates if parents[t] and not reaches("fit", t)}
            self.assertEqual({v["required_ancestor_trace_id"]
                              for v in out["required_dependency_unresolved_pairs"]}, unresolved)
            self.assertEqual({v["required_ancestor_trace_id"]
                              for v in out["required_dependency_violations"]}, violations)
            self.assertEqual(out["declared_ancestry_ready"], not (unresolved or violations))

    def test_cli_option_rejects_disconnected_and_preserves_legacy(self):
        script = Path(__file__).resolve().parents[1] / "tools/audit_trace_split_ancestry.py"
        with TemporaryDirectory() as directory:
            sp, gp, rp = (Path(directory) / n for n in ("splits", "ancestry", "required"))
            sr, ss, gr, gs = args(self.SPLITS, self.GRAPH)
            sp.write_bytes(sr)
            gp.write_bytes(gr)
            cmd = [sys.executable, str(script), "--splits", str(sp), "--splits-sha256", ss,
                   "--ancestry", str(gp), "--ancestry-sha256", gs]
            old = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(old.returncode, 0)
            self.assertNotIn("declared_required_dependencies_present", json.loads(old.stdout))
            for target, code, stale in (("sealed", 0, False), ("other", 1, False),
                                        ("sealed", 2, True)):
                raw, pin = manifest(self.HEADER, [("fit", target)])
                rp.write_bytes(raw)
                out = subprocess.run([*cmd, "--required-dependencies", str(rp),
                                      "--required-dependencies-sha256", "0"*64 if stale else pin],
                                     capture_output=True, text=True)
                self.assertEqual(out.returncode, code, out.stderr)


class MandatoryRouteTests(unittest.TestCase):
    HEADER = "scored_trace_id,mandatory_ancestor_trace_id,root_trace_id"
    SPLITS = [("train", "fit"), ("test", "held")]
    BASE = [("raw", ""), ("aux", ""), ("held", ""), ("cal", "raw"),
            ("fit", "cal"), ("fit", "aux")]

    def run_route(self, graph, triples):
        manifest_raw, pin = manifest(self.HEADER, triples)
        return audit(*args(self.SPLITS, graph), route_raw=manifest_raw, route_pin=pin)

    def test_required_membership_does_not_disallow_bypass(self):
        graph = self.BASE + [("fit", "raw")]
        required, rp = manifest("scored_trace_id,required_ancestor_trace_id", [("fit", "cal")])
        roots, roots_pin = manifest("trace_id,root_trace_id",
                                    [("fit", "raw"), ("fit", "aux"), ("held", "held")])
        route, route_pin = manifest(self.HEADER, [("fit", "cal", "raw")])
        legacy = audit(*args(self.SPLITS, graph), required_raw=required, required_pin=rp,
                       scored_trace_root_raw=roots, scored_trace_root_pin=roots_pin)
        self.assertTrue(legacy["declared_ancestry_ready"])
        fixed = audit(*args(self.SPLITS, graph), required_raw=required, required_pin=rp,
                      scored_trace_root_raw=roots, scored_trace_root_pin=roots_pin,
                      route_raw=route, route_pin=route_pin)
        self.assertFalse(fixed["declared_ancestry_ready"])
        self.assertEqual(fixed["mandatory_route_violations"], [{
            "scored_trace_id": "fit", "mandatory_ancestor_trace_id": "cal",
            "root_trace_id": "raw", "split": "train",
            "shortest_bypass_first_hop": "raw", "shortest_bypass_edges": 1,
        }])
        self.assertTrue(self.run_route(self.BASE, [("fit", "cal", "raw")])["declared_ancestry_ready"])

    def test_missing_disconnected_roles_and_no_vacuous_pass(self):
        graph = self.BASE + [("isolated", "held"), ("dormant", "raw")]
        got = self.run_route(graph, [("fit", "missing", "raw"), ("fit", "cal", "held"),
                                     ("fit", "aux", "raw"), ("fit", "cal", "dormant"),
                                     ("dormant", "cal", "raw")])
        self.assertFalse(got["declared_ancestry_ready"])
        self.assertEqual([x["defects"] for x in got["mandatory_route_unresolved_triples"]],
                         [["NOT_SCORED"], ["NOT_DECLARED_INTERMEDIATE"],
                          ["NOT_DECLARED_RAW_ROOT"], ["RAW_ROOT_NOT_REACHED"],
                          ["NOT_DECLARED_INTERMEDIATE"]])
        other = self.run_route(graph, [("fit", "isolated", "raw")])
        self.assertEqual(other["mandatory_route_violations"][0]["shortest_bypass_first_hop"], "cal")

    def test_independent_path_oracle(self):
        from itertools import combinations, product
        model = ("raw", "cal", "a", "b", "fit")
        edges = tuple((child, par) for par, child in combinations(model, 2))
        for choices in product((False, True), repeat=len(edges)):
            parents = {node: [] for node in model}
            for (child, par), include in zip(edges, choices):
                if include:
                    parents[child].append(par)
            graph = [("held", "")] + [(n, p) for n in model for p in parents[n] or [""]]

            def descend(n):
                if not parents[n]:
                    return [(n,)]
                return [(n, *suffix) for p in parents[n] for suffix in descend(p)]

            matching = [path for path in descend("fit") if path[-1] == "raw"]
            avoid = [path for path in matching if "cal" not in path]
            got = self.run_route(graph, [("fit", "cal", "raw")])
            self.assertEqual(got["declared_ancestry_ready"],
                             bool(parents["cal"] and matching and not avoid))
            if avoid and parents["cal"]:
                witness = min(avoid, key=lambda p: (len(p), p))
                self.assertEqual(got["mandatory_route_violations"][0]["shortest_bypass_first_hop"],
                                 witness[1])
                self.assertEqual(got["mandatory_route_violations"][0]["shortest_bypass_edges"],
                                 len(witness) - 1)

    def test_near_cap_chain_needs_no_repeated_bypass_search(self):
        from unittest.mock import patch

        nodes = ["raw", *(f"v{i:04d}" for i in range(2045)), "fit"]
        graph = [("held", ""), ("raw", ""), *zip(nodes[1:], nodes)]
        triples = [("fit", via, "raw") for via in nodes[1:-1]]
        with patch("tools.audit_trace_split_ancestry._mandatory_bypass_witnesses",
                   side_effect=AssertionError("a passing policy needs no witness BFS")):
            self.assertTrue(self.run_route(graph, triples)["declared_ancestry_ready"])

        # A bypass near the score skips only its first declared intermediate;
        # the other 2,044 groups still pass the same root-specific test.
        graph.append(("fit", nodes[-3]))
        out = self.run_route(graph, triples)
        self.assertEqual(out["mandatory_route_violations"], [{
            "scored_trace_id": "fit", "mandatory_ancestor_trace_id": nodes[-2],
            "root_trace_id": "raw", "split": "train",
            "shortest_bypass_first_hop": nodes[-3], "shortest_bypass_edges": 2045,
        }])

    def test_invalid_manifest_and_cli_status(self):
        cfg = args(self.SPLITS, self.BASE)
        for triples in ([], [("fit", "cal", "raw")] * 2, [("fit", "fit", "raw")],
                        [("fit", "../bad", "raw")], [("fit", "cal", "cal")]):
            with self.assertRaisesRegex(ValueError, "mandatory route"):
                self.run_route(self.BASE, triples)
        with self.assertRaisesRegex(ValueError, "required together"):
            audit(*cfg, route_raw=b"x")
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            cmd = [sys.executable, str(root / "tools/audit_trace_split_ancestry.py")]
            for i, label in enumerate(("splits", "ancestry")):
                pp = dest / label
                pp.write_bytes(cfg[2*i])
                cmd.extend(["--"+label, str(pp), "--"+label+"-sha256", cfg[2*i+1]])
            path = dest / "route"
            for target, code, stale in (("raw", 0, False), ("aux", 1, False), ("raw", 2, True)):
                raw, pin = manifest(self.HEADER, [("fit", "cal", target)])
                path.write_bytes(raw)
                out = subprocess.run([*cmd, "--mandatory-routes", str(path),
                                      "--mandatory-routes-sha256", "0"*64 if stale else pin],
                                     capture_output=True, text=True)
                self.assertEqual(out.returncode, code, out.stderr)
