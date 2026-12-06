import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import audit_trace_split_provenance as provenance


def digest(data):
    return hashlib.sha256(data).hexdigest()


def raw(header, rows):
    return (header + "\n" + "".join(",".join(row) + "\n" for row in rows)).encode()


def manifests(rows, reverse=False):
    dr = raw("split,trace_id,trace_sha256", [row[:3] for row in rows])
    dd = [(s, t, n, d) for s, t, _, n, d in rows]
    dv = raw("split,trace_id,device_namespace,device_id", dd[::-1] if reverse else dd)
    return dr, digest(dr), dv, digest(dv)


class ProvenanceAuditTests(unittest.TestCase):
    def setUp(self):
        self.h1 = digest(b"a")
        self.h2 = digest(b"b")
        self.base = [("train", "a.csv", self.h1, "lot1", "device1"),
                     ("test", "b.csv", self.h2, "lot2", "device1")]

    def test_match_is_by_trace_and_split_not_row_order(self):
        answer = provenance.audit(*manifests(self.base, reverse=True))
        self.assertTrue(answer["no_declared_conflicts"])
        self.assertEqual(answer["matched_trace_rows_by_split"], {"test": 1, "train": 1})
        self.assertIn("NOT_VERIFIED", answer["scope"])

    def test_roster_and_each_independent_hash_must_match(self):
        dr, hd, dv, hv = manifests(self.base)
        for args in [(dr, "0"*64, dv, hv), (dr, hd, dv, "0"*64)]:
            with self.assertRaisesRegex(ValueError, "external pin"):
                provenance.audit(*args)
        for changed in [dv.replace(b"b.csv", b"c.csv"),
                        dv.replace(b"test,b.csv", b"validation,b.csv")]:
            with self.assertRaisesRegex(ValueError, "1 digest-only and 1 device-only"):
                provenance.audit(dr, hd, changed, digest(changed))

    def test_expected_roster_detects_joint_omission_and_split_relabel(self):
        roster = raw("split,trace_id", [("train", "a.csv"), ("test", "b.csv"),
                                       ("test", "omitted.csv")])
        self.assertTrue(provenance.audit(*manifests(self.base))["no_declared_conflicts"])
        out = provenance.audit(*manifests(self.base), roster_raw=roster, roster_pin=digest(roster))
        self.assertFalse(out["no_declared_conflicts"])
        self.assertFalse(out["expected_roster_complete"])
        self.assertEqual(out["expected_trace_count"], 3)
        self.assertEqual(out["missing_expected_trace_rows"], [{"split": "test", "trace_id": "omitted.csv"}])
        self.assertEqual(out["unexpected_trace_rows"], [])
        roster = raw("split,trace_id", [("validation", "a.csv"), ("test", "b.csv")])
        out = provenance.audit(*manifests(self.base), roster_raw=roster, roster_pin=digest(roster))
        self.assertFalse(out["expected_roster_complete"])
        self.assertEqual(out["missing_expected_trace_rows"], [{"split": "validation", "trace_id": "a.csv"}])
        self.assertEqual(out["unexpected_trace_rows"], [{"split": "train", "trace_id": "a.csv"}])

    def test_expected_roster_requires_valid_independent_pin_and_unique_assignment(self):
        roster = raw("split,trace_id", [("test", "b.csv"), ("train", "a.csv")])
        args = manifests(self.base, reverse=True)
        answer = provenance.audit(*args, roster_raw=roster, roster_pin=digest(roster))
        self.assertTrue(answer["expected_roster_complete"])
        self.assertTrue(answer["no_declared_conflicts"])
        self.assertEqual(answer["missing_expected_trace_rows"], [])
        for kwargs in ({"roster_raw": roster}, {"roster_pin": digest(roster)},
                       {"roster_raw": roster, "roster_pin": "0" * 64}):
            with self.assertRaises(ValueError):
                provenance.audit(*args, **kwargs)
        duplicate = roster + b"validation,a.csv\n"
        with self.assertRaisesRegex(ValueError, "assigned more than once"):
            provenance.audit(*args, roster_raw=duplicate, roster_pin=digest(duplicate))

    def test_cli_expected_roster_incomplete_is_valid_negative_report(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / f"{n}.csv" for n in ("digests", "devices", "roster")]
            dr, dh, dv, vh = manifests(self.base)
            roster = raw("split,trace_id", [("test", "b.csv"), ("train", "a.csv"),
                                           ("test", "omitted.csv")])
            for p, data in zip(paths, [dr, dv, roster]):
                p.write_bytes(data)
            cmd = [sys.executable, str(Path(provenance.__file__)), "--digests", str(paths[0]),
                   "--digests-sha256", dh, "--devices", str(paths[1]), "--devices-sha256", vh,
                   "--expected-roster", str(paths[2]), "--expected-roster-sha256", digest(roster)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse(json.loads(result.stdout)["expected_roster_complete"])
            for bad in (cmd[:-2], [*cmd[:-1], "0" * 64]):
                result = subprocess.run(bad, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")

    def test_bound_plan_detects_digest_and_namespaced_device_drift(self):
        header = "split,trace_id,trace_sha256,device_namespace,device_id"
        frozen = raw(header, self.base[::-1])
        roster = raw("split,trace_id", [row[:2] for row in self.base])
        a, b = self.base
        for changed_digest, changed_namespace, changed_id in itertools.product((False, True), repeat=3):
            changed = (b[0], b[1], digest(b"c") if changed_digest else b[2],
                       "lot3" if changed_namespace else b[3],
                       "device3" if changed_id else b[4])
            args = manifests([a, changed], reverse=True)
            legacy = provenance.audit(*args, roster_raw=roster, roster_pin=digest(roster))
            self.assertTrue(legacy["no_declared_conflicts"])
            self.assertNotIn("expected_roster_bindings_match", legacy)
            result = provenance.audit(*args, roster_raw=frozen, roster_pin=digest(frozen),
                                      bind_roster=True)
            self.assertTrue(result["expected_roster_complete"])
            device_drift = changed_namespace or changed_id
            ok = not (changed_digest or device_drift)
            self.assertEqual(result["expected_roster_bindings_match"], ok)
            self.assertEqual(result["no_declared_conflicts"], ok)
            self.assertEqual(result["expected_roster_binding_mismatches"], [] if ok else [
                {"split": "test", "trace_id": "b.csv", "trace_sha256_mismatch": changed_digest,
                 "device_key_mismatch": device_drift},
            ])

    def test_bound_roster_requires_full_pinned_rows_and_counts_missing(self):
        header = "split,trace_id,trace_sha256,device_namespace,device_id"
        a, b = self.base
        args = manifests(self.base)
        frozen = raw(header, self.base)
        with self.assertRaisesRegex(ValueError, "requires an independently pinned"):
            provenance.audit(*args, bind_roster=True)
        with self.assertRaisesRegex(ValueError, "does not match external pin"):
            provenance.audit(*args, roster_raw=frozen, roster_pin="0" * 64, bind_roster=True)
        for plan in (raw("split,trace_id", [a[:2], b[:2]]),
                     raw(header, [a, (*b[:2], "NOT_SHA", *b[3:])]),
                     raw(header, [a, (*b[:3], "", b[4])]),
                     raw(header, [a, b, ("validation", *a[1:])])):
            with self.assertRaises(ValueError):
                provenance.audit(*args, roster_raw=plan, roster_pin=digest(plan), bind_roster=True)
        missing = raw(header, [a, b, ("test", "other.csv", digest(b"c"), "lot3", "device2")])
        answer = provenance.audit(*args, roster_raw=missing, roster_pin=digest(missing),
                                  bind_roster=True)
        self.assertFalse(answer["expected_roster_complete"])
        self.assertFalse(answer["expected_roster_bindings_match"])
        self.assertFalse(answer["no_declared_conflicts"])
        self.assertEqual(answer["expected_roster_binding_mismatches"], [])

    def test_script_bound_plan_positive_negative_and_bad_pin(self):
        script = Path(provenance.__file__).resolve()
        header = "split,trace_id,trace_sha256,device_namespace,device_id"
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / f"{n}.csv" for n in ("digests", "devices", "roster")]
            dr, dh, dv, vh = manifests(self.base)
            paths[0].write_bytes(dr)
            paths[1].write_bytes(dv)
            cmd = [sys.executable, str(script), "--digests", str(paths[0]),
                   "--digests-sha256", dh, "--devices", str(paths[1]), "--devices-sha256", vh,
                   "--bind-expected-roster", "--expected-roster", str(paths[2]),
                   "--expected-roster-sha256"]
            for namespace, status in [("lot2", 0), ("lot3", 1), ("lot4", 2)]:
                b = self.base[1]
                frozen = raw(header, [self.base[0], (*b[:3], namespace, b[4])])
                paths[2].write_bytes(frozen)
                got = subprocess.run([*cmd, digest(frozen) if status != 2 else "0"*64],
                                     capture_output=True, text=True)
                self.assertEqual(got.returncode, status, got.stderr)
                if status == 2:
                    self.assertEqual(got.stdout, "")
                else:
                    self.assertEqual(json.loads(got.stdout)["expected_roster_bindings_match"], status == 0)

    def test_rejects_conflicting_attributes_for_same_logical_trace(self):
        row = ("validation", "a.csv", self.h1, "lot2", "device1")
        with self.assertRaisesRegex(ValueError, "different device keys"):
            provenance.audit(*manifests(self.base + [row]))
        row = ("validation", "a.csv", self.h2, "lot1", "device1")
        with self.assertRaisesRegex(ValueError, "different trace digests"):
            provenance.audit(*manifests(self.base + [row]))

    def test_reports_same_digest_under_different_devices_within_one_split(self):
        rows = self.base + [("train", "copy.csv", self.h1, "lot2", "device2")]
        response = provenance.audit(*manifests(rows))
        self.assertFalse(response["no_declared_conflicts"])
        self.assertEqual(response["cross_split_digest_group_count"], 0)
        self.assertEqual(response["cross_split_device_key_count"], 0)
        self.assertEqual(response["digest_groups_with_multiple_declared_device_keys"], [{
            "trace_sha256": self.h1, "different_device_keys_cross_splits": False,
            "declared_devices": [
                {"device_namespace": "lot1", "device_id": "device1",
                 "trace_ids_by_split": {"train": ["a.csv"]}},
                {"device_namespace": "lot2", "device_id": "device2",
                 "trace_ids_by_split": {"train": ["copy.csv"]}},
            ],
        }])

    def test_pairwise_oracle_on_all_small_assignments(self):
        splits = ["train", "train", "test", "test"]
        hashes = [self.h1, self.h2]
        devices = [("lot1", "d"), ("lot2", "d"), ("lot2", "e")]
        assignments = list(itertools.product(hashes, devices))
        for chosen in itertools.product(assignments, repeat=len(splits)):
            rows = [(s, f"trace{i}", h, *key) for i, (s, (h, key))
                    in enumerate(zip(splits, chosen))]
            groups, cross_digest, cross_device, mixed_cross = set(), set(), set(), set()
            for a, b in itertools.combinations(rows, 2):
                if a[2] == b[2] and a[3:] != b[3:]:
                    groups.add(a[2])
                    if a[0] != b[0]:
                        mixed_cross.add(a[2])
                if a[0] != b[0]:
                    if a[2] == b[2]:
                        cross_digest.add(a[2])
                    if a[3:] == b[3:]:
                        cross_device.add(a[3:])
            out = provenance.audit(*manifests(rows, reverse=True))
            self.assertEqual(out["cross_split_digest_group_count"], len(cross_digest))
            self.assertEqual(out["cross_split_device_key_count"], len(cross_device))
            self.assertEqual(out["cross_split_digest_groups_with_different_device_keys"],
                             len(mixed_cross))
            self.assertEqual({g["trace_sha256"] for g in
                              out["digest_groups_with_multiple_declared_device_keys"]}, groups)
            self.assertEqual(out["no_declared_conflicts"],
                             not (groups or cross_digest or cross_device))

    def test_script_status_and_machine_readable_report(self):
        script = Path(provenance.__file__).resolve()
        with tempfile.TemporaryDirectory() as d:
            dr_path, dv_path = Path(d) / "dig.csv", Path(d) / "dev.csv"
            for rows, pin_bad, status in [(self.base, False, 0),
                                          (self.base + [("train", "c.csv", self.h2, "lot1", "d")],
                                           False, 1),
                                          (self.base, True, 2)]:
                dr, hd, dv, hv = manifests(rows, reverse=True)
                dr_path.write_bytes(dr)
                dv_path.write_bytes(dv)
                got = subprocess.run([sys.executable, str(script),
                                      "--digests", str(dr_path), "--digests-sha256", hd,
                                      "--devices", str(dv_path), "--devices-sha256",
                                      "0"*64 if pin_bad else hv], capture_output=True, text=True)
                self.assertEqual(got.returncode, status, got.stderr)
                if status == 2:
                    self.assertIn("external pin", got.stderr)
                    self.assertEqual(got.stdout, "")
                else:
                    self.assertEqual(json.loads(got.stdout)["no_declared_conflicts"], status == 0)


class IsolationGroupTests(unittest.TestCase):
    def setUp(self):
        self.rows = [("train", "first-read", digest(b"one"), "run1", "sample4"),
                     ("test", "next-read", digest(b"two"), "run2", "sample9")]
        self.header = "device_namespace,device_id,isolation_group_id"
        self.a = ("run1", "sample4", "chipA")
        self.b = ("run2", "sample9", "chipB")

    def audit(self, groups):
        data = raw(self.header, groups)
        return provenance.audit(*manifests(self.rows, reverse=True),
                                groups_raw=data, groups_pin=digest(data))

    def test_distinct_digests_and_keys_can_still_share_a_declared_group(self):
        plan = raw("split,trace_id,trace_sha256,device_namespace,device_id", self.rows)
        args = dict(roster_raw=plan, roster_pin=digest(plan), bind_roster=True)
        baseline = provenance.audit(*manifests(self.rows), **args)
        self.assertTrue(baseline["no_declared_conflicts"])
        self.assertNotIn("isolation_group_keys_complete", baseline)
        same = raw(self.header, [(*self.b[:2], "chipA"), self.a])
        result = provenance.audit(*manifests(self.rows), **args, groups_raw=same,
                                  groups_pin=digest(same))
        self.assertTrue(result["expected_roster_bindings_match"])
        self.assertTrue(result["isolation_group_keys_complete"])
        self.assertFalse(result["no_declared_conflicts"])
        self.assertEqual(result["cross_split_declared_isolation_groups"], [
            {"isolation_group_id": "chipA",
             "trace_ids_by_split": {"test": ["next-read"], "train": ["first-read"]}}])

    def test_groups_can_admit_distinct_splits_or_several_aliases_in_same_split(self):
        self.assertTrue(self.audit([self.b, self.a])["no_declared_conflicts"])
        self.rows.append(("train", "same-chip", digest(b"three"), "run3", "sample0"))
        output = self.audit([self.a, self.b, ("run3", "sample0", "chipA")])
        self.assertTrue(output["no_declared_conflicts"])
        self.assertEqual(output["cross_split_declared_isolation_groups"], [])

    def test_missing_extra_duplicate_and_invalid_groups_do_not_pass(self):
        shifted = self.audit([self.a, ("run3", "sample9", "chipB")])
        self.assertFalse(shifted["isolation_group_keys_complete"])
        self.assertFalse(shifted["no_declared_conflicts"])
        self.assertEqual(shifted["isolation_group_missing_device_keys"],
                         [{"device_namespace": "run2", "device_id": "sample9"}])
        self.assertEqual(shifted["isolation_group_unexpected_device_keys"],
                         [{"device_namespace": "run3", "device_id": "sample9"}])
        for rows in ([self.a, self.b, self.a], [self.a, (*self.b[:2], "")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.audit(rows)

    def test_cli_distinguishes_clean_conflict_and_invalid_pin(self):
        d, hd, v, hv = manifests(self.rows)
        with tempfile.TemporaryDirectory() as tmp:
            dp, vp, gp = [Path(tmp) / suffix for suffix in ("digests", "devices", "groups")]
            dp.write_bytes(d)
            vp.write_bytes(v)
            command = [sys.executable, str(Path(provenance.__file__)), "--digests", str(dp),
                       "--digests-sha256", hd, "--devices", str(vp), "--devices-sha256", hv,
                       "--isolation-groups", str(gp)]
            for group, expected in (("chipA", 1), ("chipB", 0)):
                content = raw(self.header, [self.a, (*self.b[:2], group)])
                gp.write_bytes(content)
                run = subprocess.run([*command, "--isolation-groups-sha256", digest(content)],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
                self.assertEqual(json.loads(run.stdout)["no_declared_conflicts"], expected == 0)
            for options in ([], ["--isolation-groups-sha256", "0" * 64]):
                run = subprocess.run([*command, *options], capture_output=True, text=True)
                self.assertEqual(run.returncode, 2, run.stderr)
                self.assertEqual(run.stdout, "")


class FittedArtifactSourceTests(unittest.TestCase):
    def setUp(self):
        self.rows = [("train", "a", digest(b"a"), "lot1", "unit"),
                     ("test", "b", digest(b"b"), "lot2", "unit")]
        self.h = digest(b"fitted")
        self.j = digest(b"fitted alternate")
        self.header = "split,trace_id,operation,artifact_sha256"
        self.fit = ("train", "a", "FIT", self.h)
        self.apply = ("test", "b", "APPLY", self.h)

    def run_ledger(self, entries, **kwargs):
        p = raw(self.header, entries)
        return provenance.audit(*manifests(self.rows), fit_raw=p, fit_pin=digest(p),
                                fit_split="train", **kwargs)

    def test_shared_apply_is_not_held_fit(self):
        roster = raw("split,trace_id,trace_sha256,device_namespace,device_id", self.rows)
        kwargs = {"roster_raw": roster, "roster_pin": digest(roster), "bind_roster": True}
        self.assertTrue(provenance.audit(*manifests(self.rows), **kwargs)["no_declared_conflicts"])
        rows = [self.fit, self.apply, ("train", "a", "APPLY", self.h)]
        self.assertTrue(self.run_ledger(rows, **kwargs)["no_declared_conflicts"])
        out = self.run_ledger([*rows, ("test", "b", "FIT", self.h)], **kwargs)
        self.assertTrue(out["expected_roster_bindings_match"])
        self.assertFalse(out["no_declared_conflicts"])
        self.assertEqual(out["fitted_artifacts_with_sources_outside_fit_split"], [{
            "artifact_sha256": self.h, "rows": [{"split": "test", "trace_id": "b"}],
        }])

    def test_missing_sources_and_roster_do_not_pass(self):
        a = ("train", "a", "NONE", "")
        b = ("test", "b", "NONE", "")
        both = self.run_ledger([a, b])
        self.assertTrue(both["no_declared_conflicts"])
        unknown = self.run_ledger([a, self.apply])
        self.assertEqual(unknown["applied_artifacts_without_declared_fit_sources"], [{
            "artifact_sha256": self.h, "applied_rows": [{"split": "test", "trace_id": "b"}],
        }])
        self.assertFalse(unknown["no_declared_conflicts"])
        missing = self.run_ledger([self.fit, ("test", "c", "APPLY", self.h)])
        self.assertEqual(missing["fitted_artifact_missing_trace_rows"], [{"split": "test", "trace_id": "b"}])
        self.assertEqual(missing["fitted_artifact_unexpected_trace_rows"], [{"split": "test", "trace_id": "c"}])
        self.assertFalse(missing["no_declared_conflicts"])

    def test_malformed_and_both_orderings_of_mixed_none(self):
        a = ("train", "a", "NONE", "")
        for rows in ([self.fit, a], [a, self.fit], [a, a], [self.fit,self.fit],
                     [("train", "a", "NONE", self.h)],
                     [("train", "a", "FIT", "not-a-digest")],
                     [("train", "a", "CHECK", self.h)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.run_ledger(rows)
        p = raw(self.header, [self.fit, self.apply])
        for kw in (dict(fit_raw=p), dict(fit_raw=p, fit_pin=digest(p), fit_split="missing"),
                   dict(fit_raw=p, fit_pin="0"*64, fit_split="train")):
            with self.assertRaises(ValueError):
                provenance.audit(*manifests(self.rows), **kw)

    def test_many_to_many_oracle(self):
        actions = list(itertools.product(("FIT","APPLY"), (self.h, self.j)))
        choices = [[x for i,x in enumerate(actions) if mask & (1<<i)] for mask in range(16)]
        for a_ops, b_ops in itertools.product(choices, repeat=2):
            rows = [(*key, *op) for key, ops in ((("train","a"), a_ops), (("test","b"), b_ops))
                    for op in ops or [("NONE","")]]
            ok = (not any(o=="FIT" for o,h in b_ops)
                  and all(("FIT", h) in a_ops for o,h in a_ops+b_ops if o=="APPLY"))
            with self.subTest(a_ops=a_ops,b_ops=b_ops):
                self.assertEqual(self.run_ledger(rows)["no_declared_conflicts"], ok)

    def test_independent_source_plan_catches_label_replacement_and_omission(self):
        self.rows.insert(1, ("train", "aa", digest(b"aa"), "lot1", "unit"))
        fit2 = ("train", "aa", "FIT", self.h)
        none2 = ("train", "aa", "NONE", "")
        header = "split,trace_id,artifact_sha256,trace_sha256"
        source = raw(header, [("train", "a", self.h, digest(b"a")),
                              ("train", "aa", self.h, digest(b"aa"))])
        strict = dict(fit_plan_raw=source, fit_plan_pin=digest(source))
        clean = self.run_ledger([self.fit, fit2, self.apply], **strict)
        self.assertTrue(clean["no_declared_conflicts"])
        self.assertTrue(clean["fit_source_plan_matches"])

        self.assertTrue(self.run_ledger([self.fit, none2, self.apply])["no_declared_conflicts"])
        omitted = self.run_ledger([self.fit, none2, self.apply], **strict)
        self.assertFalse(omitted["no_declared_conflicts"])
        self.assertEqual(omitted["fit_source_plan_missing_rows"],
                         [{"split":"train", "trace_id":"aa", "artifact_sha256":self.h}])

        relabelled = [(*v[:3], self.j) for v in (self.fit, fit2, self.apply)]
        self.assertTrue(self.run_ledger(relabelled)["no_declared_conflicts"])
        drifted = self.run_ledger(relabelled, **strict)
        self.assertFalse(drifted["no_declared_conflicts"])
        self.assertEqual(len(drifted["fit_source_plan_missing_rows"]), 2)
        self.assertEqual(len(drifted["fit_source_plan_unexpected_rows"]), 2)

        self.rows[0] = (*self.rows[0][:2], digest(b"substitution"), *self.rows[0][3:])
        mismatch = self.run_ledger([self.fit, fit2, self.apply], **strict)
        self.assertFalse(mismatch["no_declared_conflicts"])
        self.assertFalse(mismatch["fit_source_plan_missing_rows"])
        self.assertEqual(mismatch["fit_source_plan_trace_digest_mismatches"],
                         [{"split":"train", "trace_id":"a", "artifact_sha256":self.h}])

    def test_plan_pin_and_context_validation(self):
        header = "split,trace_id,artifact_sha256,trace_sha256"
        keys = ("train", "a", self.h, digest(b"a"))
        correct = raw(header,[keys])
        for bad in (raw(header,[]), raw(header,[keys,keys]),
                    raw(header,[("test",*keys[1:])]), raw(header,[(*keys[:3],"bad")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_ledger([self.fit,self.apply], fit_plan_raw=bad, fit_plan_pin=digest(bad))
        for kwargs in (dict(fit_plan_raw=correct), dict(fit_plan_pin=digest(correct)),
                       dict(fit_plan_raw=correct,fit_plan_pin="0"*64)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_ledger([self.fit,self.apply], **kwargs)
        with self.assertRaises(ValueError):
            provenance.audit(*manifests(self.rows), fit_plan_raw=correct, fit_plan_pin=digest(correct))

    def test_exact_plan_cli_status_and_legacy(self):
        dr, dh, dv, vh = manifests(self.rows)
        with tempfile.TemporaryDirectory() as folder:
            dp,vp,fp,pp = [Path(folder)/n for n in ("digest.csv","devices.csv","fit.csv","plan.csv")]
            dp.write_bytes(dr); vp.write_bytes(dv)
            plan = raw("split,trace_id,artifact_sha256,trace_sha256",
                       [("train","a",self.h,digest(b"a"))])
            pp.write_bytes(plan)
            cli = [sys.executable,str(Path(provenance.__file__)), "--digests",str(dp),
                   "--digests-sha256",dh,"--devices",str(vp),"--devices-sha256",vh,
                   "--fitted-artifacts",str(fp),"--fit-split","train"]
            for use_plan, artifact, pin, status in ((False,self.j,None,0), (True,self.h,digest(plan),0),
                                                    (True,self.j,digest(plan),1),(True,self.h,"0"*64,2)):
                ledger = raw(self.header,[(*t[:3],artifact) for t in (self.fit,self.apply)])
                fp.write_bytes(ledger)
                cmd = [*cli,"--fitted-artifacts-sha256",digest(ledger)]
                if use_plan:
                    cmd += ["--fit-source-plan",str(pp),"--fit-source-plan-sha256",pin]
                result = subprocess.run(cmd,capture_output=True,text=True)
                self.assertEqual(result.returncode,status,result.stderr)
                if status < 2:
                    self.assertEqual("fit_source_plan_matches" in json.loads(result.stdout),use_plan)
                else:
                    self.assertFalse(result.stdout)

    def test_cli_pins_are_required_and_hold_is_distinct_from_invalid(self):
        dr, dh, dv, vh = manifests(self.rows)
        with tempfile.TemporaryDirectory() as tmp:
            dp, vp, fp = [Path(tmp)/n for n in ("d.csv","v.csv","f.csv")]
            dp.write_bytes(dr); vp.write_bytes(dv)
            base = [sys.executable, str(Path(provenance.__file__)), "--digests", str(dp),
                    "--digests-sha256", dh, "--devices", str(vp), "--devices-sha256", vh,
                    "--fitted-artifacts", str(fp), "--fitted-artifacts-sha256"]
            for rows, status in (([self.fit,self.apply],0),([self.apply],1),([self.apply],2)):
                p = raw(self.header, rows); fp.write_bytes(p)
                cmd = [*base, digest(p) if status!=2 else "1"*64, "--fit-split", "train"]
                got = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(got.returncode,status,got.stderr)
                if status == 2:
                    self.assertEqual(got.stdout,"")
                else:
                    self.assertEqual(json.loads(got.stdout)["no_declared_conflicts"], status==0)


if __name__ == "__main__":
    unittest.main()
