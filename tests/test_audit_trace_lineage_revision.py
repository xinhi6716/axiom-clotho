import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tools import audit_trace_lineage_revision as revision


def pin(raw):
    return hashlib.sha256(raw).hexdigest()


def graph(rows):
    return ("trace_id,parent_trace_id\n" + "".join(
        f"{t},{p}\n" for t, p in rows)).encode()


SPLIT = b"split,trace_id\ntrain,t\nheld,h\nother,o\n"


def audit(before, after):
    a, b = graph(before), graph(after)
    return revision.audit(SPLIT, pin(SPLIT), a, pin(a), b, pin(b))


class RevisionTests(unittest.TestCase):
    def test_deleted_edge_wipes_overlap_but_not_baseline_flag(self):
        a = [("r", ""), ("q", ""), ("m", "r"), ("t", "r"), ("h", "m"), ("o", "q")]
        b = [(t, "q" if (t, p) == ("m", "r") else p) for t, p in a]
        report = audit([x for x in a if x[0] != "o"] + [("o", "")],
                       [x for x in b if x[0] != "o"] + [("o", "")])
        self.assertFalse(report["baseline_declared_disjoint"])
        self.assertTrue(report["candidate_declared_disjoint"])
        self.assertEqual(report["removed_declarations"], [{"trace_id": "m", "parent_trace_id": "r"}])
        self.assertEqual(report["scored_traces_with_changed_root_support"], [{
            "split": "held", "trace_id": "h", "first_removed_root": "r",
            "first_added_root": "q", "removed_root_count": 1, "added_root_count": 1,
        }])

    def test_other_split_revision_changes_unchanged_traces_exposure(self):
        fixed = [("r", ""), ("q", ""), ("z", ""), ("t", "r"), ("o", "q")]
        report = audit(fixed + [("h", "z")], fixed + [("h", "r"), ("h", "q")])
        self.assertEqual([x["trace_id"] for x in report["scored_traces_with_changed_root_support"]], ["h"])
        self.assertEqual(
            [(x["trace_id"], x["baseline_shared_root_count"], x["candidate_shared_root_count"],
              x["added_root_count"], x["first_added_root"])
             for x in report["scored_traces_with_changed_cross_split_shared_roots"]],
            [("h", 0, 2, 2, "q"), ("o", 0, 1, 1, "q"), ("t", 0, 1, 1, "r")],
        )

    def test_changes_within_one_split_do_not_count_as_cross_split_sharing(self):
        splits = b"split,trace_id\ntrain,t\ntrain,u\nheld,h\n"
        a = graph([("r", ""), ("t", "r"), ("u", ""), ("h", "")])
        b = graph([("r", ""), ("t", "r"), ("u", "r"), ("h", "")])
        out = revision.audit(splits, pin(splits), a, pin(a), b, pin(b))
        self.assertEqual([x["trace_id"] for x in out["scored_traces_with_changed_root_support"]], ["u"])
        self.assertEqual(out["scored_traces_with_changed_cross_split_shared_roots"], [])

    def test_diamond_edge_removal_is_not_scored_support_removal(self):
        a = [("r", ""), ("a", "r"), ("b", "r"), ("t", "a"), ("t", "b"),
             ("h", "r"), ("o", "")]
        report = audit(a, a[:4] + a[5:])
        self.assertEqual(report["scored_traces_with_changed_root_support"], [])
        self.assertEqual(report["split_pairs_with_changed_shared_roots"], [])
        self.assertEqual(len(report["removed_declarations"]), 1)

    def test_evidence_drift_with_same_overlap_count(self):
        a = [("r", ""), ("a", ""), ("b", ""), ("t", "r"), ("h", "r"), ("o", "b")]
        b = [(t, "a" if p == "r" else p) for t, p in a]
        delta = audit(a, b)["split_pairs_with_changed_shared_roots"]
        self.assertEqual(delta, [{"splits": ["held", "train"], "removed_root_count": 1,
                                  "added_root_count": 1, "unchanged_root_count": 0,
                                  "first_removed_root": "r", "first_added_root": "a"}])

    def test_bad_pin_cycle_and_invalid_ignored_branch_rejected(self):
        a = graph([("t", ""), ("h", ""), ("o", "")])
        b = graph([("t", ""), ("h", ""), ("o", ""), ("x", "y"), ("y", "x")])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            revision.audit(SPLIT, pin(SPLIT), a, pin(a), b, pin(a))
        with self.assertRaisesRegex(ValueError, "cycle"):
            revision.audit(SPLIT, pin(SPLIT), a, pin(a), b, pin(b))
        with self.assertRaisesRegex(ValueError, "ancestry declaration"):
            audit([("t", ""), ("h", ""), ("o", "")], [("t", ""), ("o", "")])

    def test_exact_dfs_oracle(self):
        rng = random.Random(44921)
        nodes = ["u", "v", "w", "x", "y", "t", "h", "o"]
        roles = {"held": "h", "other": "o", "train": "t"}
        def random_graph():
            parents = {child: set(rng.sample(nodes[:i], rng.randint(0, min(i, 3))))
                       for i, child in enumerate(nodes)}
            # Independently traverse each scored trace back to all roots.
            result = {}
            for split, trace in roles.items():
                todo, found, visited = [trace], set(), set()
                while todo:
                    here = todo.pop()
                    if here not in visited:
                        visited.add(here)
                        if parents[here]:
                            todo.extend(parents[here])
                        else:
                            found.add(here)
                result[split] = found
            return [(t, p) for t, ps in parents.items() for p in ps or {""}], result
        for _ in range(1200):
            a, sa = random_graph()
            b, sb = random_graph()
            report = audit(a, b)
            expected = []
            for l, r in itertools.combinations(sorted(roles), 2):
                p, q = sa[l] & sa[r], sb[l] & sb[r]
                rem, add = p-q, q-p
                if rem or add:
                    expected.append({
                        "splits": [l, r], "removed_root_count": len(rem),
                        "added_root_count": len(add), "unchanged_root_count": len(p & q),
                        "first_removed_root": min(rem, default=None),
                        "first_added_root": min(add, default=None),
                    })
            self.assertEqual(report["split_pairs_with_changed_shared_roots"], expected)
            shared = []
            for k in sorted(roles):
                p = sa[k] & set.union(*(sa[j] for j in roles if j != k))
                q = sb[k] & set.union(*(sb[j] for j in roles if j != k))
                if p != q:
                    shared.append({
                        "split": k, "trace_id": roles[k],
                        "baseline_shared_root_count": len(p), "candidate_shared_root_count": len(q),
                        "removed_root_count": len(p-q), "added_root_count": len(q-p),
                        "first_removed_root": min(p-q, default=None),
                        "first_added_root": min(q-p, default=None),
                    })
            self.assertEqual(report["scored_traces_with_changed_cross_split_shared_roots"], shared)
            self.assertEqual(
                [(x["split"], x["removed_root_count"], x["added_root_count"])
                 for x in report["scored_traces_with_changed_root_support"]],
                [(k, len(sa[k]-sb[k]), len(sb[k]-sa[k])) for k in sorted(roles) if sa[k] != sb[k]],
            )

    def test_cli_continues_flagging_candidate_clean_and_rejects_bad_pin(self):
        script = Path(revision.__file__)
        before = graph([("t", ""), ("h", "t"), ("o", "")])
        after = graph([("t", ""), ("h", ""), ("o", "")])
        with tempfile.TemporaryDirectory() as d:
            cmd = [sys.executable, str(script)]
            for role, data in [("splits", SPLIT), ("baseline", before), ("candidate", after)]:
                path = Path(d, role)
                path.write_bytes(data)
                cmd += ["--" + role, str(path), "--" + role + "-sha256", pin(data)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertTrue(json.loads(run.stdout)["candidate_declared_disjoint"])
            cmd[-1] = "0" * 64
            refused = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertEqual(refused.stdout, "")
