import itertools
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from test_audit_trace_fused_exposure import example, manifest, receipts
from tools.audit_trace_fused_evidence_cut import audit, COST_HEADER, minimum_cut


def connected(groups, training, held, removed):
    # Independent clique expansion + fixed-point connectivity.
    edges = {frozenset((a, b)) for g, nodes in groups.items() if g not in removed
             for a, b in itertools.combinations(nodes, 2)}
    seen = set(training)
    while True:
        new = set().union(seen, *(e for e in edges if e & seen))
        if seen == new:
            return bool(new.intersection(held))
        seen = new


class EvidenceCutTest(unittest.TestCase):
    def test_weighted_bridge_vs_alternatives_and_immutability(self):
        g, h, i, j = [("root", n) for n in "ghij"]
        groups = {g: ["T", "X"], h: ["X", "P"], i: ["X", "Q"], j: ["P", "Q", "H"]}
        self.assertEqual(minimum_cut(groups, ["T"], ["H"], {g: 10, h: 1, i: 2, j: 5}),
                         (3, [h, i]))
        self.assertEqual(minimum_cut(groups, ["T"], ["H"], {h: 1}), (None, []))
        self.assertEqual(minimum_cut(groups, ["T"], ["unconnected"], {h: 1}), (0, []))

    def test_complete_rosters_and_existing_exposure(self):
        raw = receipts(*example())
        c = manifest(COST_HEADER, [("root", "R", "", 4), ("device", "a", "bridge", 1)])
        report = audit(*raw, *c, "train", "held")
        self.assertEqual(report["decision"], "FINITE_COUNTERFACTUAL_CUT")
        self.assertEqual(report["original_exposed_training_trace_ids"], ["T", "X"])
        self.assertEqual(report["minimum_withdrawal_cost"], 1)
        self.assertEqual(report["one_tied_minimizer_or_empty"][0]["key_parts"], ("a", "bridge"))
        self.assertEqual(audit(*raw, *manifest(COST_HEADER, []), "train", "held")["decision"],
                         "IMMUTABLE_EVIDENCE_CONNECTS")
        for wrong in [[("root", "R", "extra", 4)], [("root", "R", "", 0)],
                      [("device", "b", "bridge", 1)], [("root", "R", "", 4)] * 2]:
            with self.assertRaises(ValueError):
                audit(*raw, *manifest(COST_HEADER, wrong), "train", "held")
        with self.assertRaisesRegex(ValueError, "external pin"):
            audit(*raw, c[0], "0"*64, "train", "held")

    def test_seeded_global_min_against_full_subsets(self):
        rng = random.Random(214382)
        for _ in range(1400):
            traces = [str(j) for j in range(rng.randrange(3, 8))]
            groups = {("root", str(k)): rng.sample(traces, rng.randint(1, len(traces)))
                      for k in range(rng.randrange(8))}
            costs = {g: rng.randint(1, 13) for g in groups if rng.randrange(3)}
            train = [traces[0]]
            if rng.randrange(2):
                train.append(traces[1])
            held = [traces[-1]]
            possible = [sum(costs[g] for g in subset)
                        for n in range(len(costs)+1) for subset in itertools.combinations(costs, n)
                        if not connected(groups, train, held, subset)]
            actual, selected = minimum_cut(groups, train, held, costs)
            self.assertEqual(actual, min(possible) if possible else None)
            if actual is not None:
                self.assertFalse(connected(groups, train, held, set(selected)))
                self.assertEqual(actual, sum(costs[g] for g in selected))

    def test_cli_counterfactual_does_not_clear_existing_flag(self):
        inputs = receipts(*example()) + list(manifest(COST_HEADER, [("root", "R", "", 7)]))
        with tempfile.TemporaryDirectory() as directory:
            script = Path(__file__).resolve().parents[1] / "tools/audit_trace_fused_evidence_cut.py"
            cmd = [sys.executable, str(script), "--training-split", "train", "--held-split", "held"]
            for i, name in enumerate(("splits", "ancestry", "digests", "devices", "costs")):
                target = Path(directory) / name
                target.write_bytes(inputs[2*i])
                cmd += ["--" + name, str(target), "--" + name + "-sha256", inputs[2*i+1]]
            ok = subprocess.run(cmd, capture_output=True)
            self.assertEqual(ok.returncode, 1, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["minimum_withdrawal_cost"], 7)
            self.assertEqual(subprocess.run(cmd[:-1]+["bad"], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
