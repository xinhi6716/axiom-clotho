from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.evaluate_paired_event_bracket_predictions import MARGIN, evaluate, evaluate_pinned


def row(device="d1", branch="SET", observed=(0, 4), candidate=(1, 3), baseline=(0, 4)):
    return dict(device=device, branch=branch, **{
        k: list(val) if val is not None else None for k, val in
        (("observed", observed), ("candidate", candidate), ("baseline", baseline))
    })


class PairedEventTest(unittest.TestCase):
    def test_interior_sharp_minimum_and_distinct_coverage_certainty(self):
        out = evaluate({"alpha": "1/2", "rows": [row()]})
        self.assertEqual(out[MARGIN], ["-2", "2"])
        self.assertEqual(out["robust_ordering"], "NO_STRICT_UNIFORM_ORDER")
        self.assertEqual(out["rows"][0]["extremal_observed_witnesses_v"], ["1", "0"])
        self.assertEqual(out["rows"][0]["candidate_coverage"], "AMBIGUOUS")
        self.assertEqual(out["rows"][0]["baseline_coverage"], "CERTAIN_COVER")

    def test_same_truth_not_independent_error_extrema(self):
        out = evaluate({"alpha": "0.25", "rows": [row(candidate=(1, 1), baseline=(1, 1))]})
        self.assertEqual(out[MARGIN], ["0", "0"])
        self.assertEqual(out["robust_ordering"], "ALWAYS_EQUAL")

    def test_exact_hierarchy_and_confirmed_miss(self):
        # Bounds [-2,2] and [4,4] average to [1,3] on d1.
        # d2's [-4,-4] is equally weighted rather than pooling rows.
        out = evaluate({"alpha": "1/2", "rows": [
            row(),
            row(branch="RESET", observed=(0, 0), candidate=(1, 1), baseline=(0, 0)),
            row(device="d2", observed=(0, 0), candidate=(0, 0), baseline=(1, 1))
        ]})
        self.assertEqual(out["devices"]["d1"][MARGIN], ["1", "3"])
        self.assertEqual(out[MARGIN], ["-3/2", "-1/2"])
        self.assertEqual(out["robust_ordering"], "CANDIDATE_STRICTLY_LOWER")
        self.assertEqual(out["rows"][0]["candidate_coverage"], "CERTAIN_MISS")

    def test_null_withholds_full_roster_and_device_not_other_device(self):
        out = evaluate({"alpha": "1/2", "rows": [row(), row(branch="RESET", observed=None),
                                                   row(device="d2")]})
        self.assertEqual(out["status"], "HOLD")
        self.assertEqual(out["planned_events"], 3)
        self.assertEqual(out["paired_events"], 2)
        self.assertEqual(out["planned_devices"], 2)
        self.assertEqual(out["paired_devices"], 1)
        self.assertIsNone(out[MARGIN])
        self.assertIsNone(out["devices"]["d1"][MARGIN])
        self.assertEqual(out["devices"]["d2"][MARGIN], ["-2", "2"])
        self.assertEqual(out["rows"][0]["unresolved_inputs"], ["observed"])

    def test_signed_quarter_grid_oracle(self):
        intervals = list(combinations_with_replacement(range(-1, 2), 2))
        for obs, ca, ba in product(intervals, repeat=3):
            emit = evaluate({"alpha": "1/4",
                             "rows": [row(observed=obs, candidate=ca, baseline=ba)]})
            # All possible breakpoints lie inside the sampled integer lattice.
            def score(a, b, x):
                a, b = Fraction(a), Fraction(b)
                return (b - a) + ((a - x) * 8 if x < a else 8 * (x - b) if x > b else 0)

            vals = [score(*ca, x) - score(*ba, x) for x in
                    (Fraction(t, 4) for t in range(4 * obs[0], 4 * obs[1] + 1))]
            self.assertEqual(emit[MARGIN], [str(min(vals)), str(max(vals))])

    def test_invalid_duplicate_reversed_and_explicit_null_join(self):
        for payload in ({"alpha": True, "rows": [row()]},
                        {"alpha": 1, "rows": [row()]},
                        {"alpha": "1/2", "rows": [row(), row()]},
                        {"alpha": "1/2", "rows": [row(candidate=(2, 1))]}):
            with self.assertRaises(ValueError):
                evaluate(payload)
        design = {"alpha": "1/2", "rows": [row()]}
        del design["rows"][0]["observed"]
        evidence = {"rows": [{"device": "d1", "branch": "SET", "observed": None}]}
        self.assertEqual(evaluate_pinned(design, evidence)["status"], "HOLD")
        bad = deepcopy(evidence)
        bad["rows"][0]["device"] = "d2"
        with self.assertRaises(ValueError):
            evaluate_pinned(design, bad)

    def test_cli_distinguishes_valid_unresolved_evidence_from_invalid(self):
        cli = Path(__file__).resolve().parents[1] / "tools" / "evaluate_paired_event_bracket_predictions.py"
        design = {"alpha": "1/2", "rows": [
            {"device": "d1", "branch": "SET", "candidate": [1, 3], "baseline": [0, 4]},
            {"device": "d2", "branch": "SET", "candidate": [1, 3], "baseline": [0, 4]},
        ]}
        evidence = {"rows": [
            {"device": "d1", "branch": "SET", "observed": [0, 4]},
            {"device": "d2", "branch": "SET", "observed": None},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp, "design"), Path(tmp, "evidence")
            left.write_text(json.dumps(design), encoding="utf-8")
            def run(value, *, split=True, bad_pin=False):
                right.write_text(json.dumps(value), encoding="utf-8")
                args = [sys.executable, str(cli), str(left), str(right),
                        "--expected-design-sha256", sha256(left.read_bytes()).hexdigest(),
                        "--expected-evidence-sha256",
                        ("0"*64 if bad_pin else sha256(right.read_bytes()).hexdigest())]
                if split:
                    args.append("--distinguish-hold")
                return subprocess.run(args, capture_output=True, text=True)

            hold, legacy = run(evidence), run(evidence, split=False)
            self.assertEqual(legacy.returncode, 2, legacy.stderr)
            self.assertEqual(hold.returncode, 1, hold.stderr)
            self.assertEqual(hold.stdout, legacy.stdout)
            report = json.loads(hold.stdout)
            self.assertEqual(report["status"], "HOLD")
            self.assertEqual(report["planned_devices"], 2)
            self.assertEqual(report["paired_devices"], 1)
            self.assertIsNone(report[MARGIN])
            self.assertNotEqual(report["evidence_sha256"], "0"*64)

            for invalid in (run(evidence, bad_pin=True), run({"rows": evidence["rows"][:1]})):
                self.assertEqual(invalid.returncode, 2)
                self.assertEqual(invalid.stdout, "")

            evidence["rows"][1]["observed"] = [0, 4]
            complete = run(evidence)
            self.assertEqual(complete.returncode, 0, complete.stderr)
            self.assertEqual(json.loads(complete.stdout)[MARGIN], ["-2", "2"])

    def test_cli_two_sha_pins(self):
        cli = Path(__file__).resolve().parents[1] / "tools" / "evaluate_paired_event_bracket_predictions.py"
        d = row()
        obs = d.pop("observed")
        D = json.dumps({"alpha": "1/2", "rows": [d]}).encode()
        E = json.dumps({"rows": [{"device": "d1", "branch": "SET", "observed": obs}]}).encode()
        dig = lambda b: sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as path:
            left, right = Path(path, "design"), Path(path, "evidence")
            left.write_bytes(D)
            right.write_bytes(E)
            args = [sys.executable, str(cli), str(left), str(right),
                    "--expected-design-sha256", dig(D), "--expected-evidence-sha256"]
            yes = subprocess.run([*args, dig(E)], capture_output=True, text=True)
            self.assertEqual(yes.returncode, 0, yes.stderr)
            self.assertEqual(json.loads(yes.stdout)[MARGIN], ["-2", "2"])
            self.assertEqual(subprocess.run([*args, "0"*64], capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
