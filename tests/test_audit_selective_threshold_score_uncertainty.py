from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_selective_threshold_score_uncertainty import audit


def fixture(spec):
    rows = [{"case_id": str(i), "score_lo": lo, "score_hi": hi, "incorrect": error}
            for i, (lo, hi, error) in enumerate(spec)]
    return {"threshold": "1/2", "case_ids": [r["case_id"] for r in rows]}, {"rows": rows}


class ScoreUncertainty(unittest.TestCase):
    def test_ties_and_independent_score_risk(self):
        plan, data = fixture([("1/2", "1/2", True), (0, "1/2", None), (0, "1/3", False)])
        r = audit(plan, data)
        self.assertEqual(r["cases"], {"definite_accept": ["0"], "boundary": ["1"], "definite_reject": ["2"]})
        self.assertEqual((r["coverage_lower"], r["coverage_upper"]), ("1/3", "2/3"))
        self.assertEqual(r["risk_given_nonempty"]["lower"]["risk"], "1/2")
        self.assertEqual(r["risk_given_nonempty"]["upper"]["risk"], "1")
        self.assertFalse(r["zero_acceptance_possible"])
        self.assertEqual(audit(plan, {"rows": list(reversed(data["rows"]))}), r)

    def test_nonempty_condition_and_zero_acceptance(self):
        r = audit(*fixture([(0, 0, True)]))
        self.assertTrue(r["zero_acceptance_possible"])
        self.assertIsNone(r["risk_given_nonempty"])
        for error in (True, False):
            r = audit(*fixture([(0, 1, error)]))
            self.assertTrue(r["zero_acceptance_possible"])
            ends = r["risk_given_nonempty"]
            self.assertEqual(ends["lower"]["risk"], str(int(error)))
            self.assertEqual(ends["upper"]["risk"], str(int(error)))

    def test_exhaustive_three_case_vertex_and_label_completions(self):
        choices = list(product(((0, 0), (0, 1), (1, 1)), (None, False, True)))
        for spec in product(choices, repeat=3):
            plan, data = fixture([(lo, hi, err) for (lo, hi), err in spec])
            r = audit(plan, data)
            counts, risks = set(), set()
            witnesses = set()
            for scores in product(*(bounds for bounds, _ in spec)):
                accepted = tuple(str(i) for i, score in enumerate(scores) if score)
                counts.add(len(accepted))
                if accepted:
                    for errors in product(*((False, True) if e is None else (e,) for _, e in spec)):
                        incorrect = tuple(k for k in accepted if errors[int(k)])
                        risks.add(Fraction(len(incorrect), len(accepted)))
                        witnesses.add((accepted, incorrect))
            self.assertEqual((r["accepted_count_lower"], r["accepted_count_upper"]), (min(counts), max(counts)))
            self.assertEqual(r["zero_acceptance_possible"], 0 in counts)
            if not risks:
                self.assertIsNone(r["risk_given_nonempty"])
                continue
            for side, risk in (("lower", min(risks)), ("upper", max(risks))):
                w = r["risk_given_nonempty"][side]
                self.assertEqual(Fraction(w["risk"]), risk)
                self.assertIn((tuple(w["accepted_case_ids"]), tuple(w["incorrect_case_ids"])), witnesses)

    def test_rejects_invalid_ranges_labels_and_duplicate_ids(self):
        for spec in [(1, 0, None), (0, "3/2", None), (0, 1, 0)]:
            with self.assertRaises(ValueError):
                audit(*fixture([spec]))
        p, e = fixture([(0, 1, False), (0, 0, True)])
        e["rows"][1]["case_id"] = e["rows"][0]["case_id"]
        with self.assertRaisesRegex(ValueError, "roster"):
            audit(p, e)

    def test_cli_pin_both_actual_documents(self):
        p, e = fixture([(0, "1/2", None)])
        with tempfile.TemporaryDirectory() as d:
            plan, evidence = Path(d) / "plan", Path(d) / "evidence"
            for path, value in ((plan, p), (evidence, e)):
                path.write_text(json.dumps(value), encoding="utf-8")
            cmd = [sys.executable, "-m", "tools.audit_selective_threshold_score_uncertainty",
                   str(plan), str(evidence), "--expected-plan-sha256", sha256(plan.read_bytes()).hexdigest(),
                   "--expected-evidence-sha256", sha256(evidence.read_bytes()).hexdigest()]
            result = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(result.stdout)["coverage_upper"], "1")
            for path in (plan, evidence):
                raw = path.read_bytes()
                path.write_bytes(raw + b"\n")
                result = subprocess.run(cmd, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
