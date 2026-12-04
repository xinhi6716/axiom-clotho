from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_selective_risk_area_missing import audit


def fixture(scores=(3, 3, 2, 1, 0)):
    return {"cases": [{"case_id": f"case{i}", "group_id": "A" if i % 2 == 0 else "B",
                       "score": s} for i, s in enumerate(scores)],
            "missing_error_counts": {}}


def brute(plan, evidence):
    cases = plan["cases"]
    n = len(cases)
    observed = {r["case_id"]: r["error"] for r in evidence["errors"] if r["error"] is not None}
    unknown = [r for r in cases if r["case_id"] not in observed]
    admits = [[r["case_id"] for r in cases if Fraction(r["score"]) >= s]
              for s in sorted({Fraction(r["score"]) for r in cases}, reverse=True)]
    outputs = {}
    for completion in product((0, 1), repeat=len(unknown)):
        if any(sum(v for r, v in zip(unknown, completion) if r["group_id"] == g) != count
               for g, count in plan["missing_error_counts"].items()):
            continue
        state = dict(observed, **{r["case_id"]: v for r, v in zip(unknown, completion)})
        area, risks, previous = Fraction(0), [], 0
        for accepted in admits:
            m = len(accepted)
            risk = Fraction(sum(state[k] for k in accepted), m)
            risks.append(risk)
            area += Fraction(m - previous, n) * risk
            previous = m
        keys = tuple(sorted(r["case_id"] for r, v in zip(unknown, completion) if v))
        outputs[keys] = area, risks
    return outputs


class RiskArea(unittest.TestCase):
    def test_sharp_incomplete_area_and_prefix_bounds_with_exact_group_counts(self):
        for scores in ((4, 3, 2, 1, 0), (3, 3, 2, 2, 1), (4, 4, 4, 4, 4)):
            plan = fixture(scores)
            evidence = {"errors": [{"case_id": "case0", "error": 1},
                                   {"case_id": "case1", "error": None}]}
            for a, b in product((None, 0, 1, 2), repeat=2):
                plan["missing_error_counts"] = {g: v for g, v in (("A", a), ("B", b)) if v is not None}
                want = brute(plan, evidence)
                out = audit(plan, evidence)
                for direction, func in (("lower", min), ("upper", max)):
                    area = func(v[0] for v in want.values())
                    self.assertEqual(Fraction(out["area_" + direction]), area)
                    self.assertEqual(want[tuple(out[direction + "_witness_missing_errors"])][0], area)
                    for i, step in enumerate(out["steps"]):
                        self.assertEqual(Fraction(step["risk_" + direction]), func(v[1][i] for v in want.values()))

    def test_full_ties_are_permutation_invariant_and_missing_retained(self):
        plan = fixture((1, "1.0", "1/1"))
        ev = {"errors": [{"case_id": "case0", "error": 0},
                         {"case_id": "case1", "error": None}]}
        result = audit(plan, ev)
        self.assertEqual((result["area_lower"], result["area_upper"]), ("0", "2/3"))
        self.assertEqual(result["steps"][0]["newly_accepted"], 3)
        for perm in permutations(plan["cases"]):
            self.assertEqual(audit(dict(plan, cases=list(perm)), {"errors": ev["errors"][::-1]}), result)

    def test_invalid_evidence_and_quotas_do_not_shrink_roster(self):
        plan = fixture()
        for errors in ([{"case_id": "foreign", "error": 1}],
                       [{"case_id": "case0", "error": 1}] * 2,
                       [{"case_id": "case0", "error": True}]):
            with self.assertRaises(ValueError):
                audit(plan, {"errors": errors})
        for bad in ({"A": 4}, {"Z": 0}, {"A": False}):
            with self.assertRaises(ValueError):
                audit(dict(plan, missing_error_counts=bad), {"errors": []})
        bad = deepcopy(plan)
        bad["cases"][0]["score"] = "NaN"
        with self.assertRaises(ValueError):
            audit(bad, {"errors": []})

    def test_cli_requires_both_actual_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / x for x in ("plan.json", "evidence.json")]
            for path, data in zip(paths, (fixture(), {"errors": []})):
                path.write_text(json.dumps(data))
            a, b = (sha256(p.read_bytes()).hexdigest() for p in paths)
            cmd = [sys.executable, "-m", "tools.audit_selective_risk_area_missing",
                   *map(str, paths), "--expected-plan-sha256", a, "--expected-evidence-sha256", b]
            good = subprocess.run(cmd, capture_output=True, check=True)
            self.assertEqual(json.loads(good.stdout)["unresolved_cases"], 5)
            for path in paths:
                raw = path.read_bytes()
                path.write_bytes(raw + b" ")
                bad = subprocess.run(cmd, capture_output=True)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, b"")
                path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
