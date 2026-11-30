import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench.phase_integrity import audit_saved_phase_integrity as audit


def documents(values, domain="positive"):
    roles = ("initialization", "feedback", "score", "unused")
    plan = {"schema_version": 1, "value_domain": domain,
            "rows": [{"row_id": str(i), "role": r} for i, r in enumerate(roles)]}
    saved = {"schema_version": 1, "rows": [{"row_id": str(i), "value": v}
                                            for i, v in enumerate(values)]}
    return plan, saved


class PhaseIntegrityTests(unittest.TestCase):
    def test_complete_independent_sign_oracle(self):
        options = (None, -2, 0, 3, True, "4")
        for d, good in (("finite", {1, 2, 3}), ("nonnegative", {2, 3}), ("positive", {3})):
            for ix in itertools.product(range(len(options)), repeat=4):
                plan, saved = documents([options[i] for i in ix], d)
                saved["rows"].reverse()
                a = audit(plan, saved)
                score = ix[2] in good
                inputs = ix[0] in good and ix[1] in good
                self.assertEqual(a["score_denominator"], 1)
                self.assertEqual(a["status"] == "pass", score and inputs)
                self.assertEqual(a["model_input_integrity"] == "pass", inputs)
                self.assertEqual(a["score_value_integrity"] == "pass", score)
                for count in a["roles"].values():
                    self.assertEqual(count["expected"], sum(v for k,v in count.items() if k != "expected"))

    def test_structural_errors_do_not_shrink_roster(self):
        for change in (lambda r: r.pop(), lambda r: r.append(r[1]),
                       lambda r: r.__setitem__(0, {"row_id": "other", "value": 1})):
            plan, saved = documents([1] * 4)
            change(saved["rows"])
            with self.assertRaises(ValueError):
                audit(plan, saved)
        plan, saved = documents([1] * 4)
        plan["rows"][2]["role"] = "unused"
        with self.assertRaisesRegex(ValueError, "score roster"):
            audit(plan, saved)

    def test_cli_invalid_reveal_with_clean_score_and_exact_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, v = (Path(tmp) / n for n in ("plan.json", "values.json"))
            plan, saved = documents([1, -1, 1, None], "nonnegative")
            p.write_text(json.dumps(plan), encoding="utf-8")
            data = json.dumps(saved)
            v.write_text(data.replace('"value": -1', '"value": -1e-400'), encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
            run = lambda: subprocess.run(
                [sys.executable, "-m", "groupbench.phase_integrity", str(p), str(v)],
                env=env, text=True, capture_output=True, check=False)
            failed = run()
            self.assertEqual(failed.returncode, 1, failed.stderr)
            report = json.loads(failed.stdout)
            self.assertEqual(report["score_value_integrity"], "pass")
            self.assertEqual(report["roles"]["feedback"]["outside_domain"], 1)
            self.assertNotIn("row_id", failed.stdout)
            v.write_text(data.replace('"value": -1', '"value": 0'), encoding="utf-8")
            self.assertEqual(run().returncode, 0)
            v.write_text(data.replace('"value": -1', '"value": 1, "value": 2'), encoding="utf-8")
            syntax = run()
            self.assertEqual((syntax.returncode, syntax.stdout), (2, ""))
