from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_detector_validation_roster import audit


def setup():
    arms = {
        arm: {"acquisition_protocol_id": f"acq.{arm}", "detector_revision_id": "detector.1",
              "reference_protocol_id": "reference.1"}
        for arm in ("short", "long")
    }
    roster = [{"trace_id": f"{arm}.{idx}", "arm": arm, "expected_event": idx >= 2}
              for arm in arms for idx in range(4)]
    rows = [{"trace_id": p["trace_id"], "arm": p["arm"],
             "reference_event": p["expected_event"], "detected_event": p["expected_event"],
             "trace_sha256": sha256(p["trace_id"].encode()).hexdigest(), **arms[p["arm"]]}
            for p in roster]
    return {"arms": arms, "roster": roster}, {"rows": rows}


class DetectorRoster(unittest.TestCase):
    def test_identity_and_scope(self):
        plan, receipt = setup()
        result = audit(plan, receipt)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["planned_traces"], 8)
        self.assertEqual(result["unresolved_traces"], 0)
        for arm in ("short", "long"):
            for cell in ("false_positive", "false_negative"):
                self.assertEqual(result["arms"][arm][cell]["error_fraction_bounds"], ["0", "0"])
        self.assertIn("FINITE", result["scope"])

    def test_mixed_errors_and_full_denominators(self):
        plan, receipt = setup()
        receipt["rows"][0].update(detected_event=True)
        receipt["rows"][1].update(detected_event=None)
        receipt["rows"][2].update(reference_event=None)
        receipt["rows"][3].update(reference_event=None, detected_event=None)
        receipt["rows"][6].update(detected_event=False)
        del receipt["rows"][7]
        result = audit(plan, receipt)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertEqual(result["unresolved_traces"], 4)
        short, long = (result["arms"][k] for k in ("short", "long"))
        self.assertEqual(short["false_positive"]["error_fraction_bounds"], ["1/2", "1"])
        self.assertEqual(short["false_negative"]["error_fraction_bounds"], ["0", "1"])
        self.assertEqual(long["false_negative"]["error_fraction_bounds"], ["1/2", "1"])
        self.assertEqual(short["false_positive"]["unresolved_traces"],
                         {"short.1": "DETECTOR_UNRESOLVED"})
        self.assertEqual(short["false_negative"]["unresolved_traces"],
                         {"short.2": "REFERENCE_UNRESOLVED",
                          "short.3": "REFERENCE_AND_DETECTOR_UNRESOLVED"})
        self.assertEqual(long["false_negative"]["unresolved_traces"], {"long.3": "TRACE_NOT_RETURNED"})

    def test_exhaustive_truth_completed_errors(self):
        # Four possibilities for each of the two registered negatives:
        # false alert, correct, detector label missing, or trace absent.
        for modes in product(range(4), repeat=2):
            plan, receipt = setup()
            complete_choices = []
            for pos in (1, 0):
                mode = modes[pos]
                if mode == 3:
                    del receipt["rows"][pos]
                else:
                    receipt["rows"][pos]["detected_event"] = [True, False, None][mode]
                complete_choices.append([[1], [0], [0, 1], [0, 1]][mode])
            possibles = [Fraction(sum(z), 2) for z in product(*complete_choices)]
            cell = audit(plan, receipt)["arms"]["short"]["false_positive"]
            self.assertEqual(cell["error_fraction_bounds"],
                             [str(min(possibles)), str(max(possibles))])

    def test_rejects_alias_missing_stratum_and_contradictions(self):
        cases = [
            lambda p, r: p["roster"][1].update(trace_id="Short.0"),
            lambda p, r: p["arms"].update(long=deepcopy(p["arms"]["short"])),
            lambda p, r: p["roster"][1].update(expected_event=1),
            lambda p, r: p["roster"].__delitem__(slice(6, 8)),
            lambda p, r: r["rows"][0].update(trace_sha256=r["rows"][1]["trace_sha256"]),
            lambda p, r: r["rows"][0].update(trace_id="unknown"),
            lambda p, r: r["rows"][0].update(arm="long"),
            lambda p, r: r["rows"][0].update(detector_revision_id="detector.2"),
            lambda p, r: r["rows"][0].update(acquisition_protocol_id="acq.long"),
            lambda p, r: r["rows"][0].update(reference_event=True),
            lambda p, r: r["rows"][0].update(detected_event=0),
            lambda p, r: r["rows"][0].update(reference_event=0),
            lambda p, r: r["rows"][0].update(reference_protocol_id="reference.2"),
        ]
        for mutation in cases:
            plan, receipt = setup()
            mutation(plan, receipt)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                audit(plan, receipt)

    def test_cli_pins_both_inputs_and_rejects_duplicate_json(self):
        cli = Path(__file__).resolve().parents[1] / "tools/audit_detector_validation_roster.py"
        plan, receipt = setup()
        with TemporaryDirectory() as d:
            p, r = Path(d) / "plan.json", Path(d) / "receipt.json"
            p.write_bytes(json.dumps(plan).encode())
            r.write_bytes(json.dumps(receipt).encode())
            pins = [sha256(x.read_bytes()).hexdigest() for x in (p, r)]

            def run(hashes):
                return subprocess.run([sys.executable, str(cli), str(p), str(r),
                                       "--expected-plan-sha256", hashes[0],
                                       "--expected-receipt-sha256", hashes[1]],
                                      capture_output=True, text=True)

            good = run(pins)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout)["plan_sha256"], pins[0])
            self.assertEqual(run(["0" * 64, pins[1]]).returncode, 2)
            r.write_bytes(b'{"rows":[],"rows":[]}')
            self.assertEqual(run(pins).returncode, 2)
            self.assertEqual(run([pins[0], sha256(r.read_bytes()).hexdigest()]).returncode, 2)
