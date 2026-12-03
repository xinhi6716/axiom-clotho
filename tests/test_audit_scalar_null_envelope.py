import itertools
import json
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from tools.audit_scalar_null_envelope import audit


TOOL = Path(__file__).resolve().parents[1] / "tools" / "audit_scalar_null_envelope.py"


def step(a=1, b=0, u=0, h=1, d=0, e=0, o=0):
    return dict(state_gain=a, drive_to_state_gain=b, drive_gap_upper=u,
                state_to_output_gain=h, drive_to_output_gain=d,
                measurement_error_upper=e, observed_output_gap=o)


def receipt(*steps, m="1/2", initial="1/8"):
    return dict(read_slope_lower=m, initial_read_gap_upper=initial, steps=list(steps))


class AuditScalarNullEnvelopeTest(unittest.TestCase):
    def test_initial_error_budget_and_pre_transition_order(self):
        report = audit(receipt(step(2, 1, "1/2", 1, 2, "1/4", "3/2"),
                               step(o="1001/1000")))
        self.assertEqual(report["initial_state_gap_upper"], "1/4")
        self.assertEqual(report["steps"][0]["model_output_gap_upper"], "5/4")
        self.assertEqual(report["steps"][0]["observable_gap_upper"], "3/2")
        self.assertEqual(report["steps"][0]["next_state_gap_upper"], "1")
        self.assertEqual(report["strict_overshoot_indices"], [1])

    def test_exact_attaining_affine_traces(self):
        for a, b, u, h, d, error in itertools.product((0, Fraction(1, 3), 2), repeat=6):
            # An actual two-arm synthetic affine pair, not just a bound formula.
            inputs = (u, 0)
            states = [Fraction(1, 4), Fraction(0)]
            rows = []
            expected = []
            for _ in range(2):
                next_states = [a*x + b*v for x, v in zip(states, inputs)]
                y1, y2 = [h*x + d*v for x, v in zip(states, inputs)]
                observed = y1 + error - y2
                expected.append((states[0]-states[1], y1-y2, observed,
                                 next_states[0]-next_states[1]))
                rows.append(step(*map(str, (a,b,u,h,d,error,observed))))
                states = next_states
            result = audit(receipt(*rows))
            got = [tuple(Fraction(r[k]) for k in (
                "state_gap_upper", "model_output_gap_upper", "observable_gap_upper",
                "next_state_gap_upper")) for r in result["steps"]]
            self.assertEqual(got, expected)
            self.assertEqual(result["strict_overshoot_indices"], [])

    def test_zero_read_bound_and_decimals(self):
        report = audit(receipt(step(0, 1, "0.50", 3, 0, "0.1", "0.10"),
                               step(o="0.5000000000000000001"), initial=0))
        self.assertEqual(report["strict_overshoot_indices"], [1])

    def test_invalid_and_unbounded_receipts(self):
        for obj in (receipt(step(), m=0), receipt(step(a=True)), receipt(step(b=-1)),
                    receipt(step(d=0.5)), receipt(step(e="1/0")), receipt(step(o="NaN")),
                    receipt(), receipt(*[step()]*513), receipt({}),
                    receipt(*[step(a=2**127)]*33)):
            with self.assertRaises(ValueError):
                audit(obj)

    def test_cli(self):
        good = subprocess.run([sys.executable, str(TOOL)],
                              input=json.dumps(receipt(step(o=1))), text=True,
                              capture_output=True, check=True)
        self.assertEqual(json.loads(good.stdout)["strict_overshoot_indices"], [0])
        bad = subprocess.run([sys.executable, str(TOOL)],
                             input='{"steps":[],"steps":[]}', text=True,
                             capture_output=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("duplicate JSON", bad.stderr)
