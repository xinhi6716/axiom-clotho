from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.audit_switch_process_stochastic_order import audit


FILE = Path(__file__).resolve().parents[1] / "tools" / "audit_switch_process_stochastic_order.py"


def docs(rows, direction="EARLIER", hours=(1, 2)):
    a = json.dumps({"anchors": [
        {"process_value": x, "pmf": p} for x, p in rows
    ]}).encode()
    p = json.dumps({"horizons": list(hours), "expected_direction": direction}).encode()
    return a, p


def invoke(rows, direction="EARLIER", hours=(1, 2)):
    a, p = docs(rows, direction, hours)
    return audit(a, p, expected_artifact_sha256=sha256(a).hexdigest(),
                 expected_policy_sha256=sha256(p).hexdigest())


class StochasticOrder(unittest.TestCase):
    def test_crossing_requires_both_signed_horizon_witnesses(self):
        r = invoke([(0, ["1/3", "1/3", "1/3"]), (4, ["1/2", 0, "1/2"])])
        self.assertEqual(r["status"], "ORDER_CONTRADICTED")
        pair = r["adjacent_checks"][0]
        self.assertEqual(pair["observed_order"], "CDF_CROSSING")
        self.assertEqual(pair["positive_witness"], {
            "horizon_index": 0, "horizon": "1", "cdf_right_minus_left": "1/6"})
        self.assertEqual(pair["negative_witness"], {
            "horizon_index": 1, "horizon": "2", "cdf_right_minus_left": "-1/6"})

    def test_full_order_reversed_and_tie(self):
        examples = [(0, [0, 0, 1]), (1, [0, 0, 1]), (2, ["1/2", 0, "1/2"])]
        self.assertEqual(invoke(examples)["status"], "ORDER_CERTIFIED")
        self.assertEqual(invoke(examples, "LATER")["status"], "ORDER_CONTRADICTED")
        self.assertTrue(invoke(examples[:2])["all_adjacent_pairs_tied"])
        self.assertEqual(invoke(examples)["adjacent_checks"][1]["observed_order"], "RIGHT_EARLIER")

    def test_full_artifact_support_barriers_and_maximum_gap(self):
        a, p = docs([(0, [0,0,1]), (2, None), (4, [1,0,0])])
        doc = json.loads(a)
        doc.update(horizons=[1,2],process_unit="V",pooled_pmf=[0,1,0],
                   fallback="ABSTAIN",max_anchor_gap=3,training_roster_canonical_sha256="0"*64)
        def run():
            a=json.dumps(doc).encode()
            return audit(a,p,expected_artifact_sha256=sha256(a).hexdigest(),
                        expected_policy_sha256=sha256(p).hexdigest())
        self.assertEqual(run()["status"],"HOLD_UNSUPPORTED_ADJACENCY")
        doc["anchors"].pop(1)
        self.assertEqual(run()["status"],"HOLD_UNSUPPORTED_ADJACENCY")
        doc["max_anchor_gap"]=4
        self.assertEqual(run()["status"],"ORDER_CERTIFIED")
        doc["horizons"]=[1,3]
        with self.assertRaisesRegex(ValueError,"horizon grids differ"):
            run()

    def test_malformed_process_alias_and_horizon_and_tail(self):
        for inputs, hours in [
            ([(0, [0, 0, 1]), ("0/3", [0, 1, 0])], (1, 2)),
            ([(0, [0, 1]), (1, [0, 1])], (1, 2)),
            ([(0, [1, 1, -1]), (1, [0, 1, 0])], (1, 2)),
            ([(0, [0, 1, 0]), (1, [1, 0, 0])], (2, 1)),
        ]:
            with self.subTest(inputs=inputs, hours=hours), self.assertRaises(ValueError):
                invoke(inputs, hours=hours)

    def test_independent_probability_within_interpolated_subinterval(self):
        rng = random.Random(411)
        for _ in range(650):
            sizes = [rng.randint(0, 9) for _ in range(10)]
            a, b = sizes[:5], sizes[5:]
            a[0] += 1
            b[0] += 1
            q = [F(k, sum(a)) for k in a]
            r = [F(k, sum(b)) for k in b]
            raw = [(0, list(map(str, q))), (1, list(map(str, r)))]
            result = invoke(raw, hours=(1, 2, 3, 4))
            # Independent oracle sums per-bin convex probabilities in the
            # interior rather than comparing the two endpoint CDF scans.
            lowers = [sum(F(3, 4)*q[i]+F(1, 4)*r[i] for i in range(h+1))
                      for h in range(4)]
            uppers = [sum(F(1, 4)*q[i]+F(3, 4)*r[i] for i in range(h+1))
                      for h in range(4)]
            self.assertEqual(result["status"] == "ORDER_CERTIFIED",
                             all(a <= b for a, b in zip(lowers, uppers)))
            self.assertEqual(result["adjacent_checks"][0]["cdf_right_minus_left"],
                             [str(2*(b-a)) for a,b in zip(lowers,uppers)])

    def test_cli_both_pins_and_contradiction(self):
        a, p = docs([(0, [0, 1, 0]), (1, [0, 0, 1])])
        with TemporaryDirectory() as f:
            art, pol = Path(f)/"art.json", Path(f)/"pol.json"
            art.write_bytes(a)
            pol.write_bytes(p)
            cmd = [sys.executable, str(FILE), str(art), str(pol),
                   "--expected-artifact-sha256", sha256(a).hexdigest(),
                   "--expected-policy-sha256", sha256(p).hexdigest()]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "ORDER_CONTRADICTED")
            pol.write_bytes(p+b" ")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)


if __name__ == "__main__":
    unittest.main()
