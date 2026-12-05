from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.predict_curve_local_support import predict


TOOL = Path(__file__).resolve().parents[1] / "tools" / "predict_curve_local_support.py"


def fixture():
    return (
        {"features": [{"name": "x", "scale": 2}], "radius": 1, "k": 2,
         "grid": [{"branch": "up", "voltage": 1}, {"branch": "down", "voltage": 1},
                  {"branch": "down", "voltage": 0}]},
        {"rows": [{"device_id": "c", "x": [-2], "y": [99, -5, 100]},
                  {"device_id": "a", "x": [2], "y": [3, None, None]},
                  {"device_id": "b", "x": [0], "y": [1, -1, None]},
                  {"device_id": "far", "x": [3], "y": [-7, 9, 8]}]},
        {"rows": [{"device_id": "new", "x": [0]}]},
    )


class LocalMaskedCurve(TestCase):
    def test_per_branch_and_coordinate_support(self):
        plan, train, queries = fixture()
        out = predict(plan, train, queries)
        self.assertEqual([(x["branch"], x["voltage_exact"]) for x in out["grid"]],
                         [("up", "1"), ("down", "1"), ("down", "0")])
        c = out["predictions"][0]["curve"]
        # Equal standardized distance: a wins over c when observed (first target
        # median), but c is substituted for masked a in the second target.
        self.assertEqual([x["prediction"] for x in c], [2.0, -3.0, None])
        self.assertEqual([x["observed_local_devices"] for x in c], [3, 2, 1])
        self.assertEqual([x["kth_distance_squared"] for x in c], ["1", "1", None])
        self.assertEqual(c[2]["status"], "INSUFFICIENT_LOCAL_SUPPORT")
        train["rows"].reverse()
        self.assertEqual(out, predict(plan, train, queries))

    def test_frozen_tie_policy_uses_all_at_k_and_is_invariant_to_id_relabeling(self):
        plan, train, queries = fixture()
        legacy = predict(plan, train, queries)
        self.assertEqual(legacy["predictions"][0]["curve"][0]["prediction_exact"], "2")
        renamed = deepcopy(train)
        renamed["rows"][0]["device_id"], renamed["rows"][1]["device_id"] = "a", "c"
        self.assertEqual(predict(plan, renamed, queries)["predictions"][0]["curve"][0]["prediction_exact"], "50")
        plan["tie_policy"] = "include_all_at_k"
        a = predict(plan, train, queries)
        renamed["rows"].reverse()
        self.assertEqual(a, predict(plan, renamed, queries))
        self.assertEqual(a["tie_policy"], "include_all_at_k")
        c = a["predictions"][0]["curve"]
        self.assertEqual([x["prediction_exact"] for x in c], ["3", "-3", None])
        self.assertEqual([x["used_local_devices"] for x in c], [3, 2, 0])
        self.assertEqual([x["kth_distance_squared"] for x in c], ["1", "1", None])

    def test_opt_in_tie_policy_does_not_use_devices_beyond_the_kth_distance(self):
        plan, train, queries = fixture()
        plan.update(k=1, radius=8, tie_policy="include_all_at_k")
        c = predict(plan, train, queries)["predictions"][0]["curve"]
        self.assertEqual([x["prediction_exact"] for x in c], ["1", "-1", "100"])
        self.assertEqual([x["used_local_devices"] for x in c], [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "tie policy"):
            predict({**plan, "tie_policy": "unfrozen-fallback"}, train, queries)

    def test_exact_radius_is_inclusive_and_zero_is_observed(self):
        plan, train, queries = fixture()
        plan["features"] = [{"name": "x", "scale": Decimal(".3")}]
        plan["radius"], plan["k"] = Decimal(".1"), 1
        train["rows"] = [{"device_id": "a", "x": [Decimal(".03")], "y": [0, None, 1]},
                         {"device_id": "b", "x": [Decimal(".03000000000000000000000000001")],
                          "y": [9, 9, 9]}]
        c = predict(plan, train, queries)["predictions"][0]["curve"]
        self.assertEqual([x["prediction"] for x in c], [0.0, None, 1.0])
        self.assertEqual(c[0]["kth_distance_squared"], "1/100")

    def test_exact_grid_prep_interchange_and_reject_unbounded_numbers(self):
        plan, train, queries = fixture()
        plan["features"][0]["scale"] = "1/3"
        plan["radius"] = "1.0"
        plan["grid"][0]["voltage"] = "1/7"
        train["rows"] = [{"device_id": "a", "x": ["1/3"], "y": ["1/5", None, None]},
                         {"device_id": "b", "x": ["-1/3"], "y": ["3/7", None, None]}]
        res = predict(plan, train, queries)
        self.assertEqual(res["grid"][0]["voltage_exact"], "1/7")
        c = res["predictions"][0]["curve"][0]
        self.assertEqual(c["prediction_exact"], "11/35")
        self.assertEqual(c["kth_distance_squared"], "1")
        for invalid in ["1/" + "9"*32, "1/0", "NaN", " " + "1", "1e999"]:
            train["rows"][0]["y"][0] = invalid
            with self.assertRaises(ValueError):
                predict(plan, train, queries)

    def test_two_dimensional_standardization_and_odd_median(self):
        plan, train, queries = fixture()
        plan["features"] += [{"name": "z", "scale": 4}]
        plan["k"] = 3
        queries["rows"][0]["x"] += [0]
        for row, z in zip(train["rows"], [0, 0, -3, 0]):
            row["x"].append(z)
        c = predict(plan, train, queries)["predictions"][0]["curve"]
        self.assertEqual(c[0]["prediction"], 3.0)
        self.assertEqual(c[0]["kth_distance_squared"], "1")
        self.assertIsNone(c[1]["prediction"])

    def test_far_queries_abstain_without_nearest_fallback(self):
        plan, train, queries = fixture()
        queries["rows"][0]["x"] = [100]
        c = predict(plan, train, queries)["predictions"][0]["curve"]
        self.assertTrue(all(x["prediction"] is None and x["observed_local_devices"] == 0 for x in c))

    def test_prohibit_duplicate_ids_query_truth_and_bad_grid(self):
        plan, train, queries = fixture()
        bad = deepcopy(queries)
        bad["rows"][0]["y"] = [0, 0, 0]
        with self.assertRaisesRegex(ValueError, "query fields"):
            predict(plan, train, bad)
        bad = deepcopy(queries)
        bad["rows"][0]["device_id"] = "a"
        with self.assertRaisesRegex(ValueError, "training and queries"):
            predict(plan, train, bad)
        bad = deepcopy(train)
        bad["rows"].append(bad["rows"][0])
        with self.assertRaisesRegex(ValueError, "duplicate canonical"):
            predict(plan, bad, queries)
        bad = deepcopy(plan)
        bad["grid"][1] = deepcopy(bad["grid"][0])
        with self.assertRaisesRegex(ValueError, "duplicate branch"):
            predict(bad, train, queries)

    def test_no_nan_infinite_or_too_large_decimals(self):
        plan, train, queries = fixture()
        for value in [Decimal("NaN"), Decimal("Infinity"), Decimal("1e10001"), Decimal("1e-10001"), True]:
            bad = deepcopy(queries)
            bad["rows"][0]["x"] = [value]
            with self.assertRaises(ValueError):
                predict(plan, train, bad)

    def test_small_mask_combinations_against_naive_reference(self):
        plan, train, queries = fixture()
        for masked in product([False, True], repeat=4):
            for k in range(1, 5):
                for q in [-2, 0, 2]:
                    plan["k"], queries["rows"][0]["x"] = k, [q]
                    for i, row in enumerate(train["rows"]):
                        row["y"] = [None if masked[i] else 10*i, None, None]
                    ranked = sorted((abs(row["x"][0]-q), row["device_id"], row["y"][0])
                                    for row in train["rows"] if row["y"][0] is not None
                                    and abs(row["x"][0]-q) <= 2)
                    est = predict(plan, train, queries)["predictions"][0]["curve"][0]
                    self.assertEqual(est["observed_local_devices"], len(ranked))
                    if len(ranked) < k:
                        self.assertIsNone(est["prediction"])
                    else:
                        s = sorted(v for _, _, v in ranked[:k])
                        self.assertEqual(est["prediction"], (s[(k-1)//2]+s[k//2])/2)

    def test_real_cli_pins_all_inputs(self):
        with TemporaryDirectory() as tmp:
            docs = fixture()
            args = [sys.executable, str(TOOL)]
            pin_args = []
            for name, doc in zip(("plan", "train", "queries"), docs):
                p = Path(tmp, name)
                raw = json.dumps(doc).encode("utf-8")
                p.write_bytes(raw)
                args.append(str(p))
                pin_args += [f"--expected-{name}-sha256", sha256(raw).hexdigest()]
            run = subprocess.run(args + pin_args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["queries_sha256"], pin_args[-1])
            p.write_bytes(p.read_bytes()+b" ")
            run = subprocess.run(args + pin_args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("pin does not match", run.stderr)
            raw = b'{"rows":[{"device_id":"new","x":[1e9999999999999999999999999]}]}'
            p.write_bytes(raw)
            pin_args[-1] = sha256(raw).hexdigest()
            run = subprocess.run(args + pin_args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn("invalid bounded decimal", run.stderr)
            self.assertNotIn("Traceback", run.stderr)
