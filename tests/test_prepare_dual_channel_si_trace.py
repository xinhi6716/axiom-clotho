from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.prepare_dual_channel_si_trace import HEADER, normalize
from tools.audit_normalized_passive_polarity_pair import validated_values
from tools.prepare_tvi_csv_scan_receipt import parse_scan


def stream(*rows):
    return (",".join(HEADER) + "\n" + "".join(",".join(row) + "\n" for row in rows)).encode()


def sha(data):
    return sha256(data).hexdigest()


def row(sample, channel, tag, time_unit, value, unit, event="e", trigger="t", mode="avg"):
    return sample, event, trigger, mode, channel, tag, time_unit, value, unit


def plan(v, i):
    return {
        "voltage": {"channel": "V1", "orientation": 1, "sha256": sha(v)},
        "current": {"channel": "I1", "orientation": -1, "sha256": sha(i)},
        "samples": [{"sample_id": sid, "event_id": "e", "trigger_id": "t", "mode": "avg"}
                    for sid in ("01", "02")],
    }


def sample_values(report):
    return [(r["voltage"]["tag_s"], r["voltage"]["value_si"],
             r["current"]["tag_s"], r["current"]["value_si"], r["current_minus_voltage_tag_s"])
            for r in report["samples"]]


class DualChannel(unittest.TestCase):
    def setUp(self):
        self.v = stream(row("01", "V1", "10", "ns", "200", "mV"),
                        row("02", "V1", "30", "ns", "-200", "mV"))
        # Reordered source intentionally; only declared sample identity determines pairing.
        self.i = stream(row("02", "I1", "0.031", "µs", "2000", "nA"),
                        row("01", "I1", "0.011", "us", "-2000", "nA"))

    def test_equivalent_units_and_orientation_yield_identical_rationals(self):
        report = normalize(plan(self.v, self.i), self.v, self.i)
        vs = stream(row("01", "V1", "1e-8", "s", ".2", "V"),
                    row("02", "V1", "3e-8", "s", "-.2", "V"))
        ins = stream(row("01", "I1", "11e-9", "s", "-2e-6", "A"),
                     row("02", "I1", "31e-9", "s", "+2e-6", "A"))
        self.assertEqual(report["status"], "MATCHED")
        self.assertEqual(sample_values(report), sample_values(normalize(plan(vs, ins), vs, ins)))
        self.assertEqual(sample_values(report)[0],
                         ("1/100000000", "1/5", "11/1000000000", "1/500000", "1/1000000000"))
        self.assertEqual(sample_values(report)[1][1:4:2], ("-1/5", "-1/500000"))
        self.assertIn("NOT_PHYSICAL_SIMULTANEITY", report["scope"])

    def test_scan_unit_vocabulary_gives_identical_exact_signed_si(self):
        # Freeze the written accepted symbols independently of imported tables.
        # Use two scan receipts for skew instead of assuming same recorder time.
        raw_v = b"t,v,i\n1,-250.5,-31.25\n2,250.5,31.25\n"
        raw_i = b"t,v,i\n1.5,-250.5,-31.25\n2.5,250.5,31.25\n"
        for time_unit, v_unit, i_unit in product(
                ("s", "ms", "us", "µs", "μs", "ns"),
                ("V", "mV", "uV", "µV", "μV", "nV"),
                ("A", "mA", "uA", "µA", "μA", "nA", "pA")):
            with self.subTest(time=time_unit, voltage=v_unit, current=i_unit):
                scan_plan = {
                    "columns": {"time": "t", "voltage": "v", "current": "i"},
                    "units": {"time": time_unit, "voltage": v_unit, "current": i_unit},
                    "unit_evidence": "synthetic explicit recorder configuration",
                    "missing_current_tokens": [],
                }
                expected_v = parse_scan(scan_plan, raw_v)["rows"]
                expected_i = parse_scan(scan_plan, raw_i)["rows"]
                v = stream(row("01", "V1", "1", time_unit, "-250.5", v_unit),
                           row("02", "V1", "2", time_unit, "250.5", v_unit))
                i = stream(row("02", "I1", "2.5", time_unit, "31.25", i_unit),
                           row("01", "I1", "1.5", time_unit, "-31.25", i_unit))
                config = plan(v, i)
                config["current"]["orientation"] = 1
                result = normalize(config, v, i)
                self.assertEqual(result["status"], "MATCHED")
                for got, ev, ei in zip(result["samples"], expected_v, expected_i, strict=True):
                    self.assertEqual(got["voltage"], {"tag_s": ev["t_s"], "value_si": ev["v_v"],
                                     "source_time_unit": time_unit, "source_value_unit": v_unit})
                    self.assertEqual(got["current"], {"tag_s": ei["t_s"], "value_si": ei["i_a"],
                                     "source_time_unit": time_unit, "source_value_unit": i_unit})

    def test_new_units_do_not_permit_prefix_guessing_or_dimension_crossing(self):
        for side, values in (("V1", ("μA", "pA", "nv")), ("I1", ("nV", "μV", "pa"))):
            for unit in values:
                with self.subTest(side=side, unit=unit):
                    raw = stream(row("01", side, "1", "μs", "2", unit))
                    v, i = (raw, self.i) if side == "V1" else (self.v, raw)
                    with self.assertRaisesRegex(ValueError, "wrong-dimension"):
                        normalize(plan(v, i), v, i)

    def test_same_tag_cannot_rescue_mismatched_trigger_mode_event_or_channel(self):
        for change in ({"trigger": "other"}, {"event": "other"}, {"mode": "point"}):
            bad = stream(row("01", "I1", "10", "ns", "-2", "µA", **change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "mismatch"):
                normalize(plan(self.v, bad), self.v, bad)
        bad = stream(row("01", "V1", "10", "ns", "-2", "µA"))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            normalize(plan(self.v, bad), self.v, bad)

    def test_missing_retained_and_never_nearest_joined(self):
        i = stream(row("02", "I1", "10", "ns", "-2", "µA"))
        result = normalize(plan(self.v, i), self.v, i)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["matched_samples"], 1)
        first, second = result["samples"]
        self.assertEqual((first["status"], first["current"], first["current_minus_voltage_tag_s"]),
                         ("MISSING_CURRENT", None, None))
        self.assertEqual(second["current_minus_voltage_tag_s"], "-1/50000000")
        both = normalize(plan(stream(), stream()), stream(), stream())
        self.assertTrue(all(r["status"] == "MISSING_BOTH" for r in both["samples"]))

    def test_order_uses_frozen_roster_not_file_order(self):
        mode = "STRICT_INCREASING_WITHIN_EVENT_TRIGGER_MODE"
        reset = stream(row("02", "I1", "0.01", "us", "2", "uA"),
                       row("01", "I1", "11", "ns", "2", "uA"))
        p = dict(plan(self.v, reset), tag_order=mode)
        self.assertEqual(normalize(plan(self.v, reset), self.v, reset)["status"], "MATCHED")
        out = normalize(p, self.v, reset)
        self.assertEqual(out["matched_samples"], 2)
        self.assertEqual(out["status"], "HOLD")
        with self.assertRaisesRegex(ValueError, "HOLD cannot be used"):
            validated_values(dict(out, plan_sha256="a"*64))
        with self.assertRaisesRegex(ValueError, "inconsistent.*diagnostics"):
            validated_values(dict(out, plan_sha256="a"*64, tag_order_violations=[]))
        self.assertEqual(out["tag_order_violations"], [
            {"role": "current", "previous_sample_id": "01", "sample_id": "02",
             "reason": "NON_INCREASING_RECORDED_TAG"},
        ])
        p = dict(plan(self.v, self.i), tag_order=mode)
        good = normalize(p, self.v, self.i)
        self.assertEqual(good["tag_order_status"], "MATCHED_RECORDED_ORDER")
        self.assertEqual(len(validated_values(dict(good, plan_sha256="a"*64))), 2)
        self.assertNotIn("tag_order_status", normalize(plan(self.v, self.i), self.v, self.i))
        p["tag_order"] = None
        with self.assertRaisesRegex(ValueError, "unknown frozen tag order"):
            normalize(p, self.v, self.i)

    def test_order_never_compares_different_triggers_or_calls_missing_pass(self):
        mode = "STRICT_INCREASING_WITHIN_EVENT_TRIGGER_MODE"
        v = stream(row("01", "V1", "12", "ns", "1", "V"),
                   row("02", "V1", "0", "ns", "1", "V", trigger="t2"))
        i = stream(row("02", "I1", "0", "ns", "2", "uA", trigger="t2"),
                   row("01", "I1", "11", "ns", "2", "uA"))
        p = dict(plan(v, i), tag_order=mode)
        p["samples"][1]["trigger_id"] = "t2"
        self.assertEqual(normalize(p, v, i)["tag_order_status"], "MATCHED_RECORDED_ORDER")
        i = stream()
        p["current"]["sha256"] = sha(i)
        out = normalize(p, v, i)
        self.assertEqual(out["tag_order_status"], "HOLD_MISSING_SAMPLES")
        self.assertEqual(validated_values(dict(out, plan_sha256="a"*64)), {"01": None, "02": None})
        self.assertEqual(out["tag_order_violations"], [])

    def test_wrong_dimension_case_false_polarity_and_duplicate_names_reject(self):
        for unit in ("NV", "V", "na", ""):
            bad = stream(row("01", "I1", "10", "ns", "2", unit))
            with self.assertRaisesRegex(ValueError, "wrong-dimension"):
                normalize(plan(self.v, bad), self.v, bad)
        one = row("01", "I1", "10", "ns", "2", "uA")
        for bad in (stream(one, one), stream(row("1", "I1", "10", "ns", "2", "uA"))):
            with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
                normalize(plan(self.v, bad), self.v, bad)
        p = deepcopy(plan(self.v, self.i))
        p["current"]["orientation"] = True
        with self.assertRaisesRegex(ValueError, "orientation"):
            normalize(p, self.v, self.i)

    def test_cli_external_pins_and_frozen_internal_hashes(self):
        hold = stream()
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / name for name in ("plan.json", "v.csv", "i.csv")]
            raw = [json.dumps(plan(self.v, hold)).encode(), self.v, hold]
            for path, data in zip(files, raw, strict=True):
                path.write_bytes(data)
            cmd = [sys.executable, "-m", "tools.prepare_dual_channel_si_trace", *map(str, files)]
            for kind, data in zip(("plan", "voltage", "current"), raw, strict=True):
                cmd += [f"--expected-{kind}-sha256", sha(data)]
            good = subprocess.run(cmd, capture_output=True)
            self.assertEqual(good.returncode, 1, good.stderr)
            self.assertEqual(json.loads(good.stdout)["status"], "HOLD")
            files[-1].write_bytes(self.i)
            bad_external = subprocess.run(cmd, capture_output=True)
            self.assertEqual(bad_external.returncode, 2)
            self.assertIn(b"external SHA-256", bad_external.stderr)
            cmd[-1] = sha(self.i)
            bad_internal = subprocess.run(cmd, capture_output=True)
            self.assertEqual(bad_internal.returncode, 2)
            self.assertIn(b"frozen plan SHA-256", bad_internal.stderr)
            self.assertEqual(bad_internal.stdout, b"")


if __name__ == "__main__":
    unittest.main()
