from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tools.prepare_tvi_csv_scan_receipt import parse_scan


PLAN = {
    "columns": {"time": "CH2 Time", "voltage": "CH2 Voltage", "current": "CH2 Current"},
    "units": {"time": "ms", "voltage": "mV", "current": "µA"},
    "unit_evidence": "pinned cited instrument configuration",
    "missing_current_tokens": ["", "MASK"],
}
SYNTHETIC = (
    'Note,CH2 Current,CH2 Time,CH2 Voltage\r\n'
    '"multi\r\nline",-2.5e0,0,250\r\n'
    'next,MASK,1.5,-2e3\r\n'
    'tail,+1.25,.25e1,1e1\r\n'
).encode("utf-8-sig")


class ScanReceipt(unittest.TestCase):
    def test_exact_signed_si_and_physical_line_provenance(self):
        out = parse_scan(PLAN, SYNTHETIC)
        self.assertEqual(out["rows"], [
            {"line_start": 2, "line_end": 3, "t_s": "0", "v_v": "1/4", "i_a": "-1/400000"},
            {"line_start": 4, "line_end": 4, "t_s": "3/2000", "v_v": "-2", "i_a": None},
            {"line_start": 5, "line_end": 5, "t_s": "1/400", "v_v": "1/100", "i_a": "1/800000"},
        ])
        self.assertEqual(out["csv_sha256"], sha256(SYNTHETIC).hexdigest())
        self.assertEqual(out["source_units"], PLAN["units"])

    def test_bad_time_and_current_rejected_at_physical_line(self):
        for new, msg in ((b'next,MASK,0,', "strictly increase"),
                         (b'next,MASK,-1,', "strictly increase"),
                         (b'next,MASK,,', "bounded finite decimal"),
                         (b'next,NaN,1.5,', "bounded finite decimal"),
                         (b'next,1e999,1.5,', "bounded finite decimal")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, f"line 4:.*{msg}"):
                parse_scan(PLAN, SYNTHETIC.replace(b'next,MASK,1.5,', new))

    def test_missing_not_accepted_by_default_or_numeric_token_override(self):
        p = deepcopy(PLAN)
        p["missing_current_tokens"] = []
        with self.assertRaisesRegex(ValueError, "line 4"):
            parse_scan(p, SYNTHETIC)
        for tokens in (["0"], ["0e999"], ["MASK", "MASK"], [None]):
            p["missing_current_tokens"] = tokens
            with self.subTest(tokens=tokens), self.assertRaisesRegex(ValueError, "tokens"):
                parse_scan(p, SYNTHETIC)

    def test_separate_declared_masks_from_disallowed_overflow_inventory(self):
        fixture = SYNTHETIC.replace(b'tail,+1.25,', b'tail,OVER,')
        plan = deepcopy(PLAN)
        plan["missing_current_tokens"].append("OVER")
        baseline = parse_scan(plan, fixture)
        self.assertEqual(baseline["missing_current_token_counts"], {"": 0, "MASK": 1, "OVER": 1})
        self.assertIsNone(baseline["missing_current_max_counts"])
        cap = {"": 0, "MASK": 1, "OVER": 0}
        plan["missing_current_max_counts"] = cap
        with self.assertRaisesRegex(ValueError, "line 5: missing-current cap exceeded.*OVER"):
            parse_scan(plan, fixture)
        allowed = parse_scan(plan, SYNTHETIC)
        self.assertEqual(allowed["missing_current_token_counts"], {"": 0, "MASK": 1, "OVER": 0})
        self.assertEqual(allowed["missing_current_max_counts"], cap)
        cap["MASK"] = 0
        with self.assertRaisesRegex(ValueError, "line 4: missing-current cap exceeded.*MASK"):
            parse_scan(plan, SYNTHETIC)

    def test_missing_current_caps_cannot_silently_omit_tokens_or_use_boolean(self):
        for caps in (None, {"MASK": 1}, {"": 0, "MASK": True},
                     {"": 0, "MASK": -1}, {"": 0, "MASK": 1, "UNDECLARED": 0}):
            with self.subTest(caps=caps), self.assertRaisesRegex(ValueError, "one bounded nonnegative"):
                parse_scan(dict(PLAN, missing_current_max_counts=caps), SYNTHETIC)

    def test_invalid_schema_and_headers(self):
        for k, v in (("units", {"time": "V", "voltage": "mV", "current": "µA"}),
                     ("unit_evidence", " "), ("columns", dict.fromkeys(PLAN["columns"], "X"))):
            p = dict(PLAN, **{k: v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                parse_scan(p, SYNTHETIC)
        for raw in (SYNTHETIC.replace(b'Note,', b'CH2 Time,', 1),
                    SYNTHETIC.replace(b'CH2 Voltage', b'Volts', 1),
                    SYNTHETIC + b'\r\n', SYNTHETIC + b'bad\0row',
                    b'CH2 Current,CH2 Time,CH2 Voltage\n"unterminated'):
            with self.subTest(raw_size=len(raw)), self.assertRaises(ValueError):
                parse_scan(PLAN, raw)

    def test_real_cli_pins_plan_and_raw_and_rejects_duplicate_json_keys(self):
        cli = Path(__file__).resolve().parents[1] / "tools/prepare_tvi_csv_scan_receipt.py"
        with TemporaryDirectory() as d:
            plan, raw = Path(d) / "plan.json", Path(d) / "scan.csv"
            doc = json.dumps(PLAN).encode("ascii")
            plan.write_bytes(doc)
            raw.write_bytes(SYNTHETIC)
            ph, rh = sha256(doc).hexdigest(), sha256(SYNTHETIC).hexdigest()
            def run(p=ph, r=rh):
                return subprocess.run([sys.executable, str(cli), str(plan), str(raw),
                                       "--expected-plan-sha256", p, "--expected-csv-sha256", r],
                                      capture_output=True, text=True)

            ok = run()
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["plan_sha256"], ph)
            for result in (run(p="0" * 64), run(r="0" * 64)):
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("SHA-256 mismatch", result.stderr)
            dup = b'{"columns":{},"columns":{}}'
            plan.write_bytes(dup)
            result = run(p=sha256(dup).hexdigest())
            self.assertEqual(result.returncode, 2)
            self.assertIn("duplicate", result.stderr.lower())


if __name__ == "__main__":
    unittest.main()
