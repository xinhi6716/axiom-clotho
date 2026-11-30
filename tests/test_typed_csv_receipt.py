from copy import deepcopy
import csv
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from groupbench.phase_integrity import audit_typed_csv_receipt as audit


COLUMNS = [
    {"role": "frequency", "unit": "Hz", "occurrence": "1", "nullable": False},
    {"role": "real", "unit": "MΩ", "occurrence": "1", "nullable": True},
    {"role": "imag", "unit": "MΩ", "occurrence": "1", "nullable": False},
]
HEADER = "frequency|Hz|1,real|MΩ|1,imag|MΩ|1"


def make(raw, **options):
    return {"schema_version": 1, "sha256": sha256(raw).hexdigest(),
            "delimiter": ",", "line_ending": "lf", "header_mode": "typed",
            "null_token": "", "columns": deepcopy(COLUMNS), **options}


def manifest(plan):
    return {k: deepcopy(plan[k]) for k in ("schema_version", "sha256", "columns")}


class TypedColumnReceiptTests(unittest.TestCase):
    def test_literal_header_not_numeric_and_private_fail_location(self):
        raw = (HEADER + '\n9,,"token,not numeric"\n10,value,"a""b"').encode()
        p = make(raw)
        report = audit(p, raw)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["schema_evidence"], "literal_typed_header")
        self.assertEqual((report["rows_checked"], report["null_slots"]), (2, 1))
        self.assertFalse(report["independent_semantics_verified"])
        self.assertNotIn("token", json.dumps(report))
        p["columns"][1]["unit"] = "mΩ"
        self.assertEqual(audit(p, raw)["column"], 2)
        self.assertEqual(audit(p, raw)["reason"], "ordered_header_mismatch")
        self.assertEqual(audit(p, raw + b"\n")["reason"], "digest_mismatch")

    def test_headerless_gate_and_replica_semantics(self):
        raw = b"1,2,3\n"
        plan = make(raw, header_mode="headerless")
        desc = manifest(plan)
        self.assertEqual(audit(plan, raw)["reason"], "column_evidence_missing")
        yes = audit(plan, raw, declared_manifest=desc)
        self.assertEqual((yes["reason"], yes["schema_evidence"]),
                         ("structural_agreement", "caller_declared_exact_byte_manifest"))
        self.assertFalse(yes["independent_semantics_verified"])
        desc["sha256"] = sha256(b"another asset").hexdigest()
        self.assertEqual(audit(plan, raw, declared_manifest=desc)["reason"],
                         "column_manifest_digest_mismatch")
        desc = manifest(plan)
        desc["columns"].reverse()
        no = audit(plan, raw, declared_manifest=desc)
        self.assertEqual((no["reason"], no["column"]), ("ordered_manifest_mismatch", 1))
        for replacement in ("frequency", "real"):
            bad = manifest(plan)
            bad["columns"][2]["role"] = replacement
            with self.assertRaisesRegex(ValueError, "unambiguous"):
                audit(plan, raw, declared_manifest=bad)
        desc = manifest(plan)
        desc["columns"][2]["role"] = "real"
        desc["columns"][2]["occurrence"] = "2"
        self.assertEqual(audit(plan, raw, declared_manifest=desc)["reason"],
                         "ordered_manifest_mismatch")

    def test_width_and_strict_csv_state_rejections(self):
        for row, reason in (
            ('1,2', "row_width_mismatch"), ('1,2,3,', "row_width_mismatch"),
            ('1,2,3\r\n', "invalid_csv_record"), ('1,,', "null_policy_mismatch"),
            ('1,a"b,3', "invalid_csv_record"), ('1,"b" x,3', "invalid_csv_record"),
            ('1,"line\nnext",3', "invalid_csv_record"), ('1,"unclosed,3', "invalid_csv_record"),
            ('1,b,3\n\n', "invalid_csv_record"),
        ):
            raw = (HEADER + "\n" + row).encode()
            result = audit(make(raw), raw)
            with self.subTest(row=row):
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result["physical_row"], 3 if row.endswith("\n\n") else 2)
        for raw, reason in (
            (b"\xff", "invalid_utf8"), (b"\xef\xbb\xbf1,2,3", "invalid_utf8_bom"),
            (b"1,2,3\x00", "invalid_nul"), (HEADER.encode(), "no_data_rows"),
            (b"", "no_data_rows"),
        ):
            self.assertEqual(audit(make(raw), raw)["reason"], reason)

    def test_explicit_null_and_trailing_slot_preserved(self):
        cols = deepcopy(COLUMNS)
        cols[2]["nullable"] = True
        for raw, status, rows, nulls in (
            ((HEADER + '\n1,2,').encode(), "pass", 1, 1),
            ((HEADER + '\n1,2').encode(), "hold", 0, 0),
        ):
            r = audit(make(raw, columns=cols), raw)
            self.assertEqual((r["status"], r["rows_checked"], r["null_slots"]),
                             (status, rows, nulls))
        for row, reason in (("1,NA,3", "structural_agreement"), ("1,,3", "null_policy_mismatch"),
                            ("NA,2,3", "null_policy_mismatch"), ('1," NA",3', "structural_agreement")):
            raw = (HEADER + "\n" + row).encode()
            self.assertEqual(audit(make(raw, null_token="NA"), raw)["reason"], reason)
        raw = (HEADER + "\n1,,\n").encode()
        failed = audit(make(raw), raw)
        self.assertEqual((failed["rows_checked"], failed["null_slots"], failed["column"]), (0,0,3))

    def test_generated_literal_schema_oracle(self):
        checked = 0
        for delimiter, line_end, order, fields, null_token in itertools.product(
            (",", ";", "\t"), ("lf", "crlf"), itertools.permutations(range(3)),
            itertools.product(("x", "", "NA", 'a";,\tb'), repeat=3), ("", "NA"),
        ):
            out = io.StringIO(newline="")
            writer = csv.writer(out, delimiter=delimiter, lineterminator="\n" if line_end == "lf" else "\r\n")
            expected = tuple("|".join(COLUMNS[i][k] for k in ("role", "unit", "occurrence"))
                             for i in range(3))
            writer.writerow([expected[i] for i in order])
            writer.writerow(fields)
            raw = out.getvalue().encode()
            report = audit(make(raw, delimiter=delimiter, line_ending=line_end,
                                null_token=null_token), raw)
            if order != (0, 1, 2):
                self.assertEqual(report["reason"], "ordered_header_mismatch")
                self.assertEqual(report["column"], next(i + 1 for i, j in enumerate(order) if i != j))
            else:
                nulls = {i for i, value in enumerate(fields) if value == null_token}
                unknown = {i for i, value in enumerate(fields) if not value and null_token}
                bad = (nulls - {1}) | unknown
                if bad:
                    self.assertEqual(report["reason"], "null_policy_mismatch")
                    self.assertEqual(report["column"], min(bad) + 1)
                else:
                    self.assertEqual(report["reason"], "structural_agreement")
                    self.assertEqual(report["null_slots"], len(nulls))
            checked += 1
        self.assertEqual(checked, 4608)

    def test_cli_preserves_private_data_and_old_exit_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, f, m = (Path(tmp)/n for n in ("plan.json", "export.csv", "manifest.json"))
            raw = b"1,private payload,3\n"
            plan = make(raw, header_mode="headerless")
            p.write_text(json.dumps(plan), encoding="utf-8")
            f.write_bytes(raw)
            m.write_text(json.dumps(manifest(plan)), encoding="utf-8")
            cmd = [sys.executable, "-m", "groupbench.phase_integrity", str(p), str(f), "--typed-csv"]
            run = lambda args: subprocess.run(args, capture_output=True, text=True)
            miss = run(cmd)
            self.assertEqual(miss.returncode, 1, miss.stderr)
            self.assertEqual(json.loads(miss.stdout)["reason"], "column_evidence_missing")
            full = cmd + ["--column-manifest", str(m)]
            ok = run(full)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertNotIn("private payload", ok.stdout)
            f.write_bytes(raw + b" ")
            self.assertEqual(json.loads(run(full).stdout)["reason"], "digest_mismatch")
            m.write_text("{}", encoding="utf-8")
            err = run(full)
            self.assertEqual((err.returncode, err.stdout), (2, ""))


if __name__ == "__main__":
    unittest.main()
