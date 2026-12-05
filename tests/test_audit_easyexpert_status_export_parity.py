from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_easyexpert_status_export_parity import audit


def row(status="NORMAL", op="op-1", record="0001"):
    return {"operation_id": op, "record_id": record, "status": status}


def docs(native, tabular):
    return {"source": "NATIVE_VISIBLE", "rows": native}, {"source": "TABULAR_EXPORT", "rows": tabular}


class StatusParityTest(unittest.TestCase):
    def test_status_equality_never_imputes_missing(self):
        for a, b in product((None, "NORMAL", "NORMAL+A", "normal"), repeat=2):
            result = audit(*docs([row(a)], [row(b)]))
            expected = "HOLD" if None in (a, b) else "MATCH" if a == b else "CONTRADICTED"
            self.assertEqual(result["status"], expected)
        exported = row()
        del exported["status"]
        self.assertEqual(audit(*docs([row()], [exported]))["issues"][0]["reason"], "TABULAR_STATUS_UNKNOWN")

    def test_operation_key_and_unplanned_record_not_hidden_by_count(self):
        given = [row(op="op1"), row("SPECIAL", op="op2")]
        result = audit(*docs(given, given[::-1]))
        self.assertEqual((result["status"], result["matched"]), ("MATCH", 2))
        result = audit(*docs(given, [given[0], row(op="op2", record="001")]))
        self.assertEqual(result["status"], "CONTRADICTED")
        self.assertEqual({r["reason"] for r in result["issues"]},
                         {"MISSING_TABULAR_RECORD", "UNPLANNED_RECORD"})
        self.assertEqual(audit(*docs(given, []))["status"], "HOLD")

    def test_malformed_empty_source_wrong_roles_and_duplicates(self):
        for value in ("", " NORMAL", "A\nB", 0, False):
            with self.assertRaises(ValueError):
                audit(*docs([row()], [row(value)]))
        for a, b in (docs([], []), docs([row(), row()], [row()]), docs([row()], [row(), row()]),
                     ({"source": "TABULAR_EXPORT", "rows": [row()]}, docs([], [row()])[1])):
            with self.assertRaises(ValueError):
                audit(a, b)

    def test_cli_pins_and_exit_status(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d, name) for name in ("native", "tabular")]
            argv = [sys.executable, "-m", "tools.audit_easyexpert_status_export_parity", *map(str, paths)]
            for doc, path, kind in zip(docs([row()], [row(None)]), paths, ("native", "tabular")):
                data = json.dumps(doc).encode()
                path.write_bytes(data)
                argv.extend((f"--expected-{kind}-sha256", hashlib.sha256(data).hexdigest()))
            proc = subprocess.run(argv, capture_output=True)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(json.loads(proc.stdout)["status"], "HOLD")
            paths[1].write_bytes(paths[1].read_bytes() + b" ")
            self.assertEqual(subprocess.run(argv, capture_output=True).returncode, 2)
