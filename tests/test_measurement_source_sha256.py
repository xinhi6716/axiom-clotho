import codecs
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.normalize_iv_csv import open_measurement_text


TOOLS = Path(__file__).resolve().parents[1] / "tools"
PLAIN = "V,I,Flag\r\n1,2,A\r\n"
TAGGED = "Data Name,V,I,Flag\r\nData Unit,V,A,\r\nData Value,1,2,A\r\n"


class FrozenMeasurementSourceTests(unittest.TestCase):
    def test_three_clis_accept_frozen_bytes_and_reject_edited_valid_source(self):
        for tool, content, mode in (
                ("normalize_iv_csv.py", PLAIN, "plain"),
                ("normalize_easyexpert_iv.py", TAGGED, "tagged"),
                ("read_easyexpert_tagged.py", TAGGED, "audit")):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as tmp:
                source, output = Path(tmp, "source.csv"), Path(tmp, "out.csv")
                raw = codecs.BOM_UTF16_BE + content.encode("utf-16-be")
                source.write_bytes(raw)
                digest = hashlib.sha256(raw).hexdigest()
                cmd = [sys.executable, str(TOOLS / tool), str(source)]
                if mode != "audit":
                    cmd += [str(output), "--voltage", "V", "--current", "I", "--status", "Flag"]
                if mode == "plain":
                    cmd += ["--voltage-unit", "V", "--current-unit", "A"]
                cmd += ["--delimiter", "comma"]
                good = subprocess.run(cmd + ["--source-sha256", digest.upper()], capture_output=True)
                self.assertEqual(good.returncode, 0, good.stderr)
                if mode == "audit":
                    self.assertIn(b'"values": ["1", "2", "A"]', good.stdout)
                else:
                    self.assertIn(b"0,1,2,A", output.read_bytes())
                    output.unlink()
                # A valid reserialization yields the same cells but a different
                # artifact; the unpinned workflow accepts it and the pin should not.
                source.write_text(content.replace("\r\n", "\n"), encoding="utf-8")
                bad = subprocess.run(cmd + ["--source-sha256", digest], capture_output=True)
                self.assertEqual(bad.returncode, 2, bad.stderr)
                self.assertIn(b"SHA-256 mismatch", bad.stderr)
                self.assertFalse(bad.stdout or output.exists())
                invalid = subprocess.run(cmd + ["--source-sha256", "0" * 63], capture_output=True)
                self.assertEqual(invalid.returncode, 2)
                self.assertIn(b"64 hexadecimal", invalid.stderr)
                self.assertFalse(invalid.stdout or output.exists())
                self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_spilled_snapshot_is_not_a_second_read_of_the_mutable_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "large.csv")
            raw = b"V,I\r\n" + b"1,2\r\n" * 220000
            path.write_bytes(raw)
            with open_measurement_text(path, hashlib.sha256(raw).hexdigest()) as source:
                # The context is yielded only after verification. Truncating
                # the original inode must not change any of the parsed bytes.
                path.write_bytes(b"V,I\n9,9\n")
                self.assertEqual(source.read().encode("utf-8"), raw)
