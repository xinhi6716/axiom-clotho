import codecs
from contextlib import redirect_stderr
import csv
import json
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import normalize_easyexpert_iv
from tools.normalize_easyexpert_iv import convert

SOURCE = (
    'TestParameter,"sweep metadata, not a sample"\n'
    'Dimension1,5,5,5,5,1\nDimension2,1,1,1,1,1\n'
    'Data Name,Vcmd,Vmeas,Iread,Flags,Summary\n'
    'Data Unit,V,mV,µA,,V\n'
    'Data Value,88,0,-0,,3.0\n'
    'Data Value,77,500,1.25,"user,raw"\n'
    'Data Value,66,500,\n'
    'Data Value,55,-100,-3.5,"quoted ""status"""\n'
    'Data Value,,,,\n'
)


class NormalizeEasyExpertTests(unittest.TestCase):
    def test_exact_selected_channels_blanks_order_units_and_status(self):
        result = StringIO(newline="")
        self.assertEqual(convert(StringIO(SOURCE), result, voltage="Vmeas",
                                 current="Iread", status="Flags"), 5)
        self.assertEqual(list(csv.reader(StringIO(result.getvalue()))), [
            ["index", "voltage_V", "current_A", "status_raw"],
            ["0", "0.000", "-0.000000", ""],
            ["1", "0.500", "0.00000125", "user,raw"],
            ["2", "0.500", "", ""],
            ["3", "-0.100", "-0.0000035", 'quoted "status"'],
            ["4", "", "", ""],
        ])

    def test_units_and_fields_must_be_explicit_and_dimension_guard_remains(self):
        for source, kwargs, error in (
                (SOURCE.replace("Data Unit,V,mV,µA,,V\n", ""), {}, "Data Unit"),
                (SOURCE.replace("V,mV,µA", "V,mV,V"), {}, "Data Unit.*Iread"),
                (SOURCE.replace("V,mV,µA", "V,mVolt,µA"), {}, "Data Unit.*Vmeas"),
                (SOURCE, {"voltage": "voltage"}, "Data Name"),
                (SOURCE, {"status": "Vmeas"}, "different columns"),
                (SOURCE, {"status": "not-present"}, "Data Name"),
                (SOURCE.replace("Dimension2,1,1,1,1,1", "Dimension2,1,2,1,1,1"),
                 {}, "multidimensional"),
                (SOURCE + "Data Name,Vmeas,Iread\nData Value,0,0\n", {}, "sub-results"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                settings = {"voltage": "Vmeas", "current": "Iread", **kwargs}
                convert(StringIO(source), StringIO(), **settings)

    def test_cli_normalizers_decode_explicit_utf16_boms_and_reject_bad_encoding(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        for tool, document, unit_flags in (
            ("normalize_iv_csv.py", 'V\tI\t旗標\n2\t7\t"上\n下"\n',
             ["--voltage-unit", "V", "--current-unit", "nA"]),
            ("normalize_easyexpert_iv.py",
             'Data Name\tV\tI\t旗標\nData Unit\tV\tnA\t\nData Value\t2\t7\t"上\n下"\n', []),
        ):
            with self.subTest(tool=tool), tempfile.TemporaryDirectory() as temp:
                source, result = Path(temp) / "source.txt", Path(temp) / "result.csv"
                cmd = [sys.executable, str(tools / tool), str(source), str(result),
                       "--delimiter", "tab", "--voltage", "V", "--current", "I",
                       "--status", "旗標", *unit_flags]
                for bom, encoding in ((codecs.BOM_UTF16_LE, "utf-16-le"),
                                      (codecs.BOM_UTF16_BE, "utf-16-be")):
                    source.write_bytes(bom + document.encode(encoding))
                    run = subprocess.run(cmd, capture_output=True)
                    self.assertEqual(run.returncode, 0, run.stderr)
                    with result.open(encoding="utf-8", newline="") as output:
                        self.assertEqual(list(csv.reader(output))[1], ["0", "2", "7E-9", "上\n下"])
                    result.unlink()
                for bad in (codecs.BOM_UTF16_LE + b"x", document.encode("utf-32"),
                            document.encode("utf-16-be")):
                    source.write_bytes(bad)
                    self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
                    self.assertFalse(result.exists())

    def test_cli_rejects_overrun_and_explicitly_mismatched_iv_shapes(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        header = "Dimension1,2,2,1\nDimension2,1,1,1\nData Name,V,I,Scalar\nData Unit,V,A,V\n"
        with tempfile.TemporaryDirectory() as temp:
            source, result = Path(temp) / "source.txt", Path(temp) / "result.csv"
            parser = [sys.executable, str(tools / "read_easyexpert_tagged.py"),
                      str(source), "--delimiter", "comma"]
            converter = [sys.executable, str(tools / "normalize_easyexpert_iv.py"),
                         str(source), str(result), "--delimiter", "comma",
                         "--voltage", "V", "--current", "I"]
            source.write_text(header + "Data Value,0,0,7\nData Value,1,,8\n")
            for command in (parser, converter):
                with self.subTest(command=command[1]):
                    bad = subprocess.run(command, capture_output=True)
                    self.assertEqual(bad.returncode, 2)
                    self.assertEqual(bad.stdout, b"")
                    self.assertIn(b"line 6", bad.stderr)
                    self.assertIn(b"Dimension1", bad.stderr)
                    self.assertIn(b"Scalar", bad.stderr)
                    self.assertFalse(result.exists())
            source.write_text(header.replace("2,2,1", "2,1,1") +
                              "Data Value,0,0,7\nData Value,1,,\n")
            bad = subprocess.run(converter, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn(b"Dimension1", bad.stderr)
            self.assertFalse(result.exists())
            source.write_text(header + "Data Value,0,0,7\nData Value,1,,\n")
            subprocess.run(converter, check=True, capture_output=True)
            self.assertEqual(result.read_text(), "index,voltage_V,current_A\n0,0,0\n1,1,\n")

    def test_cli_rejects_selected_dimension_underrun_but_preserves_explicit_blanks(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        tail = "Data Name,V,I,Other\nData Unit,V,A,V\nData Value,0,0,1\nData Value,1,,\n"
        with tempfile.TemporaryDirectory() as temp:
            source, result = Path(temp) / "source.txt", Path(temp) / "result.csv"
            reader = [sys.executable, str(tools / "read_easyexpert_tagged.py"),
                      str(source), "--delimiter", "comma"]
            convert_cmd = [sys.executable, str(tools / "normalize_easyexpert_iv.py"),
                           str(source), str(result), "--delimiter", "comma",
                           "--voltage", "V", "--current", "I"]
            for dimensions in ("3,3,1", "3,,1", ",3,1"):
                with self.subTest(dimensions=dimensions):
                    source.write_text(f"Dimension1,{dimensions}\n" + tail + "\n,,\n")
                    raw = subprocess.run(reader, check=True, capture_output=True)
                    self.assertEqual(len(json.loads(raw.stdout)["samples"]), 2)
                    bad = subprocess.run(convert_cmd, capture_output=True)
                    self.assertEqual(bad.returncode, 2)
                    self.assertEqual(bad.stdout, b"")
                    self.assertIn(b"Dimension1 3", bad.stderr)
                    self.assertIn(b"only 2 Data Value rows", bad.stderr)
                    self.assertFalse(result.exists())
            source.write_text("Dimension1,3,3,1\n" + tail + "Data Value,,,\n")
            subprocess.run(convert_cmd, check=True, capture_output=True)
            self.assertEqual(result.read_text(), "index,voltage_V,current_A\n0,0,0\n1,1,\n2,,\n")
            result.unlink()
            # An unselected channel's larger declaration cannot silently set
            # the normalized I/V extent or suppress usable selected samples.
            source.write_text("Dimension1,2,2,3\n" + tail)
            subprocess.run(convert_cmd, check=True, capture_output=True)
            self.assertEqual(result.read_text(), "index,voltage_V,current_A\n0,0,0\n1,1,\n")

    def test_cli_excludes_auxiliary_only_rows_and_rejects_unknown_iv_extent(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        tail = ("Data Name,V,I,Flags\nData Unit,V,A,\n"
                "Data Value,0,0,start\nData Value,,,inside\n"
                "Data Value,,,auxiliary-only\n")
        with tempfile.TemporaryDirectory() as temp:
            source, result = Path(temp) / "source.txt", Path(temp) / "result.csv"
            read = [sys.executable, str(tools / "read_easyexpert_tagged.py"),
                    str(source), "--delimiter", "comma"]
            cmd = [sys.executable, str(tools / "normalize_easyexpert_iv.py"),
                   str(source), str(result), "--delimiter", "comma",
                   "--voltage", "V", "--current", "I", "--status", "Flags"]
            source.write_text("Dimension1,2,2,3\n" + tail)
            raw = json.loads(subprocess.run(read, check=True, capture_output=True).stdout)
            self.assertEqual([x["values"][2] for x in raw["samples"]],
                             ["start", "inside", "auxiliary-only"])
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(result.read_text(), "index,voltage_V,current_A,status_raw\n"
                             "0,0,0,start\n1,,,inside\n")
            result.unlink()
            for dimensions, payload in (("2,,3", tail),
                                        (",2,3", tail.replace("Value,,,auxiliary",
                                                               "Value,2,,auxiliary"))):
                with self.subTest(dimensions=dimensions):
                    source.write_text(f"Dimension1,{dimensions}\n" + payload)
                    run = subprocess.run(cmd, capture_output=True)
                    self.assertEqual(run.returncode, 2)
                    self.assertIn(b"ambiguous I/V extent", run.stderr)
                    self.assertFalse(result.exists())

    def test_invalid_selected_values_report_original_physical_line_without_csv_opt_in(self):
        tool = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
        header = ('Setup,"bench\r\nnotes"\r\nDimension1,2,2,3\r\n'
                  "Data Name,V,I,Flags\r\nData Unit,V,nA,\r\n")
        first = 'Data Value,0,1,"one\r\ntwo"\r\n\r\n'
        second = 'Data Value,1,bad,"three\r\nfour"\r\n'
        with tempfile.TemporaryDirectory() as temp:
            source, result = Path(temp) / "source.txt", Path(temp) / "result.csv"
            cmd = [sys.executable, str(tool), str(source), str(result),
                   "--delimiter", "comma", "--voltage", "V", "--current", "I",
                   "--status", "Flags"]
            for record, channel, error in (
                    (second, b"I", b"finite decimal"),
                    (second.replace("1,bad", "1e1000,1"), b"V", b"numeric range")):
                for options in ([], ["--source-line-end"]):
                    with self.subTest(record=record, options=options):
                        source.write_bytes((header + first + record).encode("utf-16"))
                        failed = subprocess.run(cmd + options, capture_output=True)
                        self.assertEqual(failed.returncode, 2)
                        self.assertEqual(failed.stdout, b"")
                        self.assertIn(b"line 10, " + channel + b":", failed.stderr)
                        self.assertIn(error, failed.stderr)
                        self.assertFalse(result.exists())

    def test_cli_spills_both_csv_stages_and_publishes_only_success(self):
        actual_spool = tempfile.SpooledTemporaryFile
        observed = []

        def observe(**kwargs):
            spool = actual_spool(**kwargs)
            observed.append(spool)
            return spool

        status = '旗,"record"'
        capture = StringIO(newline="")
        tagged = csv.writer(capture, lineterminator="\n")
        tagged.writerow(("Data Name", "V", "I", "Status"))
        tagged.writerow(("Data Unit", "V", "nA", ""))
        tagged.writerows([("Data Value", "2", "7", status)] * 250)
        native = capture.getvalue()
        with tempfile.TemporaryDirectory() as temp:
            source, result = Path(temp) / "source.txt", Path(temp) / "out.csv"
            argv = [str(source), str(result), "--delimiter", "comma",
                    "--voltage", "V", "--current", "I", "--status", "Status"]
            source.write_text(native, encoding="utf-8")
            with patch.object(normalize_easyexpert_iv, "STAGING_MEMORY_BYTES", 1024), \
                    patch.object(tempfile, "SpooledTemporaryFile", side_effect=observe):
                self.assertEqual(normalize_easyexpert_iv.main(argv), 0)
                self.assertEqual(len(observed), 2)
                self.assertTrue(all(spool._rolled and spool.closed for spool in observed))
                with result.open(encoding="utf-8", newline="") as normalized:
                    rows = list(csv.reader(normalized))
                self.assertEqual(rows[1:], [[str(i), "2", "7E-9", status]
                                           for i in range(250)])
                result.unlink()
                observed.clear()
                source.write_text(native + "Data Value,2,bad,late\n", encoding="utf-8")
                errors = StringIO()
                with redirect_stderr(errors), self.assertRaises(SystemExit) as caught:
                    normalize_easyexpert_iv.main(argv)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("line 253, I:", errors.getvalue())
                self.assertEqual(len(observed), 2)
                self.assertTrue(all(spool._rolled and spool.closed for spool in observed))
                self.assertFalse(result.exists())
                self.assertEqual(sorted(p.name for p in Path(temp).iterdir()), ["source.txt"])

    def test_cli_can_preserve_input_and_refuses_bad_layout_or_existing_output(self):
        cli = Path(__file__).resolve().parents[1] / "tools/normalize_easyexpert_iv.py"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "tagged.txt"
            result = Path(temp) / "result.csv"
            # BOM and tab explicitly mirror an exported text-file configuration.
            source.write_text("Data Name\tV\tI\nData Unit\tV\tnA\nData Value\t2\t7\n"
                              "Data Value\t1\tbad-token\n", encoding="utf-8-sig")
            cmd = [sys.executable, str(cli), str(source), str(result),
                   "--delimiter", "tab", "--voltage", "V", "--current", "I"]
            failed = subprocess.run(cmd, capture_output=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn(b"finite decimal number", failed.stderr)
            self.assertFalse(result.exists())
            source.write_text(source.read_text(encoding="utf-8-sig").replace("bad-token", ""),
                              encoding="utf-8-sig")
            original = source.read_bytes()
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(result.read_text(), "index,voltage_V,current_A\n0,2,7E-9\n1,1,\n")
            self.assertEqual(source.read_bytes(), original)
            before = result.read_bytes()
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            self.assertEqual(result.read_bytes(), before)
            aliased = cmd.copy()
            aliased[3] = str(source)
            self.assertEqual(subprocess.run(aliased, capture_output=True).returncode, 2)
            self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
