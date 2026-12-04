import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

from tools import audit_wheel_console_contract as audit

DIST = "ml_super_calculator-0.3.0b7.dist-info"
ENTRIES = {"mlcalc": "groupbench.cli:main", "groupbench": "groupbench.cli:main",
           "mlcalc-workflow": "mlworkflow.cli:main", "clotho": "mlworkflow.cli:main"}
ENTRY_TEXT = "[console_scripts]\n" + "".join(f"{x} = {y}\n" for x, y in ENTRIES.items())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestWheelConsole(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wheel = Path(tmp.name) / "lab.whl"
        self.plan = Path(tmp.name) / "plan.json"
        self.plan.write_text(json.dumps({"console_scripts": ENTRIES}))

    def archive(self, body=ENTRY_TEXT, paths=None, extra=()):
        if paths is None:
            # Would raise if imported. This audit is metadata only.
            paths = (("groupbench/cli.py", "raise RuntimeError('must not import')"),
                     ("mlworkflow/cli.py", "def main(): return 1"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.wheel, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for name, data in [(f"{DIST}/entry_points.txt", body), *paths, *extra]:
                    z.writestr(name, data)

    def run_audit(self):
        return audit.audit(self.wheel, self.plan, wheel_pin=digest(self.wheel),
                           plan_pin=digest(self.plan))

    def test_published_aliases_no_import_and_other_groups(self):
        self.archive("[lab.extensions]\nclotho = irrelevant:call\n" + ENTRY_TEXT)
        rows = self.run_audit()["scripts"]
        self.assertEqual([r["script"] for r in rows], sorted(ENTRIES))
        self.assertEqual([r["target_path"] for r in rows if r["script"] in ("mlcalc", "groupbench")],
                         ["groupbench/cli.py", "groupbench/cli.py"])

    def test_missing_extra_retargeted_and_case_changed_entries(self):
        for body in (ENTRY_TEXT.replace("clotho = mlworkflow.cli:main\n", ""),
                     ENTRY_TEXT + "extra = mlworkflow.cli:main\n",
                     ENTRY_TEXT.replace("groupbench.cli:main", "groupbench.cli:wrong"),
                     ENTRY_TEXT.replace("mlcalc =", "MLCalc =")):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "contract mismatch"):
                self.archive(body)
                self.run_audit()

    def test_duplicate_groups_entries_and_unsafe_syntax(self):
        for body in (ENTRY_TEXT + "clotho = mlworkflow.cli:main\n",
                     ENTRY_TEXT + "[console_scripts]\n",
                     "[DEFAULT]\n" + ENTRY_TEXT,
                     ENTRY_TEXT + "  continuation\n",
                     ENTRY_TEXT.replace("mlworkflow.cli:main", "mlworkflow.cli:main [extra]"),
                     ENTRY_TEXT.replace("groupbench.cli:main", "groupbench.cli\n")):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.archive(body)
                self.run_audit()

    def test_namespace_root_is_not_module_and_relocation_is_detected(self):
        data = DIST.removesuffix(".dist-info") + ".data"
        relocated = f"{data}/purelib/groupbench/cli/__init__.py"
        self.archive(paths=[(relocated, ""), ("mlworkflow/cli.py", "")])
        got = {r["script"]: r["target_path"] for r in self.run_audit()["scripts"]}
        self.assertEqual(got["groupbench"], relocated)
        for paths in ([("groupbench/cli/child.py", ""), ("mlworkflow/cli.py", "")],
                      [("groupbench/cli.py", ""), (relocated, ""), ("mlworkflow/cli.py", "")]):
            self.archive(paths=paths)
            with self.assertRaisesRegex(ValueError, "one regular"):
                self.run_audit()

    def test_duplicate_paths_dist_info_and_nonregular_target(self):
        dup = (f"{DIST}/entry_points.txt", ENTRY_TEXT)
        for extra in ([dup], [("other-1.dist-info/METADATA", "")]):
            self.archive(extra=extra)
            with self.assertRaises(ValueError):
                self.run_audit()
        link = zipfile.ZipInfo("groupbench/cli.py")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self.archive(paths=[(link, "target"), ("mlworkflow/cli.py", "")])
        with self.assertRaisesRegex(ValueError, "one regular"):
            self.run_audit()

    def test_cli_checks_both_exact_pins_and_duplicate_plan_fields(self):
        self.archive()
        command = [sys.executable, "-m", "tools.audit_wheel_console_contract",
                   str(self.wheel), str(self.plan), "--expected-wheel-sha256", digest(self.wheel),
                   "--expected-plan-sha256", digest(self.plan)]
        ok = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(ok.stdout)["scope"], "WHEEL_CONSOLE_METADATA_AND_SOURCE_PATHS_NOT_RUNTIME")
        for i in (6, 8):
            alternate = list(command)
            alternate[i] = "a" * 64
            bad = subprocess.run(alternate, capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2, bad.stderr)
            self.assertIn("SHA-256 mismatch", bad.stderr)
            self.assertEqual(bad.stdout, "")
        self.plan.write_text('{"console_scripts":{"one":"example:main","one":"example:other"}}')
        with self.assertRaisesRegex(ValueError, "duplicate manifest key"):
            self.run_audit()


if __name__ == "__main__":
    unittest.main()
