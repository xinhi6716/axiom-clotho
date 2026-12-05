from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from packaging.tags import sys_tags
import unittest
import zipfile

from tools.audit_wheel_target_compatibility import audit, capture_target

TARGET = {"python_version":"3.12.16", "supported_tags":["cp312-cp312-win_amd64", "py3-none-any"]}
TOOL = Path(__file__).resolve().parents[1]/"tools/audit_wheel_target_compatibility.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class WheelTargetCompatibility(unittest.TestCase):
    def setUp(self):
        self.home=tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.root=Path(self.home.name)

    def wheel(self, requirement=">=3.10", tag="py3-none-any", internal=None, name="fixture",
              root="fixture-1.0", filename_build=None, wheel_build=None):
        build_part = f"{filename_build}-" if filename_build is not None else ""
        f=self.root/f"fixture-1.0-{build_part}{tag}.whl"
        hdr=f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n"
        if requirement is not None:
            hdr+=f"Requires-Python: {requirement}\n"
        with zipfile.ZipFile(f,"w") as z:
            z.writestr(f"{root}.dist-info/METADATA",hdr+"\n")
            z.writestr(f"{root}.dist-info/WHEEL",
                       f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {internal or tag}\n"
                       + (f"Build: {wheel_build}\n" if wheel_build is not None else ""))
        return f

    def result(self,f,target=TARGET):
        return audit(f,digest(f),target)

    def test_matching_tag_but_requires_python_blocks(self):
        out=self.result(self.wheel(">=3.13"))
        self.assertEqual(out["matching_target_tags"],["py3-none-any"])
        self.assertFalse(out["python_compatible"])
        self.assertEqual(out["status"],"TARGET_INCOMPATIBLE")

    def test_compatible_or_no_constraint(self):
        for v in (">=3.10,<3.13",None):
            out=self.result(self.wheel(v))
            self.assertEqual(out["status"],"DECLARATIONS_COMPATIBLE")
            self.assertEqual(out["requires_python"],v)

    def test_native_linux_wheel_does_not_fit_windows_target(self):
        out=self.result(self.wheel(tag="cp312-cp312-manylinux_2_28_x86_64"))
        self.assertTrue(out["python_compatible"])
        self.assertEqual(out["matching_target_tags"],[])
        self.assertEqual(out["status"],"TARGET_INCOMPATIBLE")

    def test_compressed_tags_expand(self):
        out=self.result(self.wheel(tag="py2.py3-none-any"))
        self.assertEqual(out["matching_target_tags"],["py3-none-any"])

    def test_disagreements_and_bad_inputs(self):
        for f, error in [(self.wheel(internal="py2-none-any"),"tags disagree")]:
            with self.assertRaisesRegex(ValueError,error):
                self.result(f)
        with self.assertRaisesRegex(ValueError,"identity"):
            self.result(self.wheel(name="different"))
        with self.assertRaisesRegex(ValueError,"dist-info root identity"):
            self.result(self.wheel(root="different-9.0"))
        with self.assertRaisesRegex(ValueError,"duplicate Requires"):
            self.result(self.wheel(">=3.10\nRequires-Python: >=3.13"))
        with self.assertRaisesRegex(ValueError,"target-supported"):
            self.result(self.wheel(),{**TARGET,"supported_tags":["py3-none-any"]*2})
        with self.assertRaisesRegex(ValueError,"SHA"):
            audit(self.wheel(),"a"*64,TARGET)

    def test_wheel_build_identity_agrees_with_filename(self):
        wheel = self.wheel(filename_build="02local", wheel_build="02local")
        original_digest = digest(wheel)
        self.assertEqual(self.result(wheel)["status"], "DECLARATIONS_COMPATIBLE")

        # Renaming does not change the pinned bytes, but changes the advertised build.
        for filename in ("fixture-1.0-03local-py3-none-any.whl", "fixture-1.0-py3-none-any.whl"):
            renamed = self.root / filename
            renamed.write_bytes(wheel.read_bytes())
            with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "Build.*filename"):
                audit(renamed, original_digest, TARGET)

        for filename_build, wheel_build, error in (
            ("1", None, "Build.*filename"),
            ("1", "1\nBuild: 1", "duplicate Build"),
            ("1", " ", "blank Build"),
        ):
            f = self.wheel(filename_build=filename_build, wheel_build=wheel_build)
            with self.subTest(wheel_build=wheel_build), self.assertRaisesRegex(ValueError, error):
                self.result(f)

    def test_cli_real_exit_status_and_target_byte_fence(self):
        target=self.root/"target.json"
        target.write_text(json.dumps(TARGET),encoding="utf-8")
        path=self.wheel(">=3.13")
        cmd=[sys.executable,str(TOOL),str(path),str(target),
             "--expected-wheel-sha256",digest(path),"--expected-target-sha256",digest(target)]
        r=subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(r.returncode,1,r.stderr)
        self.assertEqual(json.loads(r.stdout)["status"],"TARGET_INCOMPATIBLE")
        target.write_text(json.dumps(TARGET)+" ",encoding="utf-8")
        r=subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(r.returncode,2)
        self.assertFalse(r.stdout)

    def test_capture_target_receipt_from_running_interpreter_and_reaudit(self):
        cmd = [sys.executable, str(TOOL), "--capture-target"]
        a = subprocess.run(cmd, capture_output=True, check=True)
        b = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(a.stdout, b.stdout)
        self.assertEqual(a.stderr, b.stderr)
        self.assertTrue(a.stdout.endswith(b"\n"))
        self.assertNotIn(b"\r", a.stdout)
        target = json.loads(a.stdout)
        self.assertEqual(target["python_version"], ".".join(map(str, sys.version_info[:3])))
        self.assertEqual(target["supported_tags"], sorted({str(t) for t in sys_tags()}))
        pin = sha256(a.stdout).hexdigest()
        self.assertEqual(a.stderr.decode().strip(), f"target_sha256={pin}")

        receipt = self.root / "target.json"
        receipt.write_bytes(a.stdout)
        wheel = self.wheel()
        audited = subprocess.run(
            [sys.executable, str(TOOL), str(wheel), str(receipt),
             "--expected-wheel-sha256", digest(wheel), "--expected-target-sha256", pin],
            capture_output=True, check=True,
        )
        self.assertEqual(json.loads(audited.stdout)["status"], "DECLARATIONS_COMPATIBLE")

    def test_capture_does_not_label_release_candidate_as_final(self):
        from collections import namedtuple
        version_info = namedtuple("VersionInfo", "major minor micro releaselevel serial")
        with patch("tools.audit_wheel_target_compatibility.sys.version_info",
                   version_info(3, 14, 0, "candidate", 1)), self.assertRaisesRegex(ValueError, "final"):
            capture_target()
