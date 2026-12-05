from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from tools.audit_wheel_target_compatibility import audit

TARGET = {"python_version":"3.12.16", "supported_tags":["cp312-cp312-win_amd64", "py3-none-any"]}
TOOL = Path(__file__).resolve().parents[1]/"tools/audit_wheel_target_compatibility.py"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class WheelTargetCompatibility(unittest.TestCase):
    def setUp(self):
        self.home=tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.root=Path(self.home.name)

    def wheel(self, requirement=">=3.10", tag="py3-none-any", internal=None, name="fixture", root="fixture-1.0"):
        f=self.root/f"fixture-1.0-{tag}.whl"
        hdr=f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n"
        if requirement is not None:
            hdr+=f"Requires-Python: {requirement}\n"
        with zipfile.ZipFile(f,"w") as z:
            z.writestr(f"{root}.dist-info/METADATA",hdr+"\n")
            z.writestr(f"{root}.dist-info/WHEEL",
                       f"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: {internal or tag}\n")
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
