"""Read-only ZIP intake checks through actual dependency-free command aliases."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

from groupbench.verification import _SAFE_OPEN_SUPPORTED


@unittest.skipUnless(_SAFE_OPEN_SUPPORTED, "Requires local no-follow archive input")
class ZipPayloadAuditCliTests(unittest.TestCase):
    def test_structural_validity_is_distinct_from_payload_placeholders(self):
        source = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ, PYTHONPATH=source, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive, manifest = root / "private source.zip", root / "private frozen.json"
            files = {"private-group/first.csv": b"0,0\n", "private-group/second.dat": b"data"}
            expected = {"schema_version": 1, "members": [
                {"path": name, "size_bytes": len(data)} for name, data in files.items()]}
            manifest.write_text(json.dumps(expected))
            def freeze(contents):
                with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipf:
                    zipf.writestr("private-group/", b"")
                    for name, payload in contents.items():
                        zipf.writestr(name, payload)

            for route in (("groupbench",), ("mlworkflow", "tabular")):
                def invoke(*args):
                    return subprocess.run([sys.executable, "-S", "-m", *route, *args],
                                          cwd=root, env=env, capture_output=True, timeout=20)
                help_result = invoke("audit-zip-payloads", "--help")
                self.assertEqual((help_result.returncode, help_result.stderr), (0, b""))
                self.assertIn(b"without extraction", help_result.stdout)
                command = ("audit-zip-payloads", archive.name, manifest.name)
                freeze(files)
                before = {p.name: p.read_bytes() for p in root.iterdir()}
                out = invoke(*command)
                self.assertEqual((out.returncode, out.stderr), (0, b""))
                self.assertNotIn(b"private", out.stdout)
                self.assertEqual(json.loads(out.stdout)["n_nonzero_files"], 2)
                self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)
                freeze({name: b"\x00" * len(data) for name, data in files.items()})
                out = invoke(*command)
                self.assertEqual((out.returncode, out.stderr), (1, b""))
                self.assertEqual(json.loads(out.stdout)["n_all_nul_files"], 2)
                self.assertEqual(json.loads(out.stdout)["expanded_file_bytes"], 8)
                freeze({"private-group/first.csv": b"0,0\n"})
                out = invoke(*command)
                self.assertEqual((out.returncode, out.stdout), (2, b""))
                self.assertNotIn(b"private", out.stderr)
                # Malformed local bytes are distinct from placeholder files.
                freeze(files)
                archive.write_bytes(archive.read_bytes()[:-1])
                out = invoke(*command)
                self.assertEqual((out.returncode, out.stdout), (2, b""))
                self.assertNotIn(b"Traceback", out.stderr)

                with_empty = dict(files, **{"private-group/empty.dat": b""})
                declared_empty = dict(expected, members=expected["members"] +
                                      [{"path": "private-group/empty.dat", "size_bytes": 0}])
                freeze(with_empty)
                manifest.write_text(json.dumps(declared_empty))
                out = invoke(*command)
                self.assertEqual((out.returncode, out.stderr), (1, b""))
                self.assertEqual(json.loads(out.stdout)["n_empty_files"], 1)
                manifest.write_text(json.dumps(expected))
