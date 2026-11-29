import unittest
from decimal import Decimal
from fractions import Fraction

from groupbench.quantity_contract import audit_read_qualification


class QualificationTest(unittest.TestCase):
    def setUp(self):
        self.rows = [("a", (1, 1), 1), ("b", (0, 1), 0),
                     ("c", (1, 0), 1), ("d", (0, 0), 0)]
        self.args = dict(expected_episodes=["a", "b", "c", "d"], streak=2, band=(1, 1))

    def test_selection_changes_rates_not_common_denominator(self):
        result = audit_read_qualification(self.rows, **self.args)
        self.assertEqual((result.episodes, result.followup_passes), (4, 2))
        self.assertEqual((result.last_qualified, result.streak_qualified), (2, 1))
        self.assertEqual(result.roster_rate, Fraction(1, 2))
        self.assertEqual(result.last_selected_rate, Fraction(1, 2))
        self.assertEqual(result.streak_selected_rate, 1)
        self.assertEqual(result, audit_read_qualification(self.rows[::-1], **self.args))

    def test_complete_attempted_roster_and_fresh_reads_required(self):
        bad = [self.rows[:-1], self.rows + [self.rows[1]],
               self.rows[:-1] + [("e", (0, 0), 0)],
               self.rows[:-1] + [("d", (0,), 0)],
               self.rows[:-1] + [("d", (0, 0), None)],
               self.rows[:-1] + [("d", (0, True), 0)]]
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit_read_qualification(rows, **self.args)
        for change in (dict(streak=True), dict(band=(2, 1)),
                       dict(expected_episodes=["a", "b", "c", "c"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_read_qualification(self.rows, **(self.args | change))

    def test_exact_closed_band_and_empty_selection(self):
        x = Decimal("0.10000000000000000000000000000000001")
        y = Decimal("0.10000000000000000000000000000000002")
        result = audit_read_qualification([("a", (x, y), x)], expected_episodes=["a"],
                                          streak=2, band=(x, x))
        self.assertEqual(result.roster_rate, 1)
        self.assertIsNone(result.last_selected_rate)
        self.assertIsNone(result.streak_selected_rate)


class ReadQualificationCliTests(unittest.TestCase):
    def test_real_aliases_report_exact_rates_on_frozen_episodes(self):
        import json, os, subprocess, sys, tempfile
        from pathlib import Path
        from groupbench import cli

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            files = {
                "data": {"schema_version": 1, "value_unit": "V", "episodes": [
                    ["private-a", [0, 1], 1], ["private-b", [2, 1], 2], ["private-c", [1, 2], 1]]},
                "control": {"schema_version": 1, "value_unit": "V",
                            "expected_episodes": ["private-a", "private-b", "private-c"],
                            "streak": 2, "band": [0, 1]},
            }
            files["bad"] = {**files["control"], "value_unit": "mV"}
            files["absent"] = {**files["control"], "expected_episodes": ["private-a"]}
            for name, item in files.items():
                (root / name).write_text(json.dumps(item), encoding="utf-8")
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
            for module, prefix in (("groupbench", ()), ("mlworkflow", ("tabular",))):
                with self.subTest(module=module):
                    def invoke(*args):
                        return subprocess.run([sys.executable, "-S", "-m", module, *prefix, *args],
                            cwd=root, env=env, text=True, capture_output=True, timeout=15)
                    command = "audit-read-qualification"
                    good = invoke(command, "data", "control")
                    self.assertEqual((good.returncode, good.stderr), (0, ""), good.stderr)
                    result = json.loads(good.stdout)
                    for key, expected in (("roster_rate_exact", "2/3"),
                                          ("last_selected_rate_exact", "1/2"),
                                          ("streak_selected_rate_exact", "1")):
                        self.assertEqual(result[key], expected)
                    self.assertNotIn("private-", good.stdout)
                    self.assertIn(command, invoke("--help").stdout)
                    self.assertEqual(invoke("audit-anchor-change-controls", "--help").returncode, 0)
                    for args in (("data", "bad"), ("data", "absent"), ("data", "control", "--unsupported"), ()):
                        invalid = invoke(command, *args)
                        self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
                        self.assertNotIn("Traceback", invalid.stderr)
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)

    def test_stdin_matches_exact_file_report_without_replacing_frozen_contract(self):
        import json, os, subprocess, sys, tempfile
        from pathlib import Path
        from groupbench import cli

        data = b'{"schema_version":1,"value_unit":"V","episodes":[["episode",[0.1000000000000000001,0.1],0.1]]}'
        frozen = b'{"schema_version":1,"value_unit":"V","expected_episodes":["episode"],"streak":2,"band":[0.1,0.1]}'
        env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            # Literal dash remains a normal local path in file mode.
            (root / "-").write_bytes(data)
            (root / "contract.json").write_bytes(frozen)
            before = {p.name: p.read_bytes() for p in root.iterdir()}
            for route in (("groupbench",), ("mlworkflow", "tabular")):
                with self.subTest(route=route):
                    def invoke(*args, payload=b""):
                        return subprocess.run(
                            [sys.executable, "-S", "-m", *route, "audit-read-qualification", *args],
                            cwd=root, env=env, input=payload, capture_output=True, timeout=15)
                    by_file = invoke("-", "contract.json")
                    piped = invoke("--stdin", "contract.json", payload=data)
                    self.assertEqual((piped.returncode, piped.stderr), (0, b""))
                    self.assertEqual(piped.stdout, by_file.stdout)
                    self.assertEqual(json.loads(piped.stdout)["streak_qualified"], 0)
                    self.assertEqual(json.loads(piped.stdout)["last_qualified"], 1)
                    for args, payload in (
                        (("--stdin", "-", "contract.json"), data),
                        (("--stdin",), data),
                        (("--stdin", "missing.json"), data),
                        (("--stdin", "contract.json"), b"\xff"),
                        (("--stdin", "contract.json"), b" " * 8_000_001),
                        (("--stdin", "contract.json"), data.replace(b'"episode"', b'"omitted"')),
                    ):
                        bad = invoke(*args, payload=payload)
                        self.assertEqual((bad.returncode, bad.stdout), (2, b""))
                        self.assertNotIn(b"Traceback", bad.stderr)
                        self.assertNotIn(b"omitted", bad.stderr)
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)

    def test_invalid_frozen_contract_fails_without_waiting_for_stdin(self):
        import json, os, subprocess, sys, tempfile
        from pathlib import Path
        from groupbench import cli

        good = dict(schema_version=1, value_unit="V", expected_episodes=["a"],
                    streak=2, band=[0, 1])
        env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
        with tempfile.TemporaryDirectory() as work:
            contract = Path(work) / "contract.json"
            for changed in (dict(expected_episodes=["private-duplicated"] * 2),
                            dict(expected_episodes=[]), dict(streak=True),
                            dict(band=[1, 0]), dict(band=[0, "private-invalid"])):
                contract.write_text(json.dumps(good | changed), encoding="utf-8")
                for route in (("groupbench",), ("mlworkflow", "tabular")):
                    with self.subTest(changed=changed, route=route):
                        with subprocess.Popen(
                            [sys.executable, "-S", "-m", *route, "audit-read-qualification",
                             "--stdin", str(contract)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=work, env=env,
                        ) as proc:
                            try:
                                self.assertEqual(proc.wait(timeout=5), 2)
                                self.assertEqual(proc.stdout.read(), b"")
                                self.assertNotIn(b"private-", proc.stderr.read())
                            finally:
                                if proc.poll() is None:
                                    proc.kill()

    def test_opt_in_exact_contract_digest_pin_precedes_episode_pipe(self):
        import hashlib
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        from groupbench import cli

        data = b'{"schema_version":1,"value_unit":"V","episodes":[["a",[1,1],1]]}'
        # CRLF and indentation are deliberate: parse semantics are identical
        # under newline normalization, but an exact byte digest is not.
        frozen = (b'{\r\n "schema_version":1,"value_unit":"V","expected_episodes":["a"],'
                  b'"streak":2,"band":[0,1]\r\n}\r\n')
        expected = hashlib.sha256(frozen).hexdigest()
        env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "contract.json"
            for route in (("groupbench",), ("mlworkflow", "tabular")):
                path.write_bytes(frozen)
                base = [sys.executable, "-S", "-m", *route, "audit-read-qualification",
                        "--stdin", str(path)]
                unlocked = subprocess.run(base, input=data, env=env, capture_output=True, timeout=15)
                pinned = subprocess.run(base + ["--expected-contract-sha256", expected.upper()],
                                        input=data, env=env, capture_output=True, timeout=15)
                self.assertEqual((pinned.returncode, pinned.stderr), (0, b""))
                self.assertEqual(pinned.stdout, unlocked.stdout)
                self.assertNotIn(expected.encode(), pinned.stdout)
                for modified, digest in (
                    (frozen.replace(b"\r\n", b"\n"), expected),
                    (frozen.replace(b"[0,1]", b"[0,2]"), expected),
                    (frozen, expected[:-1]),
                    (frozen, "g" * 64),
                    (frozen + b" " * 8_000_001, expected),
                ):
                    with self.subTest(route=route, bytes=len(modified), digest=digest):
                        path.write_bytes(modified)
                        with subprocess.Popen(
                            base + ["--expected-contract-sha256", digest], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        ) as proc:
                            try:
                                self.assertEqual(proc.wait(timeout=5), 2)
                                self.assertEqual(proc.stdout.read(), b"")
                                err = proc.stderr.read()
                                self.assertNotIn(b"Traceback", err)
                                self.assertNotIn(digest.encode(), err)
                            finally:
                                if proc.poll() is None:
                                    proc.kill()
