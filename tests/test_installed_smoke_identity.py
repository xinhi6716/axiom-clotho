"""A same-version package is not an artifact identity."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import warnings
from zipfile import ZipFile

path = Path(__file__).resolve().parents[1] / 'tools/check_installed_smoke.py'
spec = importlib.util.spec_from_file_location('installed_smoke_identity', path)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class Receipt:
    def __init__(self, text=None):
        self.text = text

    def read_text(self, name):
        assert name == 'direct_url.json'
        return self.text


@unittest.skipUnless(shutil.which('git'), 'Git is required for checkout identity')
class BuildIdentityTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()
        self.source = self.root / 'source'
        self.source.mkdir()
        self.wheel = self.root / 'same-version artifact.whl'
        self.wheel.write_bytes(b'first artifact')
        self.git('init', '-q')
        (self.source / 'fixture.txt').write_text('synthetic', encoding='utf-8')
        self.git('add', 'fixture.txt')
        self.git('-c', 'user.name=Synthetic', '-c', 'user.email=test@invalid.invalid',
                 'commit', '-qm', 'Invented checkout')
        self.checkout = self.git('rev-parse', 'HEAD').strip()
        self.sha = hashlib.sha256(self.wheel.read_bytes()).hexdigest()
        self.direct_url = json.dumps({'url': self.wheel.as_uri(),
                                      'archive_info': {'hashes': {'sha256': self.sha}}})

    def git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.source), *args], text=True)

    def test_original_optional_behavior_and_authenticated_local_archive(self):
        self.assertIsNone(smoke.checked_build_identity(self.source, None, None, Receipt()))
        output = smoke.checked_build_identity(self.source, self.wheel, self.checkout, Receipt(self.direct_url))
        self.assertEqual(output['source_checkout_sha'], self.checkout)
        self.assertEqual(output['installed_local_wheel_sha256'], self.sha)
        self.assertIn('no build attestation', output['scope'])

    def test_mismatches_and_missing_paths_do_not_pass(self):
        good = Receipt(self.direct_url)
        for w, sha, record in ((self.wheel, None, good), (None, self.checkout, good),
                               (self.wheel, '0'*40, good), (self.wheel, self.checkout, Receipt()),
                               (self.wheel, self.checkout, Receipt('null')),
                               (self.wheel, self.checkout, Receipt(self.direct_url.replace('file:', 'https:')))):
            with self.assertRaises(RuntimeError):
                smoke.checked_build_identity(self.source, w, sha, record)
        self.wheel.write_bytes(b'changed bytes same file name and version')
        with self.assertRaisesRegex(RuntimeError, 'digest differs'):
            smoke.checked_build_identity(self.source, self.wheel, self.checkout, good)

    def test_dirty_checkout_not_given_clean_source_identity(self):
        (self.source / 'untracked.txt').write_text('untracked', encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'clean Git checkout root'):
            smoke.checked_build_identity(self.source, self.wheel, self.checkout, Receipt(self.direct_url))

    def test_legacy_pypa_archive_receipt_accepts_exact_sha256(self):
        for archive in (
            {'hash': f'sha256={self.sha}'},
            {'hash': f'sha256={self.sha}', 'hashes': {'sha256': self.sha}},
            {'hash': 'sha512=' + '1'*128, 'hashes': {'sha256': self.sha, 'sha512': '1'*128}},
        ):
            with self.subTest(archive=archive):
                r = Receipt(json.dumps({'url': self.wheel.as_uri(), 'archive_info': archive}))
                out = smoke.checked_build_identity(self.source, self.wheel, self.checkout, r)
                self.assertEqual(out['installed_local_wheel_sha256'], self.sha)

    def test_legacy_fallback_is_not_a_way_around_missing_or_conflicting_evidence(self):
        for archive, error in (
            ({'hash': 'sha256=' + '0'*64}, 'digest differs'),
            ({'hash': 'sha512=' + '1'*128}, 'No usable.*SHA-256'),
            ({'hash': f'sha256={self.sha}', 'hashes': {}}, 'Conflicting'),
            ({'hash': 'sha256=' + '0'*64, 'hashes': {'sha256': self.sha}}, 'Conflicting'),
            ({'hash': f'sha256={self.sha}', 'hashes': None}, 'No usable'),
            ({'hash': 'sha256=not-hex'}, 'Invalid legacy'),
            ({'hash': 'sha256=abc'}, 'No usable.*SHA-256'),
        ):
            with self.subTest(archive=archive), self.assertRaisesRegex(RuntimeError, error):
                r = Receipt(json.dumps({'url': self.wheel.as_uri(), 'archive_info': archive}))
                smoke.checked_build_identity(self.source, self.wheel, self.checkout, r)

    def runtime_files(self, *, omit=None, duplicate=None):
        origins = {}
        with ZipFile(self.wheel, 'w') as archive:
            for module in ('groupbench', 'mlworkflow'):
                package = self.root / 'installed' / module
                package.mkdir(parents=True, exist_ok=True)
                origins[module] = package / '__init__.py'
                for filename in ('__init__.py', 'cli.py'):
                    relative = f'{module}/{filename}'
                    payload = ('# standalone synthetic ' + relative + '\n').encode()
                    (package / filename).write_bytes(payload)
                    if relative != omit:
                        archive.writestr(relative, payload)
                    if relative == duplicate:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', UserWarning)
                            archive.writestr(relative, payload)
        receipt = Receipt(json.dumps({'url': self.wheel.as_uri(),
                                      'archive_info': {'hashes': {
                                          'sha256': hashlib.sha256(self.wheel.read_bytes()).hexdigest()
                                      }}}))
        return receipt, origins

    def test_selected_runtime_files_match_exact_pinned_wheel_bytes(self):
        receipt, origins = self.runtime_files()
        result = smoke.checked_build_identity(
            self.source, self.wheel, self.checkout, receipt, import_origins=origins)
        self.assertEqual(result['runtime_source_bytes_matched'], 4)
        self.assertIn('not all installed bytes', result['runtime_source_scope'])
        original = origins['groupbench'].with_name('cli.py')
        original.write_bytes(original.read_bytes() + b'# an unrelated local edit\n')
        # No change to version, metadata, source checkout, or archive bytes.
        self.assertIn('installed_local_wheel_sha256',
                      smoke.checked_build_identity(self.source, self.wheel, self.checkout, receipt))
        with self.assertRaisesRegex(RuntimeError, 'differs.*groupbench/cli.py'):
            smoke.checked_build_identity(self.source, self.wheel, self.checkout, receipt,
                                         import_origins=origins)

    def test_missing_and_duplicate_selected_runtime_sources_do_not_pass(self):
        for options in ({'omit': 'mlworkflow/__init__.py'}, {'duplicate': 'mlworkflow/cli.py'}):
            with self.subTest(options=options):
                receipt, origins = self.runtime_files(**options)
                with self.assertRaisesRegex(RuntimeError, 'unique bounded runtime source'):
                    smoke.checked_build_identity(self.source, self.wheel, self.checkout, receipt,
                                                 import_origins=origins)
