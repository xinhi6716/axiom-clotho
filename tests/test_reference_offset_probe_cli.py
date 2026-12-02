import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools/audit_calibration_reference_support.py'


class ReferenceProbeTests(unittest.TestCase):
    def test_grouped_failure_count_and_domain_are_independent(self):
        fixture = b'reference,failure_unit,offset_lower,offset_upper\na,joint,-2,-1\nb,joint,1,2\nc,pair,-1,1\nd,pair,-1,1\n'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'refs.csv'
            p.write_bytes(fixture)
            args = [sys.executable, str(TOOL), '--references', str(p), '--references-sha256',
                    hashlib.sha256(fixture).hexdigest(), '--offset-low', '-2', '--offset-high',
                    '2', '--grouped-fault-units', '--max-invalid', '1']
            def run(*spec):
                return json.loads(subprocess.run(args+list(spec), capture_output=True, text=True,
                                                 check=True, timeout=12).stdout)
            self.assertNotIn('probe', run())
            for off, failed, inside, good in [('1', ['joint'], True, True),
                                             ('2', ['joint','pair'], True, False),
                                             ('3', ['joint','pair'], False, False)]:
                self.assertEqual(run('--probe-offset',off)['probe'],
                    dict(offset_exact=off, in_hard_domain=inside, counting_unit='failure_unit',
                         failed_ids=failed, failure_count=len(failed), admissible=good))
