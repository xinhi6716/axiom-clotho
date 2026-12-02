import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools/check_sweep_coverage.py'


class SequentialSweepTests(unittest.TestCase):
    def test_pinned_plan_rejects_valid_per_sweep_but_impossible_interleaving(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, samples = (Path(tmp)/x for x in ('plan.csv','samples.csv'))
            body = b'sub_sweep_id,expected_points,termination\nZ,2,completed\nM,1,truncated\nA,1,completed\n'
            plan.write_bytes(body)
            h = b'sub_sweep_id,ordinal,current_status,current_A\n'
            z1,z2,a1 = b'Z,1,observed,1\n', b'Z,2,observed,2\n', b'A,1,observed,3\n'
            cmd = [sys.executable,str(TOOL),str(plan),str(samples),'--plan-sha256',
                   hashlib.sha256(body).hexdigest(),'--acquisition-order']
            def run(payload, *args):
                samples.write_bytes(h+payload)
                return subprocess.run(cmd+list(args),capture_output=True,text=True,timeout=10)
            inter = z1+a1+z2
            self.assertEqual(run(inter).returncode, 0)
            for data in [inter,a1+z1+z2,z2+z1+a1]:
                rejected=run(data,'--sequential-plan-order')
                self.assertEqual((rejected.returncode,rejected.stdout),(2,''),rejected.stderr)
            checked=run(z1+z2+a1,'--sequential-plan-order')
            self.assertEqual(checked.returncode,0,checked.stderr)
            report=json.loads(checked.stdout)
            self.assertTrue(report['sequential_plan_order_checked'])
            self.assertEqual(report['sub_sweeps'][1]['absent_ordinal_ranges'],[[1,1]])
            self.assertFalse(report['all_sub_sweeps_eligible'])
