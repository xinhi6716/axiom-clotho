import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools/paired_affine_offset_mae.py'


class AffineGroupedFailureTests(unittest.TestCase):
    def test_shared_fault_units_retain_opposite_mae_winner_as_possible(self):
        with tempfile.TemporaryDirectory() as tmp:
            def put(name, data):
                p = Path(tmp)/name
                p.write_bytes(data)
                return str(p), hashlib.sha256(data).hexdigest()
            roster, digest = put('a', b'device,slot,prediction_a,prediction_b,offset_loading\nD,1,-1,1,1\n')
            readings, _ = put('y', b'device,slot,reading\nD,1,0\n')
            refs, pin = put('c', b'reference,failure_unit,offset_lower,offset_upper\n'
                            b'L1,left,-1,-1\nL2,left,-1,-1\nR,right,1,1\n'
                            b'B1,broken,0,0\nB2,broken,1,1\n')
            cmd = [sys.executable,str(TOOL),roster,readings,'--roster-sha256',digest,
                   '--offset-low','-2','--offset-high','2','--margin','0.25',
                   '--references',refs,'--references-sha256',pin]
            def run(*args):
                return subprocess.run(cmd+list(args), text=True,capture_output=True,timeout=12)
            r = run('--grouped-fault-units','--all-reference-budgets')
            self.assertEqual(r.returncode, 0, r.stderr)
            out = json.loads(r.stdout)
            self.assertEqual(out['minimum_feasible_max_invalid'], 2)
            self.assertEqual(out['failure_unit_count'],3)
            self.assertEqual(out['internally_inconsistent_failure_unit_count'],1)
            self.assertEqual([r['status'] for r in out['reference_budget_profile']],
                             ['EMPTY_REFERENCE_SUPPORT']*2+['FEASIBLE']*2)
            point = out['reference_budget_profile'][2]
            self.assertEqual(point['bounds_exact'],['-2','2'])
            self.assertEqual(point['witness_offsets_exact'],['-1','1'])
            endpoint_key = 'bound_attaining_offset_endpoints_exact'
            self.assertNotIn(endpoint_key, out['reference_budget_profile'][1])
            self.assertEqual(point[endpoint_key], [['-1', '-1'], ['1', '1']])
            self.assertEqual(out['reference_budget_profile'][3][endpoint_key],
                             [['-2', '-1'], ['1', '2']])
            fixed = json.loads(run('--grouped-fault-units','--max-invalid','2').stdout)
            self.assertEqual(fixed['offset_support_components_exact'],[['-1','-1'],['1','1']])
            self.assertEqual(fixed['common_offset_bounds_exact'],point['bounds_exact'])
            self.assertEqual(run('--grouped-fault-units','--max-invalid','1').returncode,2)
            self.assertEqual(run('--grouped-fault-units','--max-invalid','4').returncode,2)
            self.assertEqual(run('--all-reference-budgets').returncode,2)
