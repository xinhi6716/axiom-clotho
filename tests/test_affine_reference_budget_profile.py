import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools/paired_affine_offset_mae.py'


class ReferenceBudgetProfileTests(unittest.TestCase):
    def test_profile_matches_independent_fixed_budget_invocations(self):
        with tempfile.TemporaryDirectory() as tmp:
            def put(name, data):
                p = Path(tmp)/name
                p.write_text(data, encoding='utf-8')
                return str(p), hashlib.sha256(p.read_bytes()).hexdigest()
            roster, digest = put('roster.csv', 'device,slot,prediction_a,prediction_b,offset_loading,residual_bound\n'
                                 'A,1,-2,0,1,0\nB,1,2,0,1,0\nC,1,0,2,0,0.125\n')
            readings, _ = put('readings.csv', 'device,slot,reading\nA,1,0\nB,1,0\nC,1,0\n')
            refs, pin = put('refs.csv', 'reference,offset_lower,offset_upper\n'
                            'all,-2,2\nleft,-2,-1.5\nright,1.5,2\n')
            args = [sys.executable, str(TOOL), roster, readings, '--roster-sha256', digest,
                    '--offset-low','-2','--offset-high','2','--references',refs,
                    '--references-sha256',pin,'--bounded-residuals','--margin','0.2']
            def run(*opts):
                return subprocess.run(args+list(opts), text=True,capture_output=True,timeout=12)
            p = run('--all-reference-budgets')
            self.assertEqual(p.returncode, 0, p.stderr)
            report = json.loads(p.stdout)
            self.assertEqual(report['minimum_feasible_max_invalid'], 1)
            rows = report['reference_budget_profile']
            self.assertEqual([r['status'] for r in rows], ['EMPTY_REFERENCE_SUPPORT']+['FEASIBLE']*3)
            self.assertEqual([r.get('decision') for r in rows[:3]], [None,'A_BETTER','NO_CERTIFIED_ADVANTAGE'])
            for row in rows[1:]:
                fixed = run('--max-invalid',str(row['max_invalid']))
                self.assertEqual(fixed.returncode, 0, fixed.stderr)
                expected = json.loads(fixed.stdout)
                for k in ('bounds_exact','decision','witness_offsets_exact'):
                    self.assertEqual(row[k], expected[k if k.startswith('witness') else 'common_offset_'+k])
            self.assertEqual(run('--all-reference-budgets','--max-invalid','1').returncode,2)
