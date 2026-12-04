from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.audit_dwell_detector_identification import evaluate


def arm(q, fp=(0,0), fn=(0,0)):
    return dict(observed_positive=list(q), false_positive=list(fp), false_negative=list(fn))


class DwellDetector(unittest.TestCase):
    def test_exact_detector_adjustment_reverses_naive_sign(self):
        x = evaluate({"short":arm(["1/5"]*2), "long":arm(["3/10"]*2,["1/5"]*2)})
        self.assertEqual(x["observed_long_minus_short"], ["1/10","1/10"])
        self.assertEqual(x["latent_long_minus_short"], ["-3/40","-3/40"])
        self.assertEqual(x["sign"],"NEGATIVE")

    def test_conflicting_plausible_signs(self):
        short = arm(["113/1000"]*2,["1/100","3/100"],["1/25","3/50"])
        long = arm(["257/1000"]*2,["3/20","21/100"],["1/25","3/50"])
        r = evaluate({"short":short,"long":long})
        self.assertEqual(r["latent_long_minus_short"],["-559/11625","1697/36735"])
        self.assertEqual(r["sign"],"UNRESOLVED")
        r = evaluate({"short":short,"long":dict(long,false_positive=short["false_positive"])})
        self.assertEqual(r["latent_long_minus_short"],["2/15","82/465"])
        self.assertEqual(r["sign"],"POSITIVE")

    def test_closed_boundaries_empty_and_exact_zero(self):
        x = arm([0,"1/2"],["1/10","1/5"])
        p = evaluate({"short":x,"long":x})
        self.assertEqual(p["arms"]["short"]["latent_event_probability"],["0","4/9"])
        self.assertEqual(p["sign"],"UNRESOLVED")
        z = arm([0,0])
        self.assertEqual(evaluate({"short":z,"long":z})["sign"],"ZERO")
        h = evaluate({"short":arm([0,0],["1/4","1/2"]),"long":z})
        self.assertEqual(h["status"],"HOLD")
        self.assertEqual(h["arms"]["short"]["status"],"INFEASIBLE")
        self.assertIsNone(h["latent_long_minus_short"])

    def test_validation_and_pin(self):
        z = arm([0,0])
        for bad in (arm([1,0]),arm([0.1,0.2]),arm([0,0],["3/5"]*2,["2/5"]*2),
                    dict(z, calibration_proved=True)):
            with self.assertRaises(ValueError):
                evaluate({"short":bad,"long":z})
        src = Path(__file__).resolve().parents[1]/"tools/audit_dwell_detector_identification.py"
        raw = json.dumps({"short":z,"long":z}).encode()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"spec.json"
            path.write_bytes(raw)
            cmd = [sys.executable,str(src),str(path),"--expected-spec-sha256"]
            ok = subprocess.run(cmd+[sha256(raw).hexdigest()],capture_output=True,text=True)
            self.assertEqual(ok.returncode,0,ok.stderr)
            self.assertEqual(json.loads(ok.stdout)["sign"],"ZERO")
            self.assertNotEqual(subprocess.run(cmd+["0"*64],capture_output=True).returncode,0)
