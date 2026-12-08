import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.iv_repeat_history_forecast import fit, predict

class TestRepeatHistoryForecast(unittest.TestCase):
    def test_initial_none_and_unavailable_are_cold(self):
        m = fit([(1,2),(2,3),(1,2),(None,3),(4,1)], n_bins=5)
        for prior in (None,0,4):
            out = predict(m,prior)
            self.assertTrue(all(p == out["unconditional"] for p in out.values()))
        self.assertNotEqual(predict(m,1)["transition"],predict(m,1)["unconditional"])
        self.assertEqual([0,1,0,0,0],predict(m,1)["persistence"])
        with self.assertRaises(ValueError):
            predict({"schema":"forged","transition":{}},1)

    def test_detached_cli_only_takes_previous_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            train,model,query,out = [Path(tmp)/x for x in ("train","model","query","out")]
            train.write_text(json.dumps([[1,2],[2,3],[1,2],[None,1]]))
            base = [sys.executable,"-m","tools.iv_repeat_history_forecast"]
            subprocess.run([*base,"fit","--train",str(train),"--model",str(model),"--bins","5"],check=True)
            train.unlink()
            query.write_text("[1,null]")
            subprocess.run([*base,"predict","--model",str(model),"--queries",str(query),"--out",str(out)],check=True)
            m=json.loads(model.read_bytes())
            self.assertEqual(set(m),{"schema","transition"})
            self.assertEqual(json.loads(out.read_bytes()),[predict(m,1),predict(m,None)])
