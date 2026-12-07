import unittest,sys,importlib.util,json,subprocess
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'data_train/experiments/lstm_minute_lags_20261206'
MODEL=ROOT/'ml/temperature_180_seed17'

class RuntimeParity(unittest.TestCase):
    def test_cli_rejects_incomplete_nonfinite_and_non_numeric_history(self):
        for values in [([25]*61),([25]*180+[float('nan')]),([25]*180+[True]),([25]*180+[81])]:
            with self.subTest(last=values[-1],length=len(values)):
                result=subprocess.run([sys.executable,'-B',str(MODEL/'infer.py')],input=json.dumps({'values':values}),text=True,capture_output=True,timeout=20)
                self.assertNotEqual(result.returncode,0)
                self.assertEqual(result.stdout,'')
                self.assertIn('Expected 181 finite minute temperatures',result.stderr)

    def test_runtime_matches_locked_experiment(self):
        self.assertTrue((MODEL/'infer.py').exists(),'180-minute inference module missing')
        spec=importlib.util.spec_from_file_location('runtime180',MODEL/'infer.py');rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
        sys.path.insert(0,str(EXP));import compare_matched_lookback as experiment
        torch.set_num_threads(2)
        data=np.load(EXP/'matched_lookback_20261207/test.npz')['observed']
        base,last,x,g=rt.features(data)
        expected_x,expected_g=experiment.inputs(data,'L180_common')
        np.testing.assert_array_equal(x,expected_x.numpy());np.testing.assert_array_equal(g,expected_g.numpy())
        np.testing.assert_array_equal(base,experiment.mc.features(data[:,-61:],[5,15]))
        model=torch.jit.load(str(MODEL/'model.pt'));model.eval()
        with torch.no_grad():p=np.concatenate([model(*[torch.tensor(a[i:i+128]) for a in [base,last,x,g]]).numpy() for i in range(0,len(data),128)])
        expected=np.load(EXP/'matched_lookback_20261207/pred_L180_common_17_synthetic.npz')['prediction']
        np.testing.assert_allclose(p,expected,rtol=0,atol=1e-5)
        np.testing.assert_array_equal(p[:,0]-data[:,-1]>=.5,expected[:,0]-data[:,-1]>=.5)
        meta=json.loads((MODEL/'model.json').read_text());self.assertEqual(meta['seed'],17);self.assertFalse(meta['strict_validation'])
        real=experiment.old.windows_180(experiment.mc.minute_series(__import__('pandas').read_csv(ROOT/'data_train/pond_iot_2023_raw.csv')),'test')['X_raw']
        with torch.no_grad():actual=model(*[torch.tensor(a) for a in rt.features(real)]).numpy()
        expected_real=np.load(EXP/'matched_lookback_20261207/pred_L180_common_17_real.npz')['prediction']
        np.testing.assert_allclose(actual,expected_real,rtol=0,atol=1e-5)
        oldspec=importlib.util.spec_from_file_location('legacy',ROOT/'ml/temperature_v5/infer.py');legacy=importlib.util.module_from_spec(oldspec);oldspec.loader.exec_module(legacy)
        oldmodel=torch.jit.load(str(ROOT/'ml/temperature_v5/model.pt')).eval()
        with torch.no_grad():previous=np.concatenate([oldmodel(*[torch.tensor(a) for a in legacy.features(row[-61:])]).numpy() for row in real])
        np.testing.assert_allclose(actual,previous,rtol=0,atol=1e-5)

if __name__=='__main__':unittest.main()
