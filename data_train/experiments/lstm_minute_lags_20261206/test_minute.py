import unittest
import numpy as np
import pandas as pd
import torch
try:
    import minute_core as c
except ImportError:c=None

class MinuteTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(c,'Minute features/data module absent')
    def test_lags_are_minutes_not_five_minute_steps(self):
        raw=(20+np.arange(61)*.1).astype(np.float32)[None,:]
        f=c.features(raw,[1,2,3,30])
        np.testing.assert_allclose(f[0,-1,[1,2,3,6]],[.2,.4,.6,6.],atol=1e-5)
        np.testing.assert_allclose(f[0,:,4:6],0)
    def test_thirty_minute_acceleration_uses_past_sixty(self):
        raw=(20+np.arange(61)**2*.001).astype(np.float32)[None,:]
        f=c.features(raw,[30])
        self.assertAlmostEqual(float(f[0,-1,7]),3.6,places=4)
        np.testing.assert_allclose(f[0,:60,7],0)
    def test_relative_features_offset_invariant(self):
        raw=np.linspace(20,21,61,dtype=np.float32)[None,:]
        np.testing.assert_allclose(c.features(raw,[1,2,3]),c.features(raw+4,[1,2,3]),atol=1e-5)
    def test_missing_minute_and_split_are_not_bridged(self):
        idx=pd.date_range('2023-01-01',periods=150,freq='1min')
        frame=pd.DataFrame({'temperature':24.,'eligible':True,'split':'train'},index=idx)
        full=c.windows(frame,'train');self.assertGreater(len(full['X_raw']),0)
        frame.loc[idx[75],'eligible']=False
        broken=c.windows(frame,'train');self.assertEqual(len(broken['X_raw']),0)
        frame.loc[idx[75],'eligible']=True;frame.loc[idx[75]:,'split']='validation'
        self.assertEqual(len(c.windows(frame,'train')['X_raw']),0)
    def test_synthetic_labels_are_actual_future_values(self):
        base=np.full((2,121),24.,dtype=np.float32)
        data={'full':base,'origin_times':np.array(['a','b'])}
        a,meta=c.synthetic(data,2,17,'train',mode='hard')
        np.testing.assert_array_equal(a['X_raw'],a['full'][:,:61])
        np.testing.assert_array_equal(a['y_raw'],a['full'][:,[75,90,120]])
    def test_negative_penalty_does_not_change_event_threshold(self):
        p=torch.tensor([[.7,0.,0.]],requires_grad=True);truth=torch.tensor([[.2,0.,0.]])
        c.negative_penalty(p,truth).backward();self.assertGreater(p.grad[0,0].item(),0)
    def test_gate_checks_all_normal_horizons_and_hard_fpr(self):
        self.assertTrue(c.gate([.09,.09,.09],[.1,.1,.1],0,0,.85,.08,.09))
        self.assertFalse(c.gate([.09,.11,.09],[.1,.1,.1],0,0,.85,.08,.09))
        self.assertFalse(c.gate([.09,.09,.09],[.1,.1,.1],0,0,.85,.08,.11))
        self.assertFalse(c.gate([.09,.09,.09],[.1,.1,.1],0,0,.79,.08,.09))

if __name__=='__main__':unittest.main()
