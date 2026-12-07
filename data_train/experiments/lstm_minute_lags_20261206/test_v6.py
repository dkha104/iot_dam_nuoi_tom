import unittest
import numpy as np
import torch
import v6_core as v

class Tests(unittest.TestCase):
    def test_features_constant_and_linear(self):
        x=np.array([np.full(61,25.),25+np.arange(61)*.02],np.float32)
        f=v.features(x)
        self.assertTrue(np.isfinite(f).all())
        self.assertAlmostEqual(float(f[0,0]),0,places=5)
        self.assertAlmostEqual(float(f[1,0]),.02,places=5)
        self.assertAlmostEqual(float(f[1,4]),0,places=5)
    def test_bidirectional_uses_both_final_states(self):
        model=v.Alarm('bi',7)
        seq=torch.randn(3,61,11);f=torch.randn(3,7);h=torch.randn(3,64)
        _,(state,_)=model.encoder(seq)
        want=model.head(torch.cat([state[-2],state[-1],f],dim=1)).squeeze(1)
        torch.testing.assert_close(model(seq,h,f),want)
    def test_threshold_metrics(self):
        y=np.array([True,True,False,False]);p=np.array([.9,.6,.7,.1])
        m=v.metrics(y,p,.5)
        self.assertEqual((m['tp'],m['fp'],m['fn'],m['tn']),(2,1,0,1))

if __name__=='__main__':unittest.main()
