import unittest
import numpy as np
import torch
import compare_matched_lookback as c

class MatchedStudyTests(unittest.TestCase):
    def test_same_origin_gate_and_shared_final_features(self):
        x,_,_=c.scenarios(410,4)
        a,g=c.inputs(x,'L60_common');b,h=c.inputs(x,'L180_common');d,j=c.inputs(x,'L180_long')
        self.assertEqual(a.shape[1],61);self.assertEqual(b.shape[1],181)
        self.assertTrue(torch.equal(g,h));self.assertTrue(torch.equal(g,j))
        self.assertTrue(torch.equal(a[:,-1],b[:,-1]))
        self.assertFalse(b[:,:,[3,4,6]].any())
        self.assertTrue(torch.equal(b[:,:,[0,1,2,5]],d[:,:,[0,1,2,5]]))

    def test_faults_are_observations_not_thermal_events(self):
        x,f,m=c.scenarios(411,6)
        for fam in ['sensor_drift','sensor_spike','sensor_stuck']:
            ix=m.family.eq(fam).to_numpy()
            self.assertTrue(np.all(f[ix,195]-f[ix,180]<.5))
            self.assertFalse(np.array_equal(x[ix],f[ix,:181]))

    def test_gate_off_protects_arbitrary_baseline(self):
        torch.manual_seed(7);model=c.Correction()
        with torch.no_grad():
            model.head[-1].weight.fill_(.5);model.head[-1].bias.fill_(1)
        x=torch.randn(4,61,7);base=torch.randn(4,3)
        self.assertTrue(torch.equal(model(x,torch.zeros(4),base),base))
        self.assertFalse(torch.equal(model(x,torch.ones(4),base),base))

if __name__=='__main__':unittest.main()
