import unittest
import numpy as np
import torch
import v8_core as c

class Tests(unittest.TestCase):
    def test_mask_and_no_hidden_bypass(self):
        counts=[]
        for arm in c.ARMS:
            torch.manual_seed(17);m=c.Alarm(arm,27)
            x=torch.randn(2,61,11);h=torch.randn(2,64);f=torch.randn(2,27)
            altered=x.clone();altered[:,:,m.seq_mask==0]+=100
            ff=f.clone();ff[:,:4]+=100;ff[:,13:]+=100
            if not arm.endswith('_combo'):ff[:,4:13]+=100
            torch.testing.assert_close(m(x,h,f),m(altered,h+999,ff))
            counts.append(sum(p.numel() for p in m.parameters()))
        self.assertEqual(len(set(counts)),1)
    def test_expected_columns(self):
        m=c.Alarm('lag3_15_plain',27)
        self.assertEqual(np.flatnonzero(m.seq_mask.numpy()).tolist(),[0,3,5,7,8,9,10])
        self.assertEqual(len(c.ARMS),10)
    def test_generator(self):
        a=c.generate(77,3,True);b=c.generate(77,3,True)
        np.testing.assert_array_equal(a['X'],b['X'])
        self.assertEqual(len(a['X']),57)
        self.assertTrue(np.isfinite(a['X']).all())

if __name__=='__main__':unittest.main()
