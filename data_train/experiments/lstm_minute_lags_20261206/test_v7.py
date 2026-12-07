import unittest
import numpy as np
import torch
import v7_core as c

class Tests(unittest.TestCase):
    def test_partition(self):
        cols=sum(list(c.GROUPS.values()),[])
        self.assertEqual(sorted(cols),list(range(27)))
        self.assertEqual(len(c.ARMS),14)
    def test_mask_and_equal_parameter_count(self):
        x=torch.randn(2,61,11);h=torch.randn(2,64);f=torch.randn(2,27)
        counts=[]
        for arm in c.ARMS:
            torch.manual_seed(17);m=c.Alarm(arm,27)
            counts.append(sum(p.numel() for p in m.parameters()))
            altered=f.clone();altered[:,m.mask==0]+=100
            torch.testing.assert_close(m(x,h,f),m(x,h,altered))
        self.assertEqual(len(set(counts)),1)
    def test_choose_priority(self):
        y=np.array([1,1,0,0,0,0],bool)
        fam=np.array(['rise','rise','rise','rise','real_normal','natural_diurnal'])
        p=np.array([.9,.85,.8,.2,.01,.01])
        z=c.choose(y,p,fam)
        self.assertTrue(z['strict']);self.assertEqual(z['macro_fpr'],0)

if __name__=='__main__':unittest.main()
