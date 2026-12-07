import unittest
import numpy as np
import v5_core as v

class Tests(unittest.TestCase):
    def test_spike_and_rise(self):
        x=np.full((3,61),25,dtype=np.float32)
        x[1,-1]=25.3;x[2,-3:]=[25.05,25.1,25.14]
        self.assertEqual(v.inputs(x)[2].tolist(),[0,0,1])
    def test_threshold_balance(self):
        x,y,m=v.generate(61,10)
        for kind in ['threshold_linear','threshold_saturation','threshold_turnaround']:
            a=y[m.family.eq(kind).to_numpy()]
            self.assertEqual(int(((a[:,75]-a[:,60])>=.5).sum()),5)
        a,b,_=v.generate(61,10)
        np.testing.assert_array_equal(x,a);np.testing.assert_array_equal(y,b)

if __name__=='__main__':unittest.main()
