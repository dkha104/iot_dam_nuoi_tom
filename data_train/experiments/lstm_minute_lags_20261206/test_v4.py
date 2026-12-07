import unittest
import numpy as np
import v4_core as v

class Tests(unittest.TestCase):
    def test_gate(self):
        x=np.full((3,61),25,dtype=np.float32)
        x[1,-3:]=[25.05,25.10,25.14]
        x[2,-1]=25.14
        self.assertEqual(v.inputs(x)[2].tolist(),[0,1,0])
    def test_generator(self):
        a=v.generate(123,4); b=v.generate(123,4)
        np.testing.assert_array_equal(a[0],b[0])
        self.assertEqual(a[0].shape,(40,61))
        self.assertTrue(np.isfinite(a[1]).all())

if __name__=='__main__': unittest.main()
