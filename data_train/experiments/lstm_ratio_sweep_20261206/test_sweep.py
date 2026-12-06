import unittest
import numpy as np
try:
    import sweep_math as m
except ImportError:
    m=None

class SweepTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(m,'Sweep helpers not implemented')
    def test_counts_are_relative_to_real_and_nested(self):
        self.assertEqual(m.sample_count(3375,15),506)
        counts=[m.sample_count(3375,r) for r in [0,15,20,25,30,35,40,45,50]]
        self.assertEqual(counts,sorted(counts));self.assertEqual(counts[-1],1688)
    def test_score_normalizes_units_and_domains(self):
        self.assertAlmostEqual(m.balanced_score(.05,.5,.1,1.),.5)
        self.assertAlmostEqual(m.balanced_score(.1,1.,.1,1.),1.)
    def test_clear_knee_excludes_dominated_point(self):
        out=m.pareto_knee([0,15,20,25],[1,2,5,3],[5,2,1,4])
        self.assertEqual(out['knee_ratio'],15)
        self.assertEqual(out['pareto_ratios'],[0,15,20])
    def test_straight_tradeoff_has_no_knee(self):
        self.assertIsNone(m.pareto_knee([0,15,20],[1,2,3],[3,2,1])['knee_ratio'])
    def test_single_dominant_point_has_no_knee(self):
        self.assertIsNone(m.pareto_knee([0,15,20],[1,2,3],[1,2,3])['knee_ratio'])
    def test_future_rise_counts_and_undefined_precision(self):
        a=m.event_metrics(np.array([.6,.2]),np.array([.1,.1]))
        self.assertEqual(a['fn'],1);self.assertEqual(a['tn'],1)
        self.assertEqual(a['recall'],0.);self.assertIsNone(a['precision'])
    def test_normal_gate_checks_each_horizon(self):
        self.assertFalse(m.normal_feasible([.09,.11,.09],[.1,.1,.1],0.,0.))
        self.assertTrue(m.normal_feasible([.09,.10,.09],[.1,.1,.1],0.,0.))
        self.assertFalse(m.normal_feasible([.09,.10,.09],[.1,.1,.1],.01,0.))

if __name__=='__main__':unittest.main()
