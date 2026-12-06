import unittest
import numpy as np
try:
    import run_experiment_v2 as exp
except ModuleNotFoundError:
    exp = None


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(exp, 'Offline experiment has not been implemented')

    def test_persistence_and_linear_baselines_have_correct_horizons(self):
        x = np.array([[[1.], [2.], [3.], [4.]]])
        np.testing.assert_array_equal(exp.persistence(x), [[4., 4., 4.]])
        np.testing.assert_allclose(exp.linear_trend(x), [[7., 10., 16.]])

    def test_error_metrics_are_in_original_units(self):
        result = exp.errors(np.array([[0., 0., 0.], [0., 0., 0.]]), np.array([[1., 2., 3.], [-1., -2., -3.]]))
        np.testing.assert_array_equal(result['mae'], [1., 2., 3.])
        np.testing.assert_array_equal(result['rmse'], [1., 2., 3.])

    def test_synthetic_input_and_labels_come_from_one_consistent_trajectory(self):
        base = np.full(24, 25., dtype=np.float32)
        x, y, full = exp.inject_profile(base, 12, onset=7, rise_steps=6, rate=.5,
                                       kind='rise_hold', hold_steps=3, tau_steps=9, exponent=1.7, noise=np.zeros(24))
        self.assertEqual(x.shape, (12, 1))
        np.testing.assert_allclose(x[:8, 0], 25.)
        np.testing.assert_allclose(y, full[[14, 17, 23]])
        self.assertAlmostEqual(full[13], 26.)
        self.assertAlmostEqual(float(x[-1, 0]), 25.+4./6., places=5)

    def test_recovery_profile_falls_after_peak_and_hold(self):
        base = np.full(36, 25.)
        _, _, full = exp.inject_profile(base, 24, onset=12, rise_steps=6, rate=.5,
                                       kind='rise_recover', hold_steps=2, tau_steps=4, exponent=1.7, noise=np.zeros(36))
        self.assertAlmostEqual(full[20], 26.)
        self.assertLess(full[24], full[20])
        self.assertGreater(full[24], 25.)

    def test_alignment_uses_same_validation_origins_for_all_lookbacks(self):
        sets = {60: {'origin_times': np.array(['a','b','c'])},
                180: {'origin_times': np.array(['b','c'])},
                360: {'origin_times': np.array(['c'])}}
        np.testing.assert_array_equal(exp.common_origins(sets), ['c'])
        np.testing.assert_array_equal(exp.indices_for(sets[60], np.array(['c'])), [2])

    def test_classifier_threshold_counts_are_not_accuracy_on_unlabeled_data(self):
        truth=np.array([[1.,1.,1.],[0.,0.,0.]])
        pred=np.array([[0.,0.,0.],[1.,1.,1.]])
        r=exp.rapid_counts(truth,pred,np.array([0.,0.]))
        self.assertEqual(r,{'threshold_rise_15min':.5,'tp':0,'fp':1,'fn':1,'tn':0})

    def test_lstm_is_causal_and_output_shape_is_three_horizons(self):
        import torch
        model=exp.Forecaster()
        x=torch.zeros(2,12,1)
        self.assertEqual(tuple(model(x).shape),(2,3))
        self.assertFalse(model.lstm.bidirectional)
        # Zero-initialized residual head starts at the persistence forecast.
        x[:,-1,0]=2.
        np.testing.assert_array_equal(model(x).detach().numpy(),np.full((2,3),2.))


    def test_numpy_unicode_timestamp(self):
        import pandas as pd
        L=12
        idx=pd.date_range('2023-01-01',periods=L+12,freq='5min')
        data={'X':np.zeros((1,L,1),dtype=np.float32),'origin_times':np.array([str(idx[L-1])],dtype='U19'),'input_times':np.array([[str(t) for t in idx[:L]]]),'target_times':np.array([[str(idx[L-1+k]) for k in [3,6,12]]])}
        series=pd.DataFrame({'split':'train','temperature_eligible':True,'temperature':24.},index=idx)
        result,_=exp.make_synthetic(data,series,{'mean':24.,'std':1.},1,17,'train')
        self.assertEqual(result['X'].shape,(1,L,1))

if __name__=='__main__':
    unittest.main()
