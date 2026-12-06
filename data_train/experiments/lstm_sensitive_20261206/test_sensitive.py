import unittest
import numpy as np
import torch
try:
    import sensitive_core as c
except ImportError:
    c=None

class SensitiveTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(c,'Sensitivity model not implemented')
    def test_features_use_only_observed_history(self):
        a=np.array([[[20.],[21.],[23.],[26.]]],dtype=np.float32)
        f=c.features(a)
        np.testing.assert_allclose(f[0,:,0],[-12,-10,-6,0])
        np.testing.assert_allclose(f[0,:,1],[0,2,4,6])
        np.testing.assert_allclose(f[0,:,2],[0,0,0,12])
        np.testing.assert_allclose(f[0,:,3],[0,0,2,2])
    def test_features_are_invariant_to_absolute_offset(self):
        a=np.array([[[20.],[20.5],[21.],[22.]]],dtype=np.float32)
        np.testing.assert_allclose(c.features(a),c.features(a+8))
    def test_zero_head_reconstructs_last_absolute_temperature(self):
        model=c.RelativeLSTM();a=torch.zeros((2,72,4))
        y=c.absolute_forecast(model(a),torch.tensor([24.,27.]))
        np.testing.assert_allclose(y.detach().numpy(),[[24]*3,[27]*3])
    def test_event_penalty_pushes_missed_positive_up(self):
        pred=torch.tensor([[0.1,0.,0.]],requires_grad=True)
        target=torch.tensor([[0.8,0.,0.]])
        c.event_penalty(pred,target).backward()
        self.assertLess(pred.grad[0,0].item(),0)
    def test_event_penalty_pushes_false_positive_down(self):
        pred=torch.tensor([[0.8,0.,0.]],requires_grad=True)
        c.event_penalty(pred,torch.zeros_like(pred)).backward()
        self.assertGreater(pred.grad[0,0].item(),0)
    def test_strict_gate_rejects_single_worse_horizon(self):
        self.assertFalse(c.strict_gate([.09,.11,.09],[.1,.1,.1],0,0,.01))
        self.assertTrue(c.strict_gate([.09,.1,.09],[.1,.1,.1],0,0,.09))
        self.assertFalse(c.strict_gate([.09,.1,.09],[.1,.1,.1],0,0,.11))
    def test_f2_uses_confusion_counts(self):
        self.assertAlmostEqual(c.f2({'tp':8,'fp':2,'fn':2}),.8)
        self.assertEqual(c.f2({'tp':0,'fp':0,'fn':10}),0.)
    def test_strict_rank_prioritizes_event_f2(self):
        self.assertLess(c.strict_rank(.9,.5,.06),c.strict_rank(.8,.2,.05))

if __name__=='__main__':unittest.main()
