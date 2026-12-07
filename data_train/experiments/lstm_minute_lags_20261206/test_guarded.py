import unittest
import numpy as np
import torch
import minute_core as c
try:
    import guarded_core as g
except ImportError:g=None

class GuardTests(unittest.TestCase):
    def setUp(self):self.assertIsNotNone(g,'Guarded model absent')
    def test_single_lstm_and_inactive_identity_after_update(self):
        torch.manual_seed(17)
        teacher=c.Forecaster()
        with torch.no_grad():teacher.head.weight.normal_(0,.1)
        model=g.Guarded(teacher,.15)
        self.assertEqual(sum(isinstance(m,torch.nn.LSTM) for m in model.modules()),1)
        raw=np.stack([20+np.arange(61)*.001,20+np.maximum(np.arange(61)-40,0)*.04]).astype(np.float32)
        x,last,gate=g.inputs(raw,.15)
        self.assertEqual(gate.tolist(),[0.,1.])
        tx=torch.tensor(x);tl=torch.tensor(last);tg=torch.tensor(gate)
        teacher.eval()
        with torch.no_grad():baseline=teacher(torch.tensor(c.features(raw,[5,15])),tl)
        before=model(tx,tl,tg).detach();np.testing.assert_array_equal(before[0],baseline[0])
        frozen=model.lstm.weight_ih_l0.detach().clone()
        opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.003,weight_decay=0.)
        loss=((model(tx,tl,tg)-(tl[:,None]+1.))**2).mean();loss.backward();opt.step()
        np.testing.assert_array_equal(model(tx,tl,tg).detach()[0],baseline[0])
        np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[:,[0,4,5,7]],frozen[:,[0,4,5,7]])
    def test_gate_uses_observed_past_fifteen_minutes(self):
        raw=np.full((1,61),24.,dtype=np.float32);raw[0,-1]=24.2
        _,_,gate=g.inputs(raw,.15);self.assertEqual(gate[0],1.)
        _,_,gate=g.inputs(raw,.25);self.assertEqual(gate[0],0.)

if __name__=='__main__':unittest.main()
