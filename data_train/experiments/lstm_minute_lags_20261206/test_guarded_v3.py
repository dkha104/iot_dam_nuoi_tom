import unittest
import numpy as np
import torch
import minute_core as c

try:
    import guarded_v3_core as g3
except ImportError:
    g3 = None


class GuardedV3Tests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(g3, 'guarded_v3_core absent')

    def test_single_lstm_and_inactive_bitwise_identity_after_update(self):
        torch.manual_seed(17)
        teacher = c.Forecaster()
        with torch.no_grad():
            teacher.lstm.weight_ih_l0[:, [1, 2, 3, 6]] = 0.0
            teacher.head.weight.normal_(0.0, 0.1)
        model = g3.BlockGuardedLSTM(teacher, threshold=0.15)
        self.assertEqual(sum(isinstance(m, torch.nn.LSTM) for m in model.modules()), 1)

        raw = np.stack([
            20.0 + np.arange(61) * 0.001,
            20.0 + np.maximum(np.arange(61) - 40, 0) * 0.04,
        ]).astype(np.float32)
        x, last, gate = g3.inputs(raw, 0.15)
        self.assertEqual(x.shape, (2, 61, 11))
        self.assertEqual(gate.tolist(), [0.0, 1.0])

        tx, tl, tg = torch.tensor(x), torch.tensor(last), torch.tensor(gate)
        teacher.eval()
        with torch.no_grad():
            baseline = teacher(torch.tensor(c.features(raw, [5, 15])), tl)
            before = model(tx, tl, tg)
        np.testing.assert_array_equal(before[0].numpy(), baseline[0].numpy())

        frozen_ih = model.lstm.weight_ih_l0.detach().clone()
        frozen_hh = model.lstm.weight_hh_l0.detach().clone()
        frozen_bih = model.lstm.bias_ih_l0.detach().clone()
        frozen_bhh = model.lstm.bias_hh_l0.detach().clone()
        frozen_head_w = model.head.weight.detach().clone()
        frozen_head_b = model.head.bias.detach().clone()

        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.002, weight_decay=0.0)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            pr = model(tx, tl, tg)
            loss = ((pr - (tl[:, None] + 1.0)) ** 2).mean() + 1e-4 * model.trainable_l2()
            loss.backward()
            opt.step()

        with torch.no_grad():
            after = model(tx, tl, tg)
        np.testing.assert_array_equal(after[0].numpy(), baseline[0].numpy())
        H = model.base_h + model.corr_h
        for k in range(4):
            rs, re = k * H, k * H + model.base_h
            np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[rs:re].numpy(), frozen_ih[rs:re].numpy())
            np.testing.assert_array_equal(model.lstm.weight_hh_l0.detach()[rs:re].numpy(), frozen_hh[rs:re].numpy())
            np.testing.assert_array_equal(model.lstm.bias_ih_l0.detach()[rs:re].numpy(), frozen_bih[rs:re].numpy())
            np.testing.assert_array_equal(model.lstm.bias_hh_l0.detach()[rs:re].numpy(), frozen_bhh[rs:re].numpy())
        np.testing.assert_array_equal(model.head.weight.detach().numpy(), frozen_head_w.numpy())
        np.testing.assert_array_equal(model.head.bias.detach().numpy(), frozen_head_b.numpy())

    def test_causal_extra_features_and_zero_gate_masking(self):
        raw = np.full((2, 61), 24.0, dtype=np.float32)
        raw[0, -1] = 24.10
        raw[1, 0] = 23.0
        raw[1, 15] = 23.4
        raw[1, -1] = 24.20
        x, last, gate = g3.inputs(raw, 0.15)
        self.assertEqual(gate.tolist(), [0.0, 1.0])
        np.testing.assert_array_equal(x[0, :, [1, 2, 3, 6, 8, 9, 10]], 0.0)
        self.assertAlmostEqual(float(x[1, 60, 8]), (24.20 - 23.4) / 0.5, places=5)
        self.assertAlmostEqual(float(x[1, 60, 9]), (24.20 - 23.0) / 0.5, places=5)
        # No future leak into earlier step t=30 when only t=60 changes
        raw2 = raw.copy()
        raw2[1, 60] = 25.0
        x2, _, _ = g3.inputs(raw2, 0.15)
        np.testing.assert_array_equal(x[1, :60, 1:], x2[1, :60, 1:])

    def test_strict_margin_gate_and_f1(self):
        self.assertTrue(g3.strict_margin_gate([0.02, 0.02, 0.05], [0.02, 0.02, 0.05], 0.0, 0.0, 0.84, 0.06, 0.0))
        self.assertFalse(g3.strict_margin_gate([0.02, 0.02, 0.05], [0.02, 0.02, 0.05], 0.0, 0.0, 0.84, 0.08, 0.0))
        self.assertFalse(g3.strict_margin_gate([0.021, 0.02, 0.05], [0.02, 0.02, 0.05], 0.0, 0.0, 0.84, 0.06, 0.0))
        self.assertAlmostEqual(g3.f1_score({'tp': 80, 'fp': 10, 'fn': 20}), 160 / 190, places=10)


if __name__ == '__main__':
    unittest.main()
