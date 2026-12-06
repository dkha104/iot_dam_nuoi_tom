"""Single block-partitioned LSTM with frozen normal dynamics and causal multi-lag correction."""
import copy
import numpy as np
import torch
from torch import nn
import minute_core as c

GATED_COLS = [1, 2, 3, 6, 8, 9, 10]
INPUT_DIM = 11
BASE_HIDDEN = 32
CORR_HIDDEN = 32
MLP_HIDDEN = 32


def inputs(raw, threshold=0.15):
    """Build causal 11-channel features and past-15-minute observed rise gate."""
    raw_arr = np.asarray(raw, dtype=np.float32)
    gate = (raw_arr[:, -1] - raw_arr[:, -16] >= threshold).astype(np.float32)
    x8 = c.features(raw_arr, [1, 2, 3, 5, 15, 30])
    x8[:, :, 7] = c.features(raw_arr, [5, 15])[:, :, 7]
    extra = np.zeros((raw_arr.shape[0], raw_arr.shape[1], 3), dtype=np.float32)
    extra[:, 45:, 0] = (raw_arr[:, 45:] - raw_arr[:, :-45]) / 0.5
    extra[:, 60:, 1] = (raw_arr[:, 60:] - raw_arr[:, :-60]) / 0.5
    extra[:, 30:, 2] = ((raw_arr[:, 30:] - raw_arr[:, 15:-15]) - (raw_arr[:, 15:-15] - raw_arr[:, :-30])) / 0.5
    x = np.concatenate([x8, extra], axis=-1)
    x[:, :, GATED_COLS] *= gate[:, None, None]
    return x, raw_arr[:, -1], gate


class BlockGuardedLSTM(nn.Module):
    """Single nn.LSTM combining frozen 32-unit normal core with trainable 32-unit correction block."""

    def __init__(self, teacher, threshold=0.15, input_dim=INPUT_DIM, corr_hidden=CORR_HIDDEN, mlp_hidden=MLP_HIDDEN):
        super().__init__()
        self.threshold = threshold
        self.base_h = BASE_HIDDEN
        self.corr_h = corr_hidden
        total_h = self.base_h + self.corr_h
        self.lstm = nn.LSTM(input_dim, total_h, batch_first=True)
        self.head = copy.deepcopy(teacher.head)
        for p in self.head.parameters():
            p.requires_grad_(False)
        self.correction = nn.Sequential(
            nn.Linear(self.corr_h, mlp_hidden),
            nn.SiLU(),
            nn.Linear(mlp_hidden, 3),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

        with torch.no_grad():
            for k in range(4):
                rs, re = k * total_h, k * total_h + self.base_h
                ts, te = k * 32, (k + 1) * 32
                self.lstm.weight_ih_l0[rs:re].zero_()
                self.lstm.weight_ih_l0[rs:re, :8].copy_(teacher.lstm.weight_ih_l0[ts:te])
                self.lstm.weight_ih_l0[rs:re, [1, 2, 3, 6]] = 0.0
                self.lstm.weight_hh_l0[rs:re, :self.base_h].copy_(teacher.lstm.weight_hh_l0[ts:te])
                self.lstm.weight_hh_l0[rs:re, self.base_h:] = 0.0
                self.lstm.bias_ih_l0[rs:re].copy_(teacher.lstm.bias_ih_l0[ts:te])
                self.lstm.bias_hh_l0[rs:re].copy_(teacher.lstm.bias_hh_l0[ts:te])

        for name in ['weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0']:
            param = getattr(self.lstm, name)
            mask = torch.ones_like(param)
            for k in range(4):
                mask[k * total_h : k * total_h + self.base_h] = 0.0
            self.register_buffer(f'grad_mask_{name}', mask)
            param.register_hook(lambda grad, buf_name=f'grad_mask_{name}': grad * getattr(self, buf_name))

    def trainable_l2(self):
        """L2 sum over trainable LSTM rows and correction MLP only (keeps frozen base rows drift-free)."""
        total_h = self.base_h + self.corr_h
        reg = self.lstm.weight_ih_l0.new_zeros(())
        for param in [self.lstm.weight_ih_l0, self.lstm.weight_hh_l0, self.lstm.bias_ih_l0, self.lstm.bias_hh_l0]:
            for k in range(4):
                reg = reg + (param[k * total_h + self.base_h : (k + 1) * total_h] ** 2).sum()
        for param in self.correction.parameters():
            reg = reg + (param ** 2).sum()
        return reg

    def forward(self, x, last, gate):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        base = self.head(h[:, :self.base_h])
        corr = self.correction(h[:, self.base_h:])
        return last[:, None] + 0.5 * (base + gate[:, None] * corr)


def weighted_negative_penalty(pred_delta, target_delta, neg_weight=2.5, temp=0.08):
    """Smooth threshold-consistent penalty on +15-minute >= 0.5 C boundary."""
    positive = (target_delta[:, 0] >= 0.5).to(pred_delta.dtype)
    weights = torch.where(positive.bool(), torch.ones_like(positive), torch.full_like(positive, neg_weight))
    loss = nn.functional.binary_cross_entropy_with_logits((pred_delta[:, 0] - 0.5) / temp, positive, reduction='none')
    return (loss * weights).sum() / weights.sum()


def f1_score(metric_dict):
    """Compute F1 from confusion counts; returns 0.0 when no TP/FP/FN."""
    tp, fp, fn = metric_dict['tp'], metric_dict['fp'], metric_dict['fn']
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def strict_margin_gate(maes, refs, real_fpr, reference_fpr, core_recall, core_fpr, hard_fpr, fpr_cap=0.075):
    """Strict non-degradation gate with explicit validation FPR margin below 10%."""
    return bool(
        np.all(np.asarray(maes) <= np.asarray(refs) + 1e-12)
        and real_fpr <= reference_fpr + 1e-12
        and core_recall >= 0.80
        and core_fpr <= fpr_cap
        and hard_fpr <= 0.05
    )
