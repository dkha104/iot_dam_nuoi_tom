"""
Thí nghiệm LSTM V5 với cửa sổ đầu vào 180 phút (181 điểm: t-180..t)
và 4 kênh chênh lệch nhiệt độ: 15, 45, 90, 120 phút.

Cách chạy:
  - Chạy đủ 3 seed (17, 29, 43) x 80 epoch:
      python data_train/experiments/lstm_minute_lags_20261206/run_v5_lookback180_lags15_45_90_120.py
  - Chạy thử nhanh 1 seed:
      python data_train/experiments/lstm_minute_lags_20261206/run_v5_lookback180_lags15_45_90_120.py --seeds 17 --epochs 40
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import minute_core as mc
from checkpoint_selection import strict_event_metrics

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT.parent.parent / 'pond_iot_2023.csv'
OUT = ROOT / 'guarded_v5_lb180_lags15_45_90_120'

LOOKBACK = 180                 # 180 phút trước -> chuỗi dài 181 (t-180 .. t)
HORIZONS = [15, 30, 60]        # dự báo +15, +30, +60 phút
LAGS = [15, 45, 90, 120]       # 4 kênh chênh lệch nhiệt độ theo yêu cầu
ACCEL_LAGS = [15, 45]          # 2 kênh gia tốc bổ sung (tương tự V5)
INPUT_DIM = 1 + len(LAGS) + len(ACCEL_LAGS)  # 7 kênh: [diff_now, d15, d45, d90, d120, acc15, acc45]
BASE_COLS = [0, 1, 2]          # kênh cho nhánh nền (normal dynamics): diff_now, d15, d45
GATED_COLS = [3, 4, 5, 6]      # kênh mở khi qua cổng gate: d90, d120, acc15, acc45


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(name, value):
    with (OUT / name).open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2)


# ------------------------- 1. Cửa sổ 180 phút từ dữ liệu ao thật -------------------------
def windows_180(frame, partition):
    """Tạo các cửa sổ 241 phút liên tục (180 phút quá khứ + t=0 + 60 phút tương lai)."""
    assert (frame.index.to_series().diff().dropna() == pd.Timedelta(minutes=1)).all()
    eligible = (frame.eligible & frame.split.eq(partition) & frame.temperature.notna()).to_numpy()
    total_len = LOOKBACK + 1 + max(HORIZONS)  # 241 phút
    ends = np.flatnonzero(pd.Series(eligible).rolling(total_len).sum().eq(total_len).to_numpy()) - max(HORIZONS)
    ends = ends[frame.index[ends].minute % 5 == 0]
    xi = ends[:, None] + np.arange(-LOOKBACK, 1)                 # (N, 181)
    yi = ends[:, None] + np.array(HORIZONS)                      # (N, 3)
    fi = ends[:, None] + np.arange(-LOOKBACK, max(HORIZONS) + 1) # (N, 241)
    values = frame.temperature.to_numpy(dtype=np.float32)
    return {'X_raw': values[xi], 'y_raw': values[yi], 'full': values[fi]}


# ------------------------- 2. Đặc trưng đầu vào 180p + lags [15, 45, 90, 120] -------------------------
def build_features(raw):
    """Tính 7 kênh đặc trưng nhân quả trên chuỗi 181 phút và cổng gate kiểu V5."""
    raw_arr = np.asarray(raw, dtype=np.float32)
    if raw_arr.ndim == 1:
        raw_arr = raw_arr[None, :]
    n, length = raw_arr.shape
    assert length == LOOKBACK + 1, f'Cần chuỗi {LOOKBACK + 1} phút, nhận được {length}.'

    x = np.zeros((n, length, INPUT_DIM), dtype=np.float32)
    x[:, :, 0] = (raw_arr - raw_arr[:, -1, None]) / 0.5
    for col, lag in enumerate(LAGS, start=1):
        x[:, lag:, col] = (raw_arr[:, lag:] - raw_arr[:, :-lag]) / 0.5
    for offset, lag in enumerate(ACCEL_LAGS):
        col = 1 + len(LAGS) + offset
        x[:, 2 * lag:, col] = ((raw_arr[:, 2 * lag:] - raw_arr[:, lag:-lag]) - (raw_arr[:, lag:-lag] - raw_arr[:, :-2 * lag])) / 0.5

    # Cổng gate V5 (tăng >= 0.15°C trong 15p hoặc tăng nhanh liên tiếp 3p gần nhất)
    d = np.diff(raw_arr[:, -4:], axis=1)
    robust = np.median(raw_arr[:, -3:], axis=1) - np.median(raw_arr[:, -18:-15], axis=1)
    gate = ((robust >= 0.15) | ((d.sum(axis=1) >= 0.12) & (d.min(axis=1) > 0.015))).astype(np.float32)

    x[:, :, GATED_COLS] *= gate[:, None, None]
    return x, raw_arr[:, -1], gate


# ------------------------- 3. Bộ sinh kịch bản 241 phút (t=-180..+60) -------------------------
def generate_scenarios(seed, n, heldout=False):
    """Sinh các kịch bản biến cố nhiệt độ & nhiễu cảm biến trên trục thời gian -180..+60 phút."""
    rng = np.random.default_rng(seed)
    t = np.arange(-LOOKBACK, max(HORIZONS) + 1, dtype=float)  # 241 điểm, t=0 tại chỉ số 180
    origin_idx = LOOKBACK
    h15_idx = LOOKBACK + 15

    families = [
        'natural_diurnal',
        'natural_gate_crossing',
        'early_onset',
        'two_stage_heating',
        'sigmoid_heating',
        'oscillating_heating',
        'sensor_spike',
        'sensor_drift',
        'sensor_stuck',
        'threshold_linear',
        'threshold_saturation',
        'threshold_turnaround',
        'unobservable_future_onset',
    ]
    if heldout:
        families += ['heldout_exponential', 'heldout_turnaround', 'novel_logistic_decay']

    xs, fulls, metas = [], [], []
    for fam in families:
        for i in range(n):
            base_temp = rng.uniform(22.0, 32.0)
            diurnal = 0.04 * np.sin((t + rng.uniform(0, 100)) / 40.0)
            curve = np.zeros_like(t)
            noise_std = 0.012

            if fam == 'natural_diurnal':
                curve = rng.uniform(0.05, 0.25) * np.sin((t + rng.uniform(0, 180)) / 90.0)
            elif fam == 'natural_gate_crossing':
                amp = rng.uniform(0.18, 0.42)
                age = rng.uniform(15, 50)
                curve = amp * (1.0 - np.exp(-np.maximum(t + age, 0.0) / rng.uniform(12, 35)))
            elif fam == 'early_onset':
                age = rng.uniform(3, 18)
                rate = rng.uniform(0.04, 0.12)
                curve = rate * np.maximum(t + age, 0.0)
            elif fam == 'two_stage_heating':
                age = rng.uniform(20, 90)
                elapsed = np.maximum(t + age, 0.0)
                curve = 0.015 * elapsed + rng.uniform(0.04, 0.09) * np.maximum(t + rng.uniform(5, 25), 0.0)
            elif fam == 'sigmoid_heating':
                center = rng.uniform(-25, 10)
                scale = rng.uniform(6, 18)
                curve = rng.uniform(1.2, 3.5) / (1.0 + np.exp(-(t - center) / scale))
            elif fam == 'oscillating_heating':
                age = rng.uniform(10, 60)
                elapsed = np.maximum(t + age, 0.0)
                curve = rng.uniform(0.03, 0.09) * elapsed + 0.12 * np.sin(elapsed / 4.0) * (elapsed > 0)
            elif fam == 'sensor_spike':
                spike_t = rng.choice([-2, -1, 0])
                curve = rng.uniform(0.5, 1.5) * np.exp(-0.5 * ((t - spike_t) / rng.uniform(0.4, 0.9)) ** 2)
            elif fam == 'sensor_drift':
                age = rng.uniform(40, 140)
                curve = rng.uniform(0.005, 0.015) * np.maximum(t + age, 0.0)
            elif fam == 'sensor_stuck':
                diurnal = np.zeros_like(t)
                noise_std = 0.0
            elif fam in ('threshold_linear', 'threshold_saturation', 'threshold_turnaround'):
                age = rng.uniform(10, 80)
                elapsed = np.maximum(t + age, 0.0)
                if fam == 'threshold_linear':
                    curve = elapsed
                elif fam == 'threshold_saturation':
                    curve = 1.0 - np.exp(-elapsed / rng.uniform(15, 60))
                else:
                    curve = (1.0 - np.exp(-elapsed / rng.uniform(20, 70))) * np.exp(-np.maximum(t - rng.uniform(15, 40), 0.0) / rng.uniform(12, 40))
                delta = curve[h15_idx] - curve[origin_idx]
                desired = rng.uniform(0.32, 0.49) if i % 2 == 0 else rng.uniform(0.51, 0.68)
                curve = curve * (desired / max(delta, 1e-4))
            elif fam == 'unobservable_future_onset':
                start = rng.uniform(2, 10)
                curve = rng.uniform(0.08, 0.16) * np.maximum(t - start, 0.0)
            elif fam == 'heldout_exponential':
                age = rng.uniform(5, 45)
                curve = rng.uniform(1.2, 4.0) * (1.0 - np.exp(-np.maximum(t + age, 0.0) / rng.uniform(14, 55)))
            elif fam == 'heldout_turnaround':
                age = rng.uniform(5, 45)
                turn = rng.uniform(-4, 16)
                curve = rng.uniform(1.2, 4.0) * (1.0 - np.exp(-np.maximum(t + age, 0.0) / rng.uniform(14, 50)))
                curve *= np.exp(-np.maximum(t - turn, 0.0) / rng.uniform(10, 35))
            elif fam == 'novel_logistic_decay':
                curve = 1.0 / (1.0 + np.exp(-(t + rng.uniform(0, 35)) / rng.uniform(6, 18)))
                curve *= np.exp(-np.maximum(t - rng.uniform(-5, 20), 0.0) / rng.uniform(15, 45))
                curve *= rng.uniform(1.0, 3.0)

            truth = base_temp + diurnal + curve
            obs = truth + rng.normal(0.0, noise_std, len(t))
            xs.append(obs[: LOOKBACK + 1].astype(np.float32))
            fulls.append(truth.astype(np.float32))
            metas.append({'family': fam, 'case_id': f'{fam}-{i:04d}'})

    return np.asarray(xs, dtype=np.float32), np.asarray(fulls, dtype=np.float32), pd.DataFrame(metas)


# ------------------------- 4. Kiến trúc Teacher180 & BlockGuardedLSTM180 -------------------------
class BaseTeacher180(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(INPUT_DIM, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, last):
        y, _ = self.lstm(x)
        return last[:, None] + 0.5 * self.head(y[:, -1, :])


class BlockGuardedLSTM180(nn.Module):
    """Nhánh nền 32 unit đóng băng (từ teacher 180p) + nhánh hiệu chỉnh 32 unit học biến cố."""

    def __init__(self, teacher, base_h=32, corr_h=32, mlp_h=32):
        super().__init__()
        self.base_h = base_h
        self.corr_h = corr_h
        total_h = base_h + corr_h
        self.lstm = nn.LSTM(INPUT_DIM, total_h, batch_first=True)
        self.head = copy.deepcopy(teacher.head)
        for p in self.head.parameters():
            p.requires_grad_(False)
        self.correction = nn.Sequential(
            nn.Linear(corr_h, mlp_h),
            nn.SiLU(),
            nn.Linear(mlp_h, 3),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

        with torch.no_grad():
            for k in range(4):
                rs, re = k * total_h, k * total_h + base_h
                ts, te = k * base_h, (k + 1) * base_h
                self.lstm.weight_ih_l0[rs:re].copy_(teacher.lstm.weight_ih_l0[ts:te])
                self.lstm.weight_ih_l0[rs:re, GATED_COLS] = 0.0
                self.lstm.weight_hh_l0[rs:re, :base_h].copy_(teacher.lstm.weight_hh_l0[ts:te])
                self.lstm.weight_hh_l0[rs:re, base_h:] = 0.0
                self.lstm.bias_ih_l0[rs:re].copy_(teacher.lstm.bias_ih_l0[ts:te])
                self.lstm.bias_hh_l0[rs:re].copy_(teacher.lstm.bias_hh_l0[ts:te])

        for name in ['weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0']:
            param = getattr(self.lstm, name)
            mask = torch.ones_like(param)
            for k in range(4):
                mask[k * total_h: k * total_h + base_h] = 0.0
            self.register_buffer(f'grad_mask_{name}', mask)
            param.register_hook(lambda grad, buf_name=f'grad_mask_{name}': grad * getattr(self, buf_name))

    def trainable_l2(self):
        total_h = self.base_h + self.corr_h
        reg = self.lstm.weight_ih_l0.new_zeros(())
        for param in [self.lstm.weight_ih_l0, self.lstm.weight_hh_l0, self.lstm.bias_ih_l0, self.lstm.bias_hh_l0]:
            for k in range(4):
                reg = reg + (param[k * total_h + self.base_h: (k + 1) * total_h] ** 2).sum()
        for param in self.correction.parameters():
            reg = reg + (param ** 2).sum()
        return reg

    def forward(self, x, last, gate):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        base = self.head(h[:, :self.base_h])
        corr = self.correction(h[:, self.base_h:])
        return last[:, None] + 0.5 * (base + gate[:, None] * corr)


def train_teacher(train_real, val_real, seed, epochs=25):
    torch.manual_seed(seed)
    model = BaseTeacher180()
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    x_tr, last_tr, _ = build_features(train_real['X_raw'])
    x_tr[:, :, GATED_COLS] = 0.0
    x_va, last_va, _ = build_features(val_real['X_raw'])
    x_va[:, :, GATED_COLS] = 0.0

    xt, lt, yt = torch.tensor(x_tr), torch.tensor(last_tr), torch.tensor(train_real['y_raw'])
    xv, lv, yv = torch.tensor(x_va), torch.tensor(last_va), val_real['y_raw']
    best_mae, best_state = float('inf'), copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        ix = torch.randperm(len(xt))
        for b in ix.split(128):
            opt.zero_grad()
            p = model(xt[b], lt[b])
            loss = ((p - yt[b]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            if len(xv) > 0:
                pv = model(xv, lv).numpy()
                mae = float(np.abs(pv - yv).mean())
            else:
                pt = model(xt, lt).numpy()
                mae = float(np.abs(pt - train_real['y_raw']).mean())
        if np.isfinite(mae) and mae < best_mae:
            best_mae = mae
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def pred_teacher(teacher, raw):
    x, last, _ = build_features(raw)
    x[:, :, GATED_COLS] = 0.0
    teacher.eval()
    with torch.no_grad():
        return teacher(torch.tensor(x), torch.tensor(last)).numpy()


def pred_model(model, raw):
    x, last, gate = build_features(raw)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(last), torch.tensor(gate)).numpy()


def calc_metrics(full, x, p):
    y_true = full[:, [LOOKBACK + h for h in HORIZONS]]
    actual = (full[:, LOOKBACK + 15] - full[:, LOOKBACK]) >= 0.5
    forecast = (p[:, 0] - x[:, -1]) >= 0.5
    tp = int((actual & forecast).sum())
    fp = int((~actual & forecast).sum())
    fn = int((actual & ~forecast).sum())
    tn = int((~actual & ~forecast).sum())
    err = np.abs(p - y_true)
    return {
        'n': int(len(p)),
        'tp': tp,
        'fn': fn,
        'fp': fp,
        'tn': tn,
        'recall': float(tp / (tp + fn)) if (tp + fn) else None,
        'fpr': float(fp / (fp + tn)) if (fp + tn) else None,
        'mae': float(err.mean()),
        'mae_15': float(err[:, 0].mean()),
        'mae_30': float(err[:, 1].mean()),
        'mae_60': float(err[:, 2].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[17, 29, 43])
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--teacher-epochs', type=int, default=25)
    parser.add_argument('--train-n', type=int, default=300)
    parser.add_argument('--val-n', type=int, default=120)
    parser.add_argument('--test-n', type=int, default=300)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

    print(f'[1/4] Đọc dữ liệu ao thật từ {DATA_CSV} và tạo cửa sổ {LOOKBACK} phút...', flush=True)
    raw_df = pd.read_csv(DATA_CSV)
    m = mc.minute_series(raw_df)
    train_real = windows_180(m, 'train')
    val_real = windows_180(m, 'validation')
    test_real = windows_180(m, 'test')
    val_source = 'validation'
    if len(val_real['X_raw']) == 0 and len(train_real['X_raw']) >= 20:
        # Không có đoạn 241 phút liền mạch ở phân đoạn validation -> tách theo thời gian 15% cuối của train_real làm val_real.
        cut = int(len(train_real['X_raw']) * 0.85)
        val_real = {k: arr[cut:] for k, arr in train_real.items()}
        train_real = {k: arr[:cut] for k, arr in train_real.items()}
        val_source = 'train_tail_15pct_chronological'
    print(f'      Số cửa sổ ao thật (180p): train={len(train_real["X_raw"])}, val={len(val_real["X_raw"])} ({val_source}), test={len(test_real["X_raw"])}', flush=True)

    save_json('protocol_before_training.json', {
        'lookback_minutes': LOOKBACK,
        'horizons_minutes': HORIZONS,
        'lags_minutes': LAGS,
        'accel_lags_minutes': ACCEL_LAGS,
        'input_dim': INPUT_DIM,
        'seeds': args.seeds,
        'epochs': args.epochs,
        'teacher_epochs': args.teacher_epochs,
    })

    print('[2/4] Sinh tập train & validation 241 phút...', flush=True)
    tx, tf, tm = generate_scenarios(530172, args.train_n, heldout=False)
    vx, vf, vm = generate_scenarios(530173, args.val_n, heldout=False)
    inp = [torch.tensor(z) for z in build_features(tx)]
    y_train = torch.tensor(tf[:, [LOOKBACK + h for h in HORIZONS]])
    event_train = torch.tensor((tf[:, LOOKBACK + 15] - tf[:, LOOKBACK]) >= 0.5, dtype=torch.float32)
    natural_val = vm.family.isin(['natural_diurnal', 'natural_gate_crossing']).to_numpy()
    natural_train = torch.tensor(tm.family.isin(['natural_diurnal', 'natural_gate_crossing']).to_numpy())
    observable_val = ~vm.family.eq('unobservable_future_onset').to_numpy()

    models, teachers, hist, selection = {}, {}, [], []

    print('[3/4] Huấn luyện Teacher180 + BlockGuardedLSTM180...', flush=True)
    for seed in args.seeds:
        print(f'--- Seed {seed}: train teacher 180p ({args.teacher_epochs} epochs) ---', flush=True)
        base = train_teacher(train_real, val_real, seed, epochs=args.teacher_epochs)
        torch.save(base.state_dict(), OUT / f'teacher_seed{seed}.pt')
        teachers[seed] = base

        torch.manual_seed(seed)
        model = BlockGuardedLSTM180(base)
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0001)

        ref_mae = np.abs(pred_teacher(base, val_real['X_raw']) - val_real['y_raw']).mean(axis=0) if len(val_real['X_raw']) > 0 else None
        basev = pred_teacher(base, vx)
        base_tr = torch.tensor(pred_teacher(base, tx))

        best, state, info = float('inf'), None, None
        strict_best, strict_state, strict_info = float('inf'), None, None
        fallback_best, fallback_state, fallback_info = float('inf'), None, None

        for epoch in range(1, args.epochs + 1):
            model.train()
            ix = torch.randperm(len(tx))
            for b in ix.split(128):
                opt.zero_grad()
                p = model(*[z[b] for z in inp])
                mse = (((p - y_train[b]) ** 2) * torch.tensor([2.0, 1.0, 0.5])).mean()
                logits = (p[:, 0] - inp[1][b] - 0.5) / 0.1
                ce = nn.functional.binary_cross_entropy_with_logits(logits, event_train[b], reduction='none')
                weights = torch.where(event_train[b] > 0, 1.0, 3.0)
                preserve = ((p - base_tr[b]) ** 2).mean(dim=1)
                loss = mse + 0.6 * (ce * weights).mean() + 2.0 * (preserve * natural_train[b]).mean() + 1e-5 * model.trainable_l2()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            scheduler.step()

            pv = pred_model(model, vx)
            if ref_mae is not None:
                pr = pred_model(model, val_real['X_raw'])
                normal_ok = bool(np.all(np.abs(pr - val_real['y_raw']).mean(axis=0) <= ref_mae + 1e-8))
            else:
                normal_ok = True
            metrics = calc_metrics(vf[observable_val], vx[observable_val], pv[observable_val])
            synth_ok = True
            for fam in ['natural_diurnal', 'natural_gate_crossing']:
                mask = vm.family.eq(fam).to_numpy()
                synth_ok &= bool(
                    np.all(
                        np.abs(pv[mask] - vf[mask][:, [LOOKBACK + h for h in HORIZONS]]).mean(axis=0)
                        <= np.abs(basev[mask] - vf[mask][:, [LOOKBACK + h for h in HORIZONS]]).mean(axis=0) + 1e-8
                    )
                )
            strict_ok = normal_ok and synth_ok and strict_event_metrics(metrics)
            nat_mae = np.abs(pv[natural_val] - vf[natural_val][:, [LOOKBACK + h for h in HORIZONS]]).mean()
            base_nat_mae = np.abs(basev[natural_val] - vf[natural_val][:, [LOOKBACK + h for h in HORIZONS]]).mean()
            value = 1.0 - (metrics['recall'] or 0.0) + 2.0 * (metrics['fpr'] or 0.0) + 0.15 * metrics['mae'] + max(0.0, float(nat_mae - base_nat_mae))
            hist.append(dict(seed=seed, epoch=epoch, normal_ok=normal_ok, strict_ok=strict_ok, value=value, **metrics))

            if value < fallback_best:
                fallback_best, fallback_state = value, copy.deepcopy(model.state_dict())
                fallback_info = dict(seed=seed, epoch=epoch, validation=metrics, normal_ok=normal_ok, strict_qualified=False)
            if normal_ok and value < best:
                best, state = value, copy.deepcopy(model.state_dict())
                info = dict(seed=seed, epoch=epoch, validation=metrics, normal_ok=True)
            if strict_ok and value < strict_best:
                strict_best, strict_state = value, copy.deepcopy(model.state_dict())
                strict_info = dict(seed=seed, epoch=epoch, validation=metrics, normal_ok=True, strict_qualified=True)
            if epoch % 20 == 0 or epoch == args.epochs:
                print(f'seed={seed} epoch={epoch:02d}/{args.epochs} recall={metrics["recall"]:.3f} fpr={metrics["fpr"]:.3f} mae={metrics["mae"]:.4f} strict={strict_ok}', flush=True)

        if strict_state is not None:
            state, info = strict_state, strict_info
        elif state is not None:
            info['strict_qualified'] = False
        else:
            state, info = fallback_state, fallback_info
        torch.save(state, OUT / f'seed{seed}.pt')
        models[seed] = state
        selection.append(info)

    pd.DataFrame(hist).to_csv(OUT / 'history.csv', index=False)
    save_json('selection_before_test.json', {'selection': selection, 'hashes': {str(s): sha(OUT / f'seed{s}.pt') for s in args.seeds}})

    print('[4/4] Đánh giá cuối cùng trên tập Heldout Test & ao thật...', flush=True)
    x_test, full_test, meta_test = generate_scenarios(530174, args.test_n, heldout=True)
    rows, pres = [], []
    for seed in args.seeds:
        base = teachers[seed]
        model = BlockGuardedLSTM180(base)
        model.load_state_dict(models[seed])
        p = pred_model(model, x_test)
        for split_name, d in [('validation', val_real), ('test', test_real)]:
            a = pred_model(model, d['X_raw'])
            b = pred_teacher(base, d['X_raw'])
            pres.append({
                'seed': seed,
                'split': split_name,
                'mae_v5_lb180': np.abs(a - d['y_raw']).mean(axis=0).tolist(),
                'mae_teacher_lb180': np.abs(b - d['y_raw']).mean(axis=0).tolist(),
            })
        for fam in meta_test.family.unique():
            mask = meta_test.family.eq(fam).to_numpy()
            rows.append(dict(seed=seed, version='v5_lb180_lags15_45_90_120', family=fam, **calc_metrics(full_test[mask], x_test[mask], p[mask])))

    pd.DataFrame(rows).to_csv(OUT / 'metrics_per_seed.csv', index=False)
    means = pd.DataFrame(rows).groupby(['family', 'version']).mean(numeric_only=True).reset_index()
    means.to_csv(OUT / 'metrics_mean.csv', index=False)
    save_json('normal_preservation.json', pres)

    print('\n=== KẾT QUẢ V5 (lookback=180p, lags=[15, 45, 90, 120]) ===', flush=True)
    print(means[['family', 'recall', 'fpr', 'mae', 'mae_15', 'mae_30', 'mae_60']].to_string(index=False), flush=True)
    print(f'\nĐã lưu đầy đủ kết quả tại: {OUT}', flush=True)


if __name__ == '__main__':
    main()
