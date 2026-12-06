"""Independent verification for guarded_v3: frozen weights, single LSTM, bitwise inactive identity, and recomputed metrics."""
import json
import numpy as np
import pandas as pd
import torch
import run_guarded_v3 as r

g3 = r.g3
c = r.c
e = r.e
ROOT = r.ROOT
DATA = r.DATA


def verify(out=r.OUT):
    protocol = json.loads((out / 'protocol_locked_before_training.json').read_text())
    for p, h in protocol['sha256'].items():
        assert e.sha(p) == h, f'Hash mismatch for {p}'
    for seed, h in protocol['teacher_hashes'].items():
        assert e.sha(DATA / 'models' / f'real_only_seed{seed}' / 'normal.pt') == h

    lock = json.loads((out / 'selection_locked_before_test.json').read_text())
    for p, h in lock['model_sha256'].items():
        assert e.sha(out / p) == h

    runs = json.loads((out / 'training_runs.json').read_text())
    scores = pd.read_csv(out / 'metrics_per_seed.csv')
    pred = pd.read_csv(out / 'predictions.csv')
    groups = {key: df for key, df in pred.groupby(['split', 'domain', 'gate', 'seed', 'policy'])}
    datasets = {(p, d): e.load_npz(DATA / f'{p}_{d}.npz') for p in ['validation', 'test'] for d in ['real', 'core', 'hard']}

    for run_info in runs:
        folder = out / 'models' / f'gate{round(run_info["gate"] * 100):02d}_seed{run_info["seed"]}'
        hist = pd.read_csv(folder / 'history.csv')
        assert len(hist) == protocol['epochs']
        assert run_info['examples_per_epoch'] == protocol['examples_per_epoch']
        for policy, info in run_info['checkpoints'].items():
            x = hist[hist.epoch == info['epoch']].iloc[0]
            if policy == 'diagnostic':
                assert x.diagnostic_score <= hist.diagnostic_score.min() + 1e-12
            else:
                assert x.strict_feasible
                best_row = (
                    hist[hist.strict_feasible]
                    .sort_values(['core_f1', 'core_fpr', 'core_mae', 'real_mae'], ascending=[False, True, True, True])
                    .iloc[0]
                )
                assert x.epoch == best_row.epoch
            gate_ok, _, _ = r.assess(info['validation'], run_info['reference'])
            assert gate_ok == info['strict_feasible']

    inactive_total = 0
    for row in scores.itertuples():
        data = datasets[(row.split, row.domain)]
        base = r.teacher(row.seed)
        model = g3.BlockGuardedLSTM(base, threshold=row.gate)
        model.load_state_dict(
            torch.load(out / 'models' / f'gate{round(row.gate * 100):02d}_seed{row.seed}' / f'{row.policy}.pt', weights_only=True, map_location='cpu')
        )
        assert sum(isinstance(m, torch.nn.LSTM) for m in model.modules()) == 1

        total_h = model.base_h + model.corr_h
        for k in range(4):
            rs, re = k * total_h, k * total_h + model.base_h
            ts, te = k * 32, (k + 1) * 32
            np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[rs:re, [0, 4, 5, 7]].numpy(), base.lstm.weight_ih_l0.detach()[ts:te, [0, 4, 5, 7]].numpy())
            np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[rs:re, g3.GATED_COLS].numpy(), 0.0)
            np.testing.assert_array_equal(model.lstm.weight_hh_l0.detach()[rs:re, :32].numpy(), base.lstm.weight_hh_l0.detach()[ts:te].numpy())
            np.testing.assert_array_equal(model.lstm.weight_hh_l0.detach()[rs:re, 32:].numpy(), 0.0)
            np.testing.assert_array_equal(model.lstm.bias_ih_l0.detach()[rs:re].numpy(), base.lstm.bias_ih_l0.detach()[ts:te].numpy())
            np.testing.assert_array_equal(model.lstm.bias_hh_l0.detach()[rs:re].numpy(), base.lstm.bias_hh_l0.detach()[ts:te].numpy())
        for name in ['weight', 'bias']:
            np.testing.assert_array_equal(getattr(model.head, name).detach().numpy(), getattr(base.head, name).detach().numpy())

        p = r.predict(model, data, row.gate)
        baseline = r.s.predict(base, data, [5, 15])
        raw_x = data['X_raw']
        off = (raw_x[:, -1] - raw_x[:, -16]) < row.gate
        np.testing.assert_array_equal(p[off], baseline[off])
        inactive_total += int(off.sum())

        a = groups[(row.split, row.domain, row.gate, row.seed, row.policy)]
        for j, h in enumerate([15, 30, 60]):
            b = a[a.horizon == h]
            assert b.origin.tolist() == data['origin_times'].tolist() and b.target.tolist() == data['target_times'][:, j].tolist()
            np.testing.assert_allclose(b.predicted, p[:, j], atol=1e-6, rtol=0)
            np.testing.assert_allclose(b.actual, data['y_raw'][:, j], atol=1e-10, rtol=0)
            assert abs(abs(b.predicted - b.actual).mean() - getattr(row, f'mae_{h}')) < 1e-10
            np.testing.assert_array_equal(b.active.to_numpy(bool), ~off)
            np.testing.assert_array_equal(b.loc[off, 'predicted'], b.loc[off, 'baseline'])

        residual = a.predicted - a.actual
        np.testing.assert_allclose([abs(residual).mean(), np.sqrt((residual ** 2).mean())], [row.mae, row.rmse], atol=1e-10)
        b = a[a.horizon == 15]
        truth = (b.actual - b['last']) >= 0.5
        forecast = (b.predicted - b['last']) >= 0.5
        tp = int((truth & forecast).sum())
        fp = int((~truth & forecast).sum())
        fn = int((truth & ~forecast).sum())
        tn = int((~truth & ~forecast).sum())
        assert [tp, fp, fn, tn] == [row.tp, row.fp, row.fn, row.tn]
        for name, n, den in [('recall', tp, tp + fn), ('precision', tp, tp + fp), ('fpr', fp, fp + tn)]:
            if den:
                assert abs(getattr(row, name) - n / den) < 1e-10
            else:
                assert pd.isna(getattr(row, name))

    if lock['strict_selected']:
        selected = lock['strict_selected']
        assert selected == min(lock['strict_candidates'], key=lambda a: a['rank'])
        rr = [run_info for run_info in runs if run_info['gate'] == selected['gate']]
        assert len(rr) == 3
        assert all(run_info['checkpoints']['strict']['strict_feasible'] for run_info in rr)
    assert lock['diagnostic_selected'] == min(lock['diagnostic_candidates'], key=lambda a: a['mean_score'])

    av = pd.read_csv(out / 'metrics_mean.csv')
    sd = pd.read_csv(out / 'metrics_seed_std.csv')
    for key, df in scores.groupby(['split', 'domain', 'gate', 'policy']):
        a, b = av, sd
        for k, v in zip(['split', 'domain', 'gate', 'policy'], key):
            a = a[a[k] == v]
            b = b[b[k] == v]
        for col in ['mae', 'mae_15', 'mae_30', 'mae_60', 'tp', 'fp', 'fn', 'tn']:
            np.testing.assert_allclose([a[col].iloc[0], b[col].iloc[0]], [df[col].mean(), df[col].std(ddof=0)], atol=1e-10)

    result = {
        'all_checks_passed': True,
        'checkpoint_metric_groups_reproduced': len(scores),
        'checkpoint_hashes_verified': len(lock['model_sha256']),
        'inactive_window_predictions_exactly_preserved': inactive_total,
        'single_lstm_verified': True,
        'frozen_weights_bitwise_unchanged': True,
        'future_event_threshold_still_05C': True,
        'paired_teacher_strict_margin_verified': True,
        'review': 'local self-verification',
        'verification_script_sha256': e.sha(__file__),
    }
    e.save_json(out / 'verification.json', result)
    print(out.name, json.dumps(result))


if __name__ == '__main__':
    torch.set_num_threads(4)
    verify(r.OUT)
