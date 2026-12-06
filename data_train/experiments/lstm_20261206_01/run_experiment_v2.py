"""Reproducible offline LSTM experiment. No network, app, database or hardware access.
All output paths must be new. Source datasets and environments are read-only.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn

CONFIG = {
    'architecture': 'unidirectional LSTM(1,32) -> Linear(32,3) + last observed standardized value',
    'hidden_size': 32, 'layers': 1, 'dropout': 0., 'loss': 'MSE_standardized',
    'optimizer': 'Adam', 'learning_rate': .001, 'weight_decay': .0001,
    'batch_size': 128, 'max_epochs': 60, 'patience': 10, 'min_delta_original_units': .00001,
    'gradient_clip': 1., 'seeds': [17, 29, 43], 'lookbacks_minutes': [60, 180, 360],
    'horizons_minutes': [15, 30, 60], 'augmentation_ratios_vs_real_count': [.10, .25],
    'synthetic_train_seed': 20261206, 'synthetic_stress_seed': 20261207,
    'synthetic_train_rates_degC_per_15min': [.25, .5, 1.],
    'synthetic_stress_rates_degC_per_15min': [.35, .75, .9],
    'synthetic_train_rise_steps': [6, 9, 12], 'synthetic_stress_rise_steps': [7, 10, 13],
    'profiles': ['rise_hold', 'accelerating_hold', 'rise_recover'],
    'synthetic_assumption': 'Hypothetical additive temperature perturbations; onset already visible 10-30 min before forecast. Not validated pond thermodynamics or prediction of an unseen external intervention.',
    'selection': 'Mean validation MAE across 3 horizons and 3 seeds; identical common validation origins across lookbacks. Each checkpoint selected by that real validation MAE only.',
    'augmentation_selection': 'Freeze real-only selected lookback; same architecture, initialization seeds, scaler, validation origins and maximum optimizer-step budget for A/B/C. No refit of scaler.',
    'epoch_sampling': 'Shuffle combined pool; take N_real examples per epoch without replacement, thus equal steps per epoch for A/B/C. Synthetic pool ratio is relative to N_real, not final total.',
    'baseline_linear': 'OLS on last 12 points (1 hour), extrapolate +3,+6,+12 five-minute steps',
    'baseline_persistence': 'Last observed value at all three horizons',
    'test_policy': 'Load test arrays only after model/checkpoint/lookback selection is locked. Report real test and hypothetical stress test separately; do not tune on either.',
    'validation_bias': 'Prepared quality gates select clean intervals retrospectively. Test errors are conditional on that selection, not accuracy across excluded pH events.',
    'device': 'cpu', 'torch_threads': 4,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def save_csv(path, data):
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        pd.DataFrame(data).to_csv(f, index=False)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def persistence(x):
    return np.repeat(np.asarray(x)[:, -1, 0, None], 3, axis=1)


def linear_trend(x):
    a = np.asarray(x)[:, -12:, 0]
    t = np.arange(a.shape[1], dtype=float)
    centered = t - t.mean()
    slope = (a * centered).sum(axis=1) / (centered * centered).sum()
    return a.mean(axis=1)[:, None] + slope[:, None] * ((len(t)-1-t.mean()) + np.array([3., 6., 12.]))


def errors(truth, prediction):
    residual = np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float)
    return {'mae': np.abs(residual).mean(axis=0).tolist(),
            'rmse': np.sqrt(np.square(residual).mean(axis=0)).tolist(),
            'bias': residual.mean(axis=0).tolist(), 'mean_mae': float(np.abs(residual).mean())}


def rapid_counts(truth, prediction, last):
    actual = np.asarray(truth)[:, 0] - last >= .5
    predicted = np.asarray(prediction)[:, 0] - last >= .5
    return {'threshold_rise_15min': .5, 'tp': int((actual & predicted).sum()),
            'fp': int((~actual & predicted).sum()), 'fn': int((actual & ~predicted).sum()), 'tn': int((~actual & ~predicted).sum())}


def common_origins(sets):
    return np.array(sorted(set.intersection(*(set(v['origin_times'].tolist()) for v in sets.values()))))


def indices_for(data, times):
    mapping = {t: i for i, t in enumerate(data['origin_times'])}
    return np.array([mapping[t] for t in times], dtype=int)


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, CONFIG['hidden_size'], num_layers=1, batch_first=True)
        self.head = nn.Linear(CONFIG['hidden_size'], 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]) + x[:, -1, :]


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(x, dtype=torch.float32)).cpu().numpy()


def train_model(x, y, val, scaler, seed, epoch_samples, folder, label, progress):
    started = time.perf_counter()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Forecaster()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    xt, yt = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed + 10000)
    history, best, best_state, stale, best_epoch = [], float('inf'), None, 0, 0
    folder.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, CONFIG['max_epochs'] + 1):
        model.train()
        order = torch.randperm(len(xt), generator=generator)[:epoch_samples]
        loss_sum, seen = 0., 0
        for start in range(0, len(order), CONFIG['batch_size']):
            rows = order[start:start+CONFIG['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(xt[rows]), yt[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'])
            optimizer.step()
            loss_sum += float(loss.detach()) * len(rows); seen += len(rows)
        vp = predict(model, val['X']) * scaler['std'] + scaler['mean']
        score = errors(val['y_raw'], vp)['mean_mae']
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation loss')
        history.append({'epoch': epoch, 'train_mse_scaled': loss_sum / seen, 'validation_mae_original': score})
        if score < best - CONFIG['min_delta_original_units']:
            best, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            progress(f'{label} seed={seed} epoch={epoch} val_MAE={score:.6f} best={best:.6f}')
        if stale >= CONFIG['patience']:
            break
    model.load_state_dict(best_state)
    with (folder/'weights.pt').open('xb') as f:
        torch.save(best_state, f)
    save_csv(folder/'history.csv', history)
    info = {'label': label, 'seed': seed, 'best_epoch': best_epoch, 'epochs_run': len(history),
            'validation_mae': best, 'train_pool_samples': len(x), 'examples_per_epoch': epoch_samples,
            'optimizer_steps_per_epoch': math.ceil(epoch_samples / CONFIG['batch_size']),
            'elapsed_seconds': time.perf_counter()-started, 'parameter_count': sum(p.numel() for p in model.parameters()),
            'scaler': scaler, 'lookback_points': x.shape[1], 'architecture': CONFIG['architecture']}
    save_json(folder/'model_info.json', info)
    progress(f'FINISHED {label} seed={seed} best_epoch={best_epoch} best_val_MAE={best:.6f}')
    return model, info


def inject_profile(base, lookback, onset, rise_steps, rate, kind, hold_steps, tau_steps, exponent, noise):
    elapsed = np.maximum(np.arange(len(base))-onset, 0).astype(float)
    fraction = np.clip(elapsed / rise_steps, 0., 1.)
    amplitude = rate * rise_steps / 3.
    offset = amplitude * (fraction ** exponent if kind == 'accelerating_hold' else fraction)
    if kind == 'rise_recover':
        after = np.maximum(elapsed-rise_steps-hold_steps, 0.)
        offset = np.where(elapsed > rise_steps+hold_steps, amplitude*np.exp(-after/tau_steps), offset)
    elif kind not in ['rise_hold', 'accelerating_hold']:
        raise ValueError('Unknown synthetic profile')
    full = np.asarray(base, dtype=float) + offset + np.asarray(noise)
    x = full[:lookback, None].astype(np.float32)
    y = full[lookback-1 + np.array([3, 6, 12])].astype(np.float32)
    return x, y, full.astype(np.float32)


def make_synthetic(data, source_series, scaler, count, seed, partition, stress=False):
    rng = np.random.default_rng(seed)
    choices = rng.choice(len(data['X']), size=count, replace=False)
    L = data['X'].shape[1]
    xs, ys, fulls, bases, metas = [], [], [], [], []
    for j, source_idx in enumerate(choices):
        origin = pd.Timestamp(str(data['origin_times'][source_idx]))
        idx = pd.date_range(origin-pd.Timedelta(minutes=5*(L-1)), periods=L+12, freq='5min')
        rows = source_series.loc[idx]
        if not rows.split.eq(partition).all() or not rows.temperature_eligible.all():
            raise ValueError('Synthetic base crosses partition or quality boundary')
        base = rows.temperature.to_numpy(float)
        rate = float(rng.choice(CONFIG['synthetic_stress_rates_degC_per_15min'] if stress else CONFIG['synthetic_train_rates_degC_per_15min']))
        rise = int(rng.choice(CONFIG['synthetic_stress_rise_steps'] if stress else CONFIG['synthetic_train_rise_steps']))
        kind = CONFIG['profiles'][j % 3]
        age = int(rng.integers(2, 7))
        onset = L-1-age
        hold = int(rng.choice([1, 4, 7] if stress else [2, 3, 5]))
        tau = int(rng.choice([7, 11, 17] if stress else [6, 9, 15]))
        exponent = float(rng.choice([1.3, 2.1] if stress else [1.5, 2.]))
        noise_std = .015 if stress else .01
        noise = rng.normal(0., noise_std, len(base)) * (np.arange(len(base)) >= onset)
        x, y, full = inject_profile(base, L, onset, rise, rate, kind, hold, tau, exponent, noise)
        xs.append((x-scaler['mean'])/scaler['std']); ys.append(y); fulls.append(full); bases.append(base)
        metas.append({'case_id': f'{partition}-synthetic-{j:04d}', 'source_type': 'synthetic', 'base_partition': partition,
                      'base_origin': str(origin), 'base_input_start': str(idx[0]), 'base_last_target': str(idx[-1]),
                      'base_window_index': int(source_idx), 'profile': kind, 'onset_index': onset, 'rise_steps': rise,
                      'rate_degC_per_15min': rate, 'hold_steps': hold, 'tau_steps': tau, 'exponent': exponent,
                      'noise_std': noise_std, 'generator_seed': seed})
    result = {'X': np.asarray(xs, dtype=np.float32), 'y_raw': np.asarray(ys, dtype=np.float32),
              'full_trajectory': np.asarray(fulls, dtype=np.float32), 'base_trajectory': np.asarray(bases, dtype=np.float32),
              'origin_times': data['origin_times'][choices], 'target_times': data['target_times'][choices],
              'input_times': data['input_times'][choices], 'case_ids': np.array([m['case_id'] for m in metas])}
    result['y_scaled'] = ((result['y_raw']-scaler['mean'])/scaler['std']).astype(np.float32)
    return result, metas


def save_npz(path, data):
    with Path(path).open('xb') as f:
        np.savez_compressed(f, **data)


def run(dataset, output):
    started = time.perf_counter()
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    def progress(text):
        print(text, flush=True)
        with (output/'progress.log').open('a', encoding='utf-8') as f:
            f.write(text+'\n')
    torch.set_num_threads(CONFIG['torch_threads']); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((dataset/'artifact_manifest.json').read_text(encoding='utf-8'))
    if not all(sha(dataset/p) == details['sha256'] for p, details in manifest.items()):
        raise ValueError('Prepared dataset checksum mismatch')
    save_json(output/'protocol_locked_before_training.json', {**CONFIG, 'dataset': str(dataset),
              'prepared_manifest_sha256': sha(dataset/'artifact_manifest.json'), 'script_sha256': sha(__file__),
              'python': platform.python_version(), 'executable': os.sys.executable, 'torch': torch.__version__,
              'numpy': np.__version__, 'pandas': pd.__version__})
    models, selection_rows, selected, val_sets, scalers = {}, [], {}, {}, {}
    for metric in ['temperature', 'ph']:
        scaler = json.loads((dataset/metric/'scaler_train_only.json').read_text(encoding='utf-8'))
        scalers[metric] = scaler
        vals = {L: load_npz(dataset/metric/f'validation_lookback_{L:03d}min.npz') for L in CONFIG['lookbacks_minutes']}
        common = common_origins(vals)
        save_json(output/f'{metric}_common_validation_origins.json', common.tolist())
        progress(f'{metric}: common validation origins={len(common)}; test arrays not loaded')
        val_sets[metric] = {}
        for L in CONFIG['lookbacks_minutes']:
            tr = load_npz(dataset/metric/f'train_lookback_{L:03d}min.npz')
            indices = indices_for(vals[L], common)
            va = {k: v[indices] for k,v in vals[L].items()}
            val_sets[metric][L] = va
            for seed in CONFIG['seeds']:
                label = f'{metric}_real_L{L}'
                model, info = train_model(tr['X'], tr['y_scaled'], va, scaler, seed, len(tr['X']),
                                         output/'models'/f'{label}_seed{seed}', label, progress)
                models[(metric,L,'real',seed)] = model
                selection_rows.append({'metric': metric, 'lookback_minutes': L, 'variant': 'real', **info})
        best = min(CONFIG['lookbacks_minutes'], key=lambda L: np.mean([r['validation_mae'] for r in selection_rows if r['metric']==metric and r['lookback_minutes']==L]))
        selected[metric] = best
        progress(f'SELECTED {metric}: lookback={best} min by common real validation MAE')
    L = selected['temperature']; scaler = scalers['temperature']
    tr = load_npz(dataset/'temperature'/f'train_lookback_{L:03d}min.npz')
    series = pd.read_csv(dataset/'series_5min_with_quality.csv', parse_dates=['timestamp']).set_index('timestamp')
    # Source lineage is asserted inside generation; train augmentation cannot draw from validation/test.
    pool, meta = make_synthetic(tr, series.loc[series.split.eq('train')], scaler, int(round(len(tr['X'])*.25)),
                                CONFIG['synthetic_train_seed'], 'train')
    save_npz(output/'synthetic_train_pool_25pct.npz', pool)
    save_csv(output/'synthetic_train_lineage.csv', meta)
    for ratio in CONFIG['augmentation_ratios_vs_real_count']:
        n = int(round(len(tr['X'])*ratio)); variant = f'aug{int(ratio*100)}'
        x = np.concatenate([tr['X'], pool['X'][:n]])
        y = np.concatenate([tr['y_scaled'], pool['y_scaled'][:n]])
        for seed in CONFIG['seeds']:
            label = f'temperature_{variant}_L{L}'
            model, info = train_model(x, y, val_sets['temperature'][L], scaler, seed, len(tr['X']),
                                     output/'models'/f'{label}_seed{seed}', label, progress)
            models[('temperature',L,variant,seed)] = model
            selection_rows.append({'metric': 'temperature', 'lookback_minutes': L, 'variant': variant, 'synthetic_samples': n, **info})
    save_json(output/'training_runs.json', selection_rows)
    save_json(output/'selection_locked_before_test.json', {'selected_lookbacks': selected,
              'criterion': CONFIG['selection'], 'variants_frozen': ['real','aug10','aug25'],
              'model_files_sha256': {str(p.relative_to(output)).replace('\\','/'): sha(p) for p in (output/'models').rglob('weights.pt')},
              'note': 'No test arrays loaded before this lock; no hyperparameter changes after it.'})
    progress('ALL MODELS FROZEN. Starting real and hypothetical stress test evaluation.')
    scores, predictions = [], []
    def evaluate(metric, variant, seed, domain, data, pred, unit_scaler):
        err = errors(data['y_raw'], pred)
        last = data['X'][:,-1,0]*unit_scaler['std']+unit_scaler['mean']
        rapid = rapid_counts(data['y_raw'], pred, last) if metric=='temperature' else {}
        for h, minute in enumerate(CONFIG['horizons_minutes']):
            scores.append({'metric': metric, 'variant': variant, 'seed': seed, 'domain': domain,
                           'lookback_minutes': selected[metric], 'horizon_minutes': minute, 'n': len(pred),
                           'mae': err['mae'][h], 'rmse': err['rmse'][h], 'bias': err['bias'][h], **rapid})
            for i in range(len(pred)):
                predictions.append({'metric': metric, 'variant': variant, 'seed': seed, 'domain': domain,
                                    'origin_time': data['origin_times'][i], 'target_time': data['target_times'][i,h],
                                    'horizon_minutes': minute, 'last_observed': float(last[i]),
                                    'actual': float(data['y_raw'][i,h]), 'predicted': float(pred[i,h])})
    for metric in ['temperature','ph']:
        L = selected[metric]; sc = scalers[metric]
        real = load_npz(dataset/metric/f'test_lookback_{L:03d}min.npz')
        cases = [('real_test', real)]
        if metric=='temperature':
            stress, stress_meta = make_synthetic(real, series.loc[series.split.eq('test')], sc, min(300,len(real['X'])),
                                                CONFIG['synthetic_stress_seed'], 'test', stress=True)
            save_npz(output/'synthetic_stress_test.npz', stress)
            save_csv(output/'synthetic_stress_lineage.csv', stress_meta)
            cases.append(('synthetic_stress_test', stress))
        variants = ['real','aug10','aug25'] if metric=='temperature' else ['real']
        for domain, data in cases:
            xraw = data['X']*sc['std']+sc['mean']
            for name, fn in [('persistence',persistence),('linear_trend',linear_trend)]:
                evaluate(metric,name,-1,domain,data,fn(xraw),sc)
            for variant in variants:
                for seed in CONFIG['seeds']:
                    pred = predict(models[(metric,L,variant,seed)],data['X'])*sc['std']+sc['mean']
                    evaluate(metric,variant,seed,domain,data,pred,sc)
    save_csv(output/'metrics_per_seed.csv', scores)
    save_csv(output/'predictions.csv', predictions)
    df = pd.DataFrame(scores)
    summary = df.groupby(['metric','domain','variant','horizon_minutes'], sort=False).agg(
        n=('n','first'), mae_mean=('mae','mean'), mae_seed_std=('mae',lambda x: float(np.std(x,ddof=0))),
        rmse_mean=('rmse','mean'), rmse_seed_std=('rmse',lambda x: float(np.std(x,ddof=0)))).reset_index()
    save_csv(output/'metrics_summary.csv', summary)
    unchanged = all(sha(dataset/p) == v['sha256'] for p,v in manifest.items())
    if not unchanged:
        raise AssertionError('Prepared files changed during training')
    save_json(output/'completion.json', {'selected_lookbacks': selected, 'training_runs': len(selection_rows),
              'prepared_files_unchanged': unchanged, 'elapsed_seconds': time.perf_counter()-started,
              'no_system_integration': True, 'trained_metrics': ['temperature','ph'],
              'synthetic_only_for_temperature': True, 'test_evaluation_completed': True})
    progress('COMPLETED: '+json.dumps({'selected':selected,'models':len(selection_rows),'seconds':time.perf_counter()-started}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.dataset,args.output)
