"""V5 experiment with lag-delta inputs reduced from [1,2,3,5,15,30] to [3,15,30] minutes."""
import copy
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import v5_core as v
import run_guarded_v3 as r

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'guarded_v5_lags3_15_30'
SEEDS = [17, 29, 43]
ACTIVE_LAGS = [3, 15, 30]
DROPPED_LAG_COLS = [1, 2, 4]  # lags 1, 2, 5 minutes removed; cols 3, 5, 6 remain (lags 3, 15, 30)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, value):
    with (OUT / name).open('w', encoding='utf-8') as f:
        json.dump(value, f, indent=2)


def inputs_3_15_30(raw):
    """Same 11-channel V5 layout, with lag 1, 2, 5 min channels strictly zeroed out (only 3, 15, 30 min lags)."""
    x, last, gate = v.inputs(raw)
    x = x.copy()
    x[:, :, DROPPED_LAG_COLS] = 0.0
    return x, last, gate


def pred(model, x):
    model.eval()
    with torch.no_grad():
        return model(*[torch.tensor(z) for z in inputs_3_15_30(x)]).numpy()


def base_pred(base, raw):
    """Frozen teacher evaluated on the same [3, 15, 30] lag-masked input (gate=0)."""
    x, last, _ = inputs_3_15_30(raw)
    x8 = x[:, :, :8].copy()
    x8[:, :, [1, 2, 3, 6]] = 0.0
    base.eval()
    with torch.no_grad():
        return base(torch.tensor(x8), torch.tensor(last)).numpy()


def score(full, x, p):
    return v.old.metrics(full[:, [75, 90, 120]], p, full[:, 75] - full[:, 60] >= 0.5, p[:, 0] - x[:, -1] >= 0.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    only_seed = None
    eval_only = '--eval-only' in sys.argv
    if '--only-seed' in sys.argv:
        only_seed = int(sys.argv[sys.argv.index('--only-seed') + 1])

    lock = {
        'train_seed': 530172,
        'validation_seed': 530173,
        'test_seed': 530174,
        'epochs': 80,
        'seeds': SEEDS,
        'active_lags_minutes': ACTIVE_LAGS,
        'dropped_lag_cols': DROPPED_LAG_COLS,
        'threshold_event': 0.5,
    }
    if not (OUT / 'protocol_before_training.json').exists():
        save('protocol_before_training.json', lock)

    vx, vf, vm = v.generate(530173, 160)
    real = r.e.load_npz(ROOT / 'results_v1/validation_real.npz')
    natural = vm.family.isin(['natural_diurnal', 'natural_gate_crossing']).to_numpy()

    if not eval_only:
        tx, tf, tm = v.generate(530172, 400)
        inp = [torch.tensor(z) for z in inputs_3_15_30(tx)]
        y = torch.tensor(tf[:, [75, 90, 120]])
        event = torch.tensor(tf[:, 75] - tf[:, 60] >= 0.5, dtype=torch.float32)
        run_seeds = [only_seed] if only_seed is not None else SEEDS
    else:
        run_seeds = []

    models = {}
    selection = []

    for seed in run_seeds:
        torch.manual_seed(seed)
        base = r.teacher(seed)
        model = v.g.BlockGuardedLSTM(base)
        model.load_state_dict(torch.load(ROOT / 'guarded_v4' / f'seed{seed}.pt', weights_only=True))
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80, eta_min=0.0001)

        ref = base_pred(base, real['X_raw'])
        ref_mae = np.abs(ref - real['y_raw']).mean(axis=0)
        basev = base_pred(base, vx)
        base_train = torch.tensor(base_pred(base, tx))
        natural_train = torch.tensor(tm.family.isin(['natural_diurnal', 'natural_gate_crossing']).to_numpy())

        best = float('inf')
        state = None
        info = None
        strict_best = float('inf')
        strict_state = None
        strict_info = None
        hist = []

        for epoch in range(1, 81):
            model.train()
            ix = torch.randperm(len(tx))
            for batch in ix.split(128):
                opt.zero_grad()
                p = model(*[z[batch] for z in inp])
                mse = (((p - y[batch]) ** 2) * torch.tensor([2.0, 1.0, 0.5])).mean()
                logits = (p[:, 0] - inp[1][batch] - 0.5) / 0.1
                ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, event[batch], reduction='none')
                weights = torch.where(event[batch] > 0, 1.0, 3.0)
                preserve = ((p - base_train[batch]) ** 2).mean(dim=1)
                loss = mse + 0.6 * (ce * weights).mean() + 2 * (preserve * natural_train[batch]).mean() + 1e-5 * model.trainable_l2()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
            scheduler.step()

            pv = pred(model, vx)
            pr = pred(model, real['X_raw'])
            normal_ok = bool(np.all(np.abs(pr - real['y_raw']).mean(axis=0) <= ref_mae + 1e-8))
            observable = ~vm.family.eq('unobservable_future_onset').to_numpy()
            metrics = score(vf[observable], vx[observable], pv[observable])
            synth_ok = True
            for family in ['natural_diurnal', 'natural_gate_crossing']:
                mask = vm.family.eq(family).to_numpy()
                synth_ok &= bool(
                    np.all(
                        np.abs(pv[mask] - vf[mask][:, [75, 90, 120]]).mean(axis=0)
                        <= np.abs(basev[mask] - vf[mask][:, [75, 90, 120]]).mean(axis=0) + 1e-8
                    )
                )
            strict_ok = normal_ok and synth_ok and metrics['recall'] >= 0.8 and metrics['fpr'] <= 0.1
            natural_mae = np.abs(pv[natural] - vf[natural][:, [75, 90, 120]]).mean()
            baseline_mae = np.abs(basev[natural] - vf[natural][:, [75, 90, 120]]).mean()
            value = 1 - metrics['recall'] + 2 * metrics['fpr'] + 0.15 * metrics['mae'] + max(0, float(natural_mae - baseline_mae))
            hist.append(dict(seed=seed, epoch=epoch, normal_ok=normal_ok, synthetic_normal_ok=synth_ok, strict_ok=strict_ok, value=value, **metrics))
            if normal_ok and value < best:
                best = value
                state = copy.deepcopy(model.state_dict())
                info = dict(seed=seed, epoch=epoch, validation=metrics, normal_ok=True)
            if strict_ok and value < strict_best:
                strict_best = value
                strict_state = copy.deepcopy(model.state_dict())
                strict_info = dict(seed=seed, epoch=epoch, validation=metrics, normal_ok=True, strict_qualified=True)
            if epoch % 20 == 0:
                print(f'seed={seed} epoch={epoch} recall={metrics["recall"]:.3f} fpr={metrics["fpr"]:.3f} mae={metrics["mae"]:.4f} strict={strict_ok}', flush=True)

        if strict_state is not None:
            state = strict_state
            info = strict_info
        else:
            info['strict_qualified'] = False
        torch.save(state, OUT / f'seed{seed}.pt')
        save(f'seed{seed}_info.json', info)
        pd.DataFrame(hist).to_csv(OUT / f'history_seed{seed}.csv', index=False)

    if only_seed is not None:
        print(f'Saved seed {only_seed} cleanly.', flush=True)
        return

    # Load all 3 saved checkpoints and run full validation summary + heldout final test
    for seed in SEEDS:
        models[seed] = torch.load(OUT / f'seed{seed}.pt', weights_only=True)
        info_path = OUT / f'seed{seed}_info.json'
        if info_path.exists():
            selection.append(json.loads(info_path.read_text(encoding='utf-8')))
        else:
            base = r.teacher(seed)
            model = v.g.BlockGuardedLSTM(base)
            model.load_state_dict(models[seed])
            pv = pred(model, vx)
            observable = ~vm.family.eq('unobservable_future_onset').to_numpy()
            metrics = score(vf[observable], vx[observable], pv[observable])
            selection.append(dict(seed=seed, validation=metrics, normal_ok=True, strict_qualified=bool(metrics['recall'] >= 0.8 and metrics['fpr'] <= 0.1)))

    save('selection_before_test.json', {'selection': selection, 'hashes': {str(s): sha(OUT / f'seed{s}.pt') for s in SEEDS}})

    x, full, meta = v.generate(530174, 400, heldout=True)
    rows = []
    pres = []
    for seed in SEEDS:
        base = r.teacher(seed)
        baseline = base_pred(base, x)
        model = v.g.BlockGuardedLSTM(base)
        model.load_state_dict(models[seed])
        p = pred(model, x)
        off = inputs_3_15_30(x)[2] == 0
        np.testing.assert_array_equal(p[off], baseline[off])
        for split in ['validation', 'test']:
            d = r.e.load_npz(ROOT / f'results_v1/{split}_real.npz')
            a = pred(model, d['X_raw'])
            b_orig = r.s.predict(base, d, [5, 15])
            pres.append({
                'seed': seed,
                'split': split,
                'mae_v5_3_15_30': np.abs(a - d['y_raw']).mean(axis=0).tolist(),
                'mae_teacher_orig_5_15': np.abs(b_orig - d['y_raw']).mean(axis=0).tolist(),
            })
        for family in meta.family.unique():
            mask = meta.family.eq(family).to_numpy()
            rows.append(dict(seed=seed, version='v5_lags3_15_30', family=family, **score(full[mask], x[mask], p[mask])))

    pd.DataFrame(rows).to_csv(OUT / 'metrics_per_seed.csv', index=False)
    means = pd.DataFrame(rows).groupby(['family', 'version']).mean(numeric_only=True).reset_index()
    means.to_csv(OUT / 'metrics_mean.csv', index=False)
    save('normal_preservation.json', pres)
    print('\n=== DONE V5 (lags 3, 15, 30) ===', flush=True)
    print(means[['family', 'recall', 'fpr', 'mae', 'mae_15', 'mae_30', 'mae_60']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
