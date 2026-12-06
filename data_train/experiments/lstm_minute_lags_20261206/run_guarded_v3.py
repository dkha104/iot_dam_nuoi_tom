"""Single block-partitioned LSTM experiment for <10% FPR with preserved normal forecasts; offline only."""
import copy
import json
import random
import time
import numpy as np
import pandas as pd
import torch
import run_minute as s
import guarded_v3_core as g3

c = s.c
e = s.e
ROOT = s.ROOT
DATA = ROOT / 'results_v1'
OUT = ROOT / 'guarded_v3'

THRESHOLDS = [0.15]
EPOCHS = 150
BATCH_SIZE = 128
LR = 0.002
MIN_LR = 0.0002
LAM = 0.35
NEG_WEIGHT = 2.5
TEMP = 0.08
MSE_WEIGHTS = [1.5, 1.0, 0.5]
TRAINABLE_L2 = 1e-4
FPR_CAP = 0.075


def teacher(seed):
    model = c.Forecaster()
    model.load_state_dict(
        torch.load(DATA / 'models' / f'real_only_seed{seed}' / 'normal.pt', weights_only=True, map_location='cpu')
    )
    model.eval()
    return model


def predict(model, data, threshold):
    x, last, gate = g3.inputs(data['X_raw'], threshold)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x), torch.tensor(last), torch.tensor(gate)).numpy()


def assess(metric, ref):
    real, core, hard = metric['real'], metric['core'], metric['hard']
    mae = [real[f'mae_{h}'] for h in [15, 30, 60]]
    rmae = [ref[f'mae_{h}'] for h in [15, 30, 60]]
    feasible = g3.strict_margin_gate(mae, rmae, real['fpr'], ref['fpr'], core['recall'], core['fpr'], hard['fpr'], fpr_cap=FPR_CAP)
    score = float(1.0 - core['recall'] + 1.5 * core['fpr'] + hard['fpr'] + 0.1 * np.mean(np.array(mae) / rmae))
    rank = (-g3.f1_score(core), core['fpr'], core['mae'], real['mae'])
    return feasible, score, rank


def run():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def log(text):
        print(text, flush=True)
        with (OUT / 'progress.log').open('a', encoding='utf-8') as f:
            f.write(text + '\n')

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    audit = json.loads((DATA / 'data_audit.json').read_text())
    sc = audit['scaler']
    tr = e.load_npz(DATA / 'train_real.npz')
    pool = e.load_npz(DATA / 'train_enhanced.npz')
    raw = np.concatenate([tr['X_raw'], pool['X_raw']])
    target = np.concatenate([tr['y_raw'], pool['y_raw']])
    counts = {str(t): int(g3.inputs(raw, t)[2].sum()) for t in THRESHOLDS}
    val = {k: e.load_npz(DATA / f'validation_{k}.npz') for k in ['real', 'core', 'hard']}

    provenance = {
        'thresholds_observed_past15_C': THRESHOLDS,
        'future_event_threshold_C': 0.5,
        'seeds': s.SEEDS,
        'epochs': EPOCHS,
        'active_train_counts': counts,
        'examples_per_epoch': counts[str(THRESHOLDS[0])],
        'batch': BATCH_SIZE,
        'learning_rate': LR,
        'min_lr': MIN_LR,
        'scheduler': 'CosineAnnealingLR',
        'optimizer_weight_decay': 0.0,
        'trainable_l2': TRAINABLE_L2,
        'lambda_negative_penalty': LAM,
        'negative_weight': NEG_WEIGHT,
        'penalty_temp': TEMP,
        'mse_horizon_weights': MSE_WEIGHTS,
        'validation_core_fpr_cap': FPR_CAP,
        'single_lstm': True,
        'lstm_hidden_total': g3.BASE_HIDDEN + g3.CORR_HIDDEN,
        'frozen_base_units': g3.BASE_HIDDEN,
        'trainable_corr_units': g3.CORR_HIDDEN,
        'input_dim': g3.INPUT_DIM,
        'native_minute_dataset': str(DATA),
        'test_evaluated_only_after_selection': True,
        'previously_explored_calendar': True,
        'no_integration': True,
        'sha256': {
            str(p): e.sha(p)
            for p in [
                ROOT / 'PLAN_GUARDED_V3.md',
                ROOT / 'guarded_v3_core.py',
                ROOT / 'run_guarded_v3.py',
                DATA / 'data_manifest.json',
            ]
        },
        'teacher_hashes': {str(seed): e.sha(DATA / 'models' / f'real_only_seed{seed}' / 'normal.pt') for seed in s.SEEDS},
    }
    e.save_json(OUT / 'protocol_locked_before_training.json', provenance)
    log('LOCKED v3: active counts ' + str(counts))

    w_vec = torch.tensor(MSE_WEIGHTS, dtype=torch.float32)
    runs = []
    for threshold in THRESHOLDS:
        x, last, gate = g3.inputs(raw, threshold)
        active = np.flatnonzero(gate)
        xt = torch.tensor(x)
        lt = torch.tensor(last)
        yt = torch.tensor(target)
        gt = torch.tensor(gate)
        for seed in s.SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            base = teacher(seed)
            model = g3.BlockGuardedLSTM(base, threshold=threshold)
            ref = c.metric(val['real'], s.predict(base, val['real'], [5, 15]))
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_LR)
            gen = torch.Generator().manual_seed(seed + 10000)
            folder = OUT / 'models' / f'gate{round(threshold * 100):02d}_seed{seed}'
            folder.mkdir(parents=True, exist_ok=False)

            best = {'diagnostic': float('inf'), 'strict': (float('inf'),) * 4}
            states = {}
            infos = {}
            hist = []
            for epoch in range(1, EPOCHS + 1):
                model.train()
                ix = torch.tensor(active)[torch.randperm(len(active), generator=gen)]
                loss_sum = 0.0
                for j in range(0, len(ix), BATCH_SIZE):
                    z = ix[j : j + BATCH_SIZE]
                    opt.zero_grad(set_to_none=True)
                    pr = model(xt[z], lt[z], gt[z])
                    mse = ((pr - yt[z]) ** 2 * w_vec).mean() / sc['std'] ** 2
                    nloss = g3.weighted_negative_penalty(pr - lt[z, None], yt[z] - lt[z, None], neg_weight=NEG_WEIGHT, temp=TEMP)
                    loss = mse + LAM * nloss + TRAINABLE_L2 * model.trainable_l2()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                    loss_sum += float(loss.detach()) * len(z)
                sched.step()

                metrics = {k: c.metric(d, predict(model, d, threshold)) for k, d in val.items()}
                feasible, score, rank = assess(metrics, ref)
                record = {
                    'epoch': epoch,
                    'loss': loss_sum / len(active),
                    'strict_feasible': feasible,
                    'diagnostic_score': score,
                    'core_f1': g3.f1_score(metrics['core']),
                }
                for domain, vals in metrics.items():
                    record.update({f'{domain}_{k}': v for k, v in vals.items()})
                hist.append(record)

                for policy, value in [('diagnostic', score)] + ([('strict', rank)] if feasible else []):
                    if value < best[policy]:
                        best[policy] = value
                        states[policy] = copy.deepcopy(model.state_dict())
                        infos[policy] = {'epoch': epoch, 'value': value, 'strict_feasible': feasible, 'validation': metrics}
                if epoch in [1, 50, 100, EPOCHS]:
                    log(
                        f'gate={threshold} seed={seed} epoch={epoch} recall={metrics["core"]["recall"]:.3f} '
                        f'coreFPR={metrics["core"]["fpr"]:.3f} hardFPR={metrics["hard"]["fpr"]:.3f} '
                        f'normalMAE={metrics["real"]["mae"]:.5f} strict={feasible}'
                    )
            for policy, state in states.items():
                with (folder / f'{policy}.pt').open('xb') as f:
                    torch.save(state, f)
            info = {'gate': threshold, 'seed': seed, 'reference': ref, 'checkpoints': infos, 'epochs': EPOCHS, 'examples_per_epoch': len(active)}
            e.save_csv(folder / 'history.csv', hist)
            e.save_json(folder / 'info.json', info)
            runs.append(info)

    e.save_json(OUT / 'training_runs.json', runs)
    candidates, diagnostics = [], []
    for threshold in THRESHOLDS:
        for policy in ['strict', 'diagnostic']:
            rr = [r for r in runs if r['gate'] == threshold and policy in r['checkpoints']]
            if len(rr) != 3:
                continue
            ms = {
                domain: {k: float(np.mean([r['checkpoints'][policy]['validation'][domain][k] for r in rr])) for k in ['mae', 'f2', 'fpr']}
                for domain in ['real', 'core', 'hard']
            }
            recall = float(np.mean([r['checkpoints'][policy]['validation']['core']['recall'] for r in rr]))
            f1 = float(np.mean([g3.f1_score(r['checkpoints'][policy]['validation']['core']) for r in rr]))
            scores = [assess(r['checkpoints'][policy]['validation'], r['reference'])[1] for r in rr]
            item = {
                'gate': threshold,
                'policy': policy,
                'mean_score': float(np.mean(scores)),
                'core_recall': recall,
                'core_f1': f1,
                'core_fpr': ms['core']['fpr'],
                'hard_fpr': ms['hard']['fpr'],
                'real_mae': ms['real']['mae'],
                'rank': [-f1, ms['core']['fpr'], ms['core']['mae'], ms['real']['mae']],
            }
            (candidates if policy == 'strict' else diagnostics).append(item)

    lock = {
        'strict_selected': min(candidates, key=lambda a: a['rank']) if candidates else None,
        'diagnostic_selected': min(diagnostics, key=lambda a: a['mean_score']),
        'strict_candidates': candidates,
        'diagnostic_candidates': diagnostics,
        'test_evaluated_for_selection': False,
        'model_sha256': {str(p.relative_to(OUT)).replace('\\', '/'): e.sha(p) for p in (OUT / 'models').rglob('*.pt')},
    }
    e.save_json(OUT / 'selection_locked_before_test.json', lock)
    log('FROZEN ' + json.dumps(lock['strict_selected'] or lock['diagnostic_selected']))

    scores, predrows, preservation = [], [], []
    for split in ['validation', 'test']:
        for domain in ['real', 'core', 'hard']:
            data = e.load_npz(DATA / f'{split}_{domain}.npz')
            for run_info in runs:
                threshold = run_info['gate']
                seed = run_info['seed']
                base = teacher(seed)
                baseline = s.predict(base, data, [5, 15])
                off = g3.inputs(data['X_raw'], threshold)[2] == 0
                for policy in run_info['checkpoints']:
                    model = g3.BlockGuardedLSTM(base, threshold=threshold)
                    model.load_state_dict(
                        torch.load(OUT / 'models' / f'gate{round(threshold * 100):02d}_seed{seed}' / f'{policy}.pt', weights_only=True, map_location='cpu')
                    )
                    pr = predict(model, data, threshold)
                    np.testing.assert_array_equal(pr[off], baseline[off])
                    preservation.append(
                        {'split': split, 'domain': domain, 'gate': threshold, 'seed': seed, 'policy': policy, 'inactive': int(off.sum()), 'total': len(off), 'inactive_output_exact': True}
                    )
                    scores.append({'split': split, 'domain': domain, 'gate': threshold, 'seed': seed, 'policy': policy, **c.metric(data, pr)})
                    for i in range(len(pr)):
                        for j, h in enumerate([15, 30, 60]):
                            predrows.append(
                                {
                                    'split': split,
                                    'domain': domain,
                                    'gate': threshold,
                                    'seed': seed,
                                    'policy': policy,
                                    'origin': data['origin_times'][i],
                                    'target': data['target_times'][i, j],
                                    'horizon': h,
                                    'last': float(data['X_raw'][i, -1]),
                                    'actual': float(data['y_raw'][i, j]),
                                    'predicted': float(pr[i, j]),
                                    'baseline': float(baseline[i, j]),
                                    'active': bool(not off[i]),
                                }
                            )

    e.save_csv(OUT / 'metrics_per_seed.csv', scores)
    e.save_csv(OUT / 'predictions.csv', predrows)
    e.save_csv(OUT / 'inactive_preservation.csv', preservation)
    df = pd.DataFrame(scores)
    e.save_csv(OUT / 'metrics_mean.csv', df.groupby(['split', 'domain', 'gate', 'policy']).mean(numeric_only=True).reset_index())
    e.save_csv(OUT / 'metrics_seed_std.csv', df.groupby(['split', 'domain', 'gate', 'policy']).std(numeric_only=True, ddof=0).reset_index())
    e.save_json(
        OUT / 'completion.json',
        {'fits': len(runs), 'checkpoints': len(lock['model_sha256']), 'seconds': time.perf_counter() - started, 'single_lstm': True, 'inactive_output_exact': True, 'no_integration': True},
    )
    log('COMPLETE guarded_v3 single-LSTM experiment')


if __name__ == '__main__':
    run()
