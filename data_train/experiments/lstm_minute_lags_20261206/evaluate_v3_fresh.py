"""Frozen V3 evaluation on new independent synthetic backgrounds. No fitting."""
import json, hashlib, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_guarded_v3 as r

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'fresh_validation_v3_20261206'
SEED = 782196431
N = 400
FAMILIES = ['natural_diurnal', 'natural_gate_crossing', 'sensor_spike',
            'sensor_drift', 'sensor_stuck', 'sigmoid_heating', 'two_stage_heating',
            'oscillating_heating', 'early_onset', 'unobservable_future_onset']

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def generate():
    rng = np.random.default_rng(SEED)
    t = np.arange(-60, 61, dtype=float)
    observed, latent, meta = [], [], []
    for family in FAMILIES:
        for i in range(N):
            level = rng.uniform(22, 32)
            amp = rng.uniform(.3, 1.8)
            phase = rng.uniform(-np.pi, np.pi)
            true = level + amp*np.sin(2*np.pi*t/1440+phase)
            age, rate = float(rng.uniform(12, 38)), float(rng.uniform(.035, .095))
            elapsed = np.maximum(t+age, 0)
            if family == 'natural_gate_crossing':
                true += rng.uniform(.011, .028)*(t+60)
            elif family == 'sigmoid_heating':
                width = rng.uniform(5, 14)
                true += rng.uniform(1.4, 3.8)/(1+np.exp(-(t+rng.uniform(-8, 15))/width))
            elif family == 'two_stage_heating':
                true += rate*.35*elapsed + rate*.65*np.maximum(t+rng.uniform(2, 12), 0)
                true = np.minimum(true, level+rng.uniform(2.5, 5))
            elif family == 'oscillating_heating':
                true += rate*elapsed + .10*np.sin(elapsed*2*np.pi/rng.uniform(9, 22))
            elif family == 'early_onset':
                true += rate*np.maximum(t+rng.uniform(1, 5), 0)
            elif family == 'unobservable_future_onset':
                true += rng.uniform(.07, .13)*np.maximum(t-rng.uniform(1, 8), 0)
            obs = true + rng.normal(0, rng.uniform(.003, .025), len(t))
            if family == 'sensor_spike':
                k = int(rng.integers(55, 61))
                obs[k:min(k+int(rng.integers(1, 4)),61)] += rng.choice([-1,1])*rng.uniform(.3, 1.3)
            elif family == 'sensor_drift':
                obs += rng.uniform(.012, .065)*np.clip(t+30, 0, 30)
            elif family == 'sensor_stuck':
                k = int(rng.integers(30, 56))
                obs[k:61] = obs[k]
            observed.append(obs[:61]); latent.append(true)
            meta.append({'case_id':f'{family}-{i:04d}', 'family':family,
                         'latent_origin':true[60], 'observed_origin':obs[60],
                         'true_event':bool(true[75]-true[60]>=.5)})
    return np.asarray(observed, np.float32), np.asarray(latent, np.float32), pd.DataFrame(meta)

def metrics(actual, predicted, true_event, forecast_event):
    tp=int(np.sum(true_event & forecast_event)); fn=int(np.sum(true_event & ~forecast_event))
    fp=int(np.sum(~true_event & forecast_event)); tn=int(np.sum(~true_event & ~forecast_event))
    err=np.abs(actual.astype(float)-predicted)
    return dict(n=len(actual),tp=tp,fn=fn,fp=fp,tn=tn,
                recall=tp/(tp+fn) if tp+fn else None,
                fpr=fp/(fp+tn) if fp+tn else None,
                mae=float(err.mean()), **{f'mae_{h}':float(err[:,j].mean()) for j,h in enumerate([15,30,60])})

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    paths=[ROOT/'guarded_v3_core.py', ROOT/'minute_core.py', Path(__file__),
           ROOT/'guarded_v3/protocol_locked_before_training.json', ROOT/'guarded_v3/selection_locked_before_test.json']
    models={}
    for seed in [17,29,43]:
        for version in ['guarded_v2','guarded_v3']:
            p=ROOT/version/'models'/f'gate15_seed{seed}'/'strict.pt'
            paths.append(p)
            models[f'{version}_{seed}']=p
        paths.append(ROOT/'results_v1/models'/f'real_only_seed{seed}'/'normal.pt')
    lock={'seed':SEED,'cases_per_family':N,'families':FAMILIES,
          'gate':.15,'event_threshold':.5,'horizons':[15,30,60],
          'criteria':{'recall_min':.8,'fpr_max':.1,'normal_mae_no_worse_than_teacher':True},
          'no_training_or_selection':True,'synthetic_backgrounds_independent':True,
          'physical_truth_labels':True,'no_real_world_validation':True,
          'sha256':{str(p):sha(p) for p in paths}}
    with (OUT/'LOCK_BEFORE_EVALUATION.json').open('x') as f: json.dump(lock,f,indent=2)
    for key,p in models.items(): shutil.copyfile(p,OUT/(key+'.pt'))
    x, full, meta=generate()
    x2,full2,meta2=generate()
    assert np.array_equal(x,x2) and np.array_equal(full,full2) and meta.equals(meta2)
    assert x.shape==(N*len(FAMILIES),61) and np.isfinite(x).all()
    y=full[:,[75,90,120]]
    truth=full[:,75]-full[:,60]>=.5
    assert np.array_equal(truth,meta.true_event.to_numpy())
    np.savez_compressed(OUT/'fresh_cases.npz',X_raw=x,latent_full=full,y_raw=y)
    meta.to_csv(OUT/'cases.csv',index=False)
    import guarded_core as g2
    rows=[]; predictions=[]; identities=[]
    for seed in [17,29,43]:
        base=r.teacher(seed)
        with torch.no_grad(): baseline=base(torch.tensor(r.c.features(x,[5,15])),torch.tensor(x[:,-1])).numpy()
        for version in ['teacher','guarded_v2','guarded_v3']:
            if version=='teacher': pred=baseline; active=np.zeros(len(x),bool)
            else:
                if version=='guarded_v3':
                    model=r.g3.BlockGuardedLSTM(base); inputs=r.g3.inputs(x,.15)
                else:
                    model=g2.Guarded(base,.15); inputs=g2.inputs(x,.15)
                model.load_state_dict(torch.load(models[f'{version}_{seed}'],weights_only=True,map_location='cpu'))
                model.eval()
                with torch.no_grad(): pred=model(*[torch.tensor(z) for z in inputs]).numpy()
                active=inputs[2].astype(bool)
                np.testing.assert_array_equal(pred[~active],baseline[~active])
                identities.append({'seed':seed,'version':version,'inactive':int((~active).sum()),'exact':True})
            forecast=pred[:,0]-x[:,-1]>=.5
            for family in FAMILIES:
                mask=meta.family.eq(family).to_numpy()
                rows.append(dict(seed=seed,version=version,family=family,active=int(active[mask].sum()),
                                 **metrics(y[mask],pred[mask],truth[mask],forecast[mask])))
            for j,h in enumerate([15,30,60]):
                frame=meta[['case_id','family']].copy()
                frame['seed']=seed; frame['version']=version; frame['horizon']=h
                frame['actual']=y[:,j];frame['predicted']=pred[:,j]
                frame['observed_origin']=x[:,-1];frame['true_event']=truth
                frame['forecast_event']=forecast;frame['active']=active
                predictions.append(frame)
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'metrics_per_seed.csv',index=False)
    means=scores.groupby(['family','version']).mean(numeric_only=True).reset_index()
    means.to_csv(OUT/'metrics_mean.csv',index=False)
    pd.concat(predictions).to_csv(OUT/'predictions.csv',index=False)
    for p,h in lock['sha256'].items(): assert sha(p)==h
    with (OUT/'verification.json').open('x') as f:
        json.dump({'frozen_hashes_unchanged':True,'deterministic_generator':True,'inactive_identity':identities},f,indent=2)
    print(means[['family','version','recall','fpr','mae','active']].to_string(index=False))

if __name__=='__main__': main()
