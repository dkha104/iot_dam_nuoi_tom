"""Read saved artifacts and independently reconstruct metrics and forecasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import run_sweep as s
import sweep_math as m
e=s.e
OUT=s.ROOT/'results_v1'

def main():
    torch.set_num_threads(4)
    locked=json.loads((OUT/'selection_locked_before_test.json').read_text())
    manifest=json.loads((s.DATA/'artifact_manifest.json').read_text())
    assert all(e.sha(s.DATA/k)==v['sha256'] for k,v in manifest.items())
    assert len(locked['checkpoint_sha256'])==54
    assert all(e.sha(OUT/k)==v for k,v in locked['checkpoint_sha256'].items())
    sc=json.loads((s.DATA/'temperature/scaler_train_only.json').read_text())
    data={('validation','real'):e.load_npz(s.DATA/'temperature/validation_lookback_360min.npz'),
          ('test_reused','real'):e.load_npz(s.DATA/'temperature/test_lookback_360min.npz'),
          ('validation','synthetic'):e.load_npz(OUT/'synthetic_validation.npz'),
          ('test_reused','synthetic'):e.load_npz(OUT/'synthetic_test.npz')}
    synthetic={};lineage={}
    for partition,file in [('train','train_pool'),('validation','validation'),('test','test')]:
        z=e.load_npz(OUT/f'synthetic_{file}.npz');meta=pd.read_csv(OUT/f'synthetic_{partition}_lineage.csv')
        source=e.load_npz(s.DATA/'temperature'/f'{partition}_lookback_360min.npz')
        assert meta.base_partition.eq(partition).all()
        ix=meta.base_window_index.to_numpy(int)
        np.testing.assert_array_equal(z['origin_times'],source['origin_times'][ix])
        np.testing.assert_array_equal(z['input_times'],source['input_times'][ix])
        np.testing.assert_array_equal(z['target_times'],source['target_times'][ix])
        np.testing.assert_allclose(z['base_trajectory'][:,:72],source['X'][ix,:,0]*sc['std']+sc['mean'],atol=4e-6,rtol=0)
        np.testing.assert_allclose(z['base_trajectory'][:,71+np.array([3,6,12])],source['y_raw'][ix],atol=4e-6,rtol=0)
        np.testing.assert_allclose(z['X'][:,:,0]*sc['std']+sc['mean'],z['full_trajectory'][:,:72],atol=4e-6,rtol=0)
        np.testing.assert_array_equal(z['y_raw'],z['full_trajectory'][:,71+np.array([3,6,12])])
        np.testing.assert_allclose(z['y_scaled']*sc['std']+sc['mean'],z['y_raw'],atol=4e-6,rtol=0)
        synthetic[partition]=z;lineage[partition]=meta
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert pd.Timestamp(lineage[a].base_last_target.max())<pd.Timestamp(lineage[b].base_input_start.min())
    train=e.load_npz(s.DATA/'temperature/train_lookback_360min.npz')
    assert len(synthetic['train']['X'])==round(len(train['X'])*.5)
    runs=json.loads((OUT/'training_runs.json').read_text());assert len(runs)==27
    for r in runs:
        folder=OUT/'models'/f'ratio_{r["ratio_percent_of_real"]:02d}_seed_{r["seed"]}'
        hist=pd.read_csv(folder/'history.csv');assert len(hist)==60
        assert r['examples_per_epoch']==len(train['X']) and r['optimizer_steps_per_epoch']==27
        assert r['synthetic_count']==round(len(train['X'])*r['ratio_percent_of_real']/100)
        for policy,col in [('normal','normal_mae'),('balanced','balanced_score')]:
            chosen=r['checkpoints'][policy]['epoch']
            assert float(hist.loc[hist.epoch==chosen,col].iloc[0])<=hist[col].min()+1e-8
    p=pd.read_csv(OUT/'predictions.csv');scores=pd.read_csv(OUT/'metrics_per_seed.csv')
    groupkeys=['split','domain','policy','ratio','seed']
    tables={key:g for key,g in p.groupby(groupkeys)}
    reproduced=0
    for row in scores.itertuples():
        key=(row.split,row.domain,row.policy,row.ratio,row.seed);stored=tables[key];d=data[(row.split,row.domain)]
        if row.policy in ['normal','balanced']:
            model=e.Forecaster();model.load_state_dict(torch.load(OUT/'models'/f'ratio_{row.ratio:02d}_seed_{row.seed}'/f'{row.policy}.pt',map_location='cpu',weights_only=True));model.eval()
            with torch.no_grad():prediction=model(torch.tensor(d['X'])).numpy()*sc['std']+sc['mean']
            reproduced+=1
        else:
            prediction=(e.persistence if row.policy=='persistence' else e.linear_trend)(d['X']*sc['std']+sc['mean'])
        for j,h in enumerate([15,30,60]):
            a=stored[stored.horizon==h]
            assert a.origin.tolist()==d['origin_times'].tolist()
            assert a.target.tolist()==d['target_times'][:,j].tolist()
            np.testing.assert_allclose(a.actual,d['y_raw'][:,j],atol=1e-10,rtol=0)
            np.testing.assert_allclose(a.predicted,prediction[:,j],atol=1e-6,rtol=0)
            err=(a.predicted-a.actual).to_numpy()
            np.testing.assert_allclose([abs(err).mean(),np.sqrt((err**2).mean())],[getattr(row,f'mae_{h}'),getattr(row,f'rmse_{h}')],atol=1e-10)
        err=(stored.predicted-stored.actual).to_numpy()
        np.testing.assert_allclose([abs(err).mean(),np.sqrt((err**2).mean()),err.mean()],[row.mae,row.rmse,row.bias],atol=1e-10)
        a=stored[stored.horizon==15];truth=(a.actual-a['last'])>=.5;forecast=(a.predicted-a['last'])>=.5
        np.testing.assert_array_equal([sum(truth&forecast),sum(~truth&forecast),sum(truth&~forecast),sum(~truth&~forecast)],[row.tp,row.fp,row.fn,row.tn])
    av=pd.read_csv(OUT/'metrics_mean.csv');std=pd.read_csv(OUT/'metrics_seed_std.csv')
    for keys,g in scores.groupby(['split','domain','policy','ratio']):
        a=av;d=std
        for k,value in zip(['split','domain','policy','ratio'],keys):a=a[a[k]==value];d=d[d[k]==value]
        for col in ['mae','mae_15','mae_30','mae_60','rmse','tp','fp','fn','tn']:
            np.testing.assert_allclose([a[col].iloc[0],d[col].iloc[0]],[g[col].mean(),g[col].std(ddof=0)],atol=1e-10)
    for policy in s.POLICIES:
        a=av[(av.split=='validation')&(av.domain=='real')&(av.policy==policy)].sort_values('ratio')
        b=av[(av.split=='validation')&(av.domain=='synthetic')&(av.policy==policy)].sort_values('ratio')
        result=m.pareto_knee(a.ratio,a.mae,b.mae)
        assert result['knee_ratio']==locked['selection'][policy]['knee']['knee_ratio']
        assert result['pareto_ratios']==locked['selection'][policy]['knee']['pareto_ratios']
    result={'all_checks_passed':True,'score_rows_recomputed':len(scores),'checkpoint_domain_predictions_reproduced':reproduced,
      'checkpoint_hashes_verified':54,'source_unchanged':True,'train_validation_test_synthetic_backgrounds_disjoint':True,
      'input_target_coherence':True,'all_runs_60_epochs_equal_steps':True,'knee_from_validation_only_reproduced':True,
      'verification_type':'local self-verification; no independent agent review','script_sha256':e.sha(__file__)}
    e.save_json(OUT/'verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
