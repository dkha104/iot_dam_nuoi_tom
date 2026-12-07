"""Independent reconstruction of minute windows, features, metrics and constraints."""
import json
import numpy as np
import pandas as pd
import torch
import run_minute as s
e=s.e;OUT=s.ROOT/'results_v1'

def main():
    torch.set_num_threads(4)
    audit=json.loads((OUT/'data_audit.json').read_text());assert e.sha(s.RAW)==audit['raw_sha256']
    protocol=json.loads((OUT/'protocol_locked_before_training.json').read_text())
    for p,h in protocol['sha256'].items():assert e.sha(p)==h
    for p,h in json.loads((OUT/'data_manifest.json').read_text()).items():assert e.sha(OUT/p)==h
    frame=pd.read_csv(OUT/'minute_series.csv',parse_dates=['timestamp']).set_index('timestamp')
    raw=pd.read_csv(s.RAW,usecols=['created_date','water_temp'])
    raw['end']=pd.to_datetime(raw.created_date,format='%m/%d/%Y %H:%M')+pd.Timedelta(minutes=1)
    original=raw.groupby('end').water_temp.median()
    np.testing.assert_allclose(frame.loc[original.index,'temperature'],original,atol=1e-10)
    trainvals=frame.loc[frame.eligible&frame.split.eq('train'),'temperature'].to_numpy()
    np.testing.assert_allclose([trainvals.mean(),trainvals.std()],[audit['scaler']['mean'],audit['scaler']['std']],atol=1e-10)
    real={p:e.load_npz(OUT/f'{p}_real.npz') for p in ['train','validation','test']}
    for part,d in real.items():
        origins=pd.to_datetime(d['origin_times']);start=origins-pd.Timedelta(minutes=60)
        assert len(d['X_raw'])==audit['windows'][part]
        assert np.isfinite(d['full']).all()
        for i,t in enumerate(origins):
            idx=pd.date_range(start[i],periods=121,freq='1min');r=frame.loc[idx]
            assert r.eligible.all() and r.split.eq(part).all() and t.minute%5==0
            np.testing.assert_allclose(d['full'][i],r.temperature,atol=2e-6,rtol=0)
            assert d['input_times'][i].tolist()==idx[:61].strftime('%Y-%m-%dT%H:%M:%S').tolist()
            assert d['target_times'][i].tolist()==idx[[75,90,120]].strftime('%Y-%m-%dT%H:%M:%S').tolist()
        np.testing.assert_array_equal(d['X_raw'],d['full'][:,:61]);np.testing.assert_array_equal(d['y_raw'],d['full'][:,[75,90,120]])
    assert real['train']['target_times'][-1,-1]<real['validation']['input_times'][0,0]
    assert real['validation']['target_times'][-1,-1]<real['test']['input_times'][0,0]
    for part,modes in [('train',['ordinary','enhanced']),('validation',['core','hard']),('test',['core','hard'])]:
        for mode in modes:
            d=e.load_npz(OUT/f'{part}_{mode}.npz');meta=pd.read_csv(OUT/f'{part}_{mode}_lineage.csv');ix=meta.base_window_index.to_numpy(int)
            assert meta.base_partition.eq(part).all()
            np.testing.assert_array_equal(d['base_full'],real[part]['full'][ix])
            np.testing.assert_array_equal(d['origin_times'],real[part]['origin_times'][ix])
            np.testing.assert_array_equal(d['X_raw'],d['full'][:,:61]);np.testing.assert_array_equal(d['y_raw'],d['full'][:,[75,90,120]])
    ordinary=e.load_npz(OUT/'train_ordinary.npz');enhanced=e.load_npz(OUT/'train_enhanced.npz')
    meta=pd.read_csv(OUT/'train_enhanced_lineage.csv');mask=~meta.hard_example.to_numpy(bool)
    np.testing.assert_array_equal(ordinary['full'][mask],enhanced['full'][mask])
    runs=json.loads((OUT/'training_runs.json').read_text());assert len(runs)==30
    refs=json.loads((OUT/'normal_reference_locked.json').read_text())
    lock=json.loads((OUT/'selection_locked_before_test.json').read_text())
    for p,h in lock['model_sha256'].items():assert e.sha(OUT/p)==h
    base=[r['checkpoints']['normal']['validation']['real'] for r in runs if r['arm']=='real_only']
    np.testing.assert_allclose(refs['mae_per_horizon'],np.mean([[r[f'mae_{h}'] for h in [15,30,60]] for r in base],axis=0))
    for r in runs:
        assert r['real_samples']==4229 and r['examples_per_epoch']==4229 and r['optimizer_steps_per_epoch']==34
        assert r['synthetic_samples']==(0 if r['arm']=='real_only' else 1057)
        hist=pd.read_csv(OUT/'models'/f'{r["arm"]}_seed{r["seed"]}'/'history.csv');assert len(hist)==60
        for policy,info in r['checkpoints'].items():
            row=hist[hist.epoch==info['epoch']].iloc[0]
            if policy=='normal':assert row.real_mae<=hist.real_mae.min()+1e-12
            elif policy=='diagnostic':assert row.diagnostic_score<=hist.diagnostic_score.min()+1e-12
            else:
                assert row.strict_feasible
                assert row.epoch==hist[hist.strict_feasible].sort_values(['core_f2','core_mae','real_mae'],ascending=[False,True,True]).iloc[0].epoch
        if r['arm']!='real_only':
            for row in hist.itertuples():
                good=all(getattr(row,f'real_mae_{h}')<=refs['mae_per_horizon'][j]+1e-12 for j,h in enumerate([15,30,60])) and row.real_fpr<=refs['fpr']+1e-12 and row.core_recall>=.8 and row.core_fpr<=.1 and row.hard_fpr<=.1
                assert good==row.strict_feasible
    pred=pd.read_csv(OUT/'predictions.csv');scores=pd.read_csv(OUT/'metrics_per_seed.csv')
    groups={key:df for key,df in pred.groupby(['split','domain','arm','seed','policy'])}
    datasets={(p,m):e.load_npz(OUT/f'{p}_{m}.npz') for p in ['validation','test'] for m in ['real','core','hard']}
    for row in scores.itertuples():
        d=datasets[(row.split,row.domain)];a=groups[(row.split,row.domain,row.arm,row.seed,row.policy)]
        t=d['X_raw'];f=np.zeros((*t.shape,8),dtype=np.float32);f[:,:,0]=(t-t[:,-1,None])/.5
        lags=s.ARMS[row.arm]['lags']
        for lag in lags:f[:,lag:,s.c.LAGS.index(lag)+1]=(t[:,lag:]-t[:,:-lag])/.5
        q=min(lags);f[:,2*q:,7]=((t[:,2*q:]-t[:,q:-q])-(t[:,q:-q]-t[:,:-2*q]))/.5
        model=s.c.Forecaster();model.load_state_dict(torch.load(OUT/'models'/f'{row.arm}_seed{row.seed}'/f'{row.policy}.pt',map_location='cpu',weights_only=True));model.eval()
        with torch.no_grad():output=model(torch.tensor(f),torch.tensor(t[:,-1])).numpy()
        for j,h in enumerate([15,30,60]):
            g=a[a.horizon==h];assert g.origin.tolist()==d['origin_times'].tolist() and g.target.tolist()==d['target_times'][:,j].tolist()
            np.testing.assert_allclose(g.predicted,output[:,j],atol=1e-6,rtol=0);np.testing.assert_allclose(g.actual,d['y_raw'][:,j],atol=1e-10,rtol=0)
            assert abs(abs(g.predicted-g.actual).mean()-getattr(row,f'mae_{h}'))<1e-10
        residual=a.predicted-a.actual
        np.testing.assert_allclose([abs(residual).mean(),np.sqrt((residual**2).mean())],[row.mae,row.rmse],atol=1e-10)
        g=a[a.horizon==15];truth=g.actual-g['last']>=.5;forecast=g.predicted-g['last']>=.5
        tp=int((truth&forecast).sum());fp=int((~truth&forecast).sum());fn=int((truth&~forecast).sum());tn=int((~truth&~forecast).sum())
        assert [tp,fp,fn,tn]==[row.tp,row.fp,row.fn,row.tn]
        for name,numerator,denominator in [('recall',tp,tp+fn),('precision',tp,tp+fp),('fpr',fp,fp+tn)]:
            if denominator:assert abs(getattr(row,name)-numerator/denominator)<1e-10
            else:assert pd.isna(getattr(row,name))
    av=pd.read_csv(OUT/'metrics_mean.csv');sd=pd.read_csv(OUT/'metrics_seed_std.csv')
    for key,df in scores.groupby(['split','domain','arm','policy']):
        a=av;b=sd
        for col,value in zip(['split','domain','arm','policy'],key):a=a[a[col]==value];b=b[b[col]==value]
        for col in ['mae','mae_15','mae_30','mae_60','tp','fp','fn','tn']:
            np.testing.assert_allclose([a[col].iloc[0],b[col].iloc[0]],[df[col].mean(),df[col].std(ddof=0)],atol=1e-10)
    if lock['strict_selected']:
        selected=lock['strict_selected'];assert selected==min(lock['strict_candidates'],key=lambda a:a['ranking'])
        for seed in s.SEEDS:
            info=next(r for r in runs if r['arm']==selected['arm'] and r['seed']==seed)['checkpoints']['strict']
            assert info['strict_feasible']
    assert lock['diagnostic_selected']==min(lock['diagnostic_candidates'],key=lambda a:a['diagnostic_score'])
    result={'all_checks_passed':True,'native_minute_windows_reconstructed':sum(len(d['X_raw']) for d in real.values()),
      'prediction_metric_groups_reconstructed':len(scores),'checkpoint_hashes_verified':len(lock['model_sha256']),
      'raw_and_prepared_data_unchanged':True,'no_interpolation_or_partition_bridges':True,'paired_ordinary_synthetic_cases_exact':True,
      'independent_feature_reconstruction':True,'strict_all_horizon_selection_verified':True,'equal_budgets_30_fits':True,
      'review':'local self-verification, no independent agent review','script_sha256':e.sha(__file__)}
    e.save_json(OUT/'verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
