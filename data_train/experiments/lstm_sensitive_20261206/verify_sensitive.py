"""Reconstruct saved predictions and verify the strict sensitivity selection."""
import json
import numpy as np
import pandas as pd
import torch
import run_sensitive as s
e=s.e;OUT=s.ROOT/'results_v1'

def main():
    torch.set_num_threads(4)
    protocol=json.loads((OUT/'protocol_locked_before_training.json').read_text())
    for path,digest in protocol['sha256'].items():assert e.sha(path)==digest
    for root,file in [(s.DATA,'artifact_manifest.json'),(s.PREVIOUS,'delivery_manifest_final.json')]:
        for file,detail in json.loads((root/file).read_text()).items():assert e.sha(root/file)==detail['sha256']
    lock=json.loads((OUT/'selection_locked_before_test.json').read_text())
    for path,digest in lock['model_sha256'].items():assert e.sha(OUT/path)==digest
    sc=json.loads((s.DATA/'temperature/scaler_train_only.json').read_text())
    data={('validation','real'):e.load_npz(s.DATA/'temperature/validation_lookback_360min.npz'),
          ('validation','synthetic'):e.load_npz(s.PREVIOUS/'synthetic_validation.npz'),
          ('test_reused','real'):e.load_npz(s.DATA/'temperature/test_lookback_360min.npz'),
          ('test_reused','synthetic'):e.load_npz(s.PREVIOUS/'synthetic_test.npz')}
    refs=np.array(protocol['normal_reference_mae_per_horizon']);ref_fpr=protocol['normal_reference_fpr']
    runs=json.loads((OUT/'training_runs.json').read_text());assert len(runs)==12
    for run in runs:
        assert run['train_real']==3375 and run['train_synthetic']==844
        assert run['examples_per_epoch']==3375 and run['optimizer_steps_per_epoch']==27
        folder=OUT/'models'/f'{run["variant"]}_seed{run["seed"]}';hist=pd.read_csv(folder/'history.csv')
        assert len(hist)==60
        for policy,info in run['checkpoints'].items():
            row=hist[hist.epoch==info['epoch']].iloc[0]
            if policy=='normal':assert row.normal_mae<=hist.normal_mae.min()+1e-12
            elif policy=='sensitivity':assert row.sensitivity_score<=hist.sensitivity_score.min()+1e-12
            else:
                assert row.strict_feasible
                rank=hist[hist.strict_feasible].sort_values(['synthetic_f2','synthetic_mae','normal_mae'],ascending=[False,True,True]).iloc[0]
                assert row.epoch==rank.epoch
        for row in hist.itertuples():
            actual=all(getattr(row,f'normal_mae_{h}')<=refs[j]+1e-12 for j,h in enumerate([15,30,60])) and row.normal_fpr<=ref_fpr+1e-12 and row.synthetic_fpr<=.1+1e-12
            assert actual==row.strict_feasible
    preds=pd.read_csv(OUT/'predictions.csv');scores=pd.read_csv(OUT/'metrics_per_seed.csv')
    groups={key:frame for key,frame in preds.groupby(['split','domain','variant','seed','policy'])}
    for row in scores.itertuples():
        d=data[(row.split,row.domain)];a=groups[(row.split,row.domain,row.variant,row.seed,row.policy)]
        model=s.model_for(row.variant);model.load_state_dict(torch.load(OUT/'models'/f'{row.variant}_seed{row.seed}'/f'{row.policy}.pt',map_location='cpu',weights_only=True));model.eval()
        # Recompute features explicitly, independently of the feature helper.
        raw=d['X']*sc['std']+sc['mean'];last=raw[:,-1,0]
        if s.VARIANTS[row.variant]['relative']:
            temp=raw[:,:,0];f=np.zeros((*temp.shape,4),dtype=np.float32)
            f[:,:,0]=temp-temp[:,-1,None];f[:,1:,1]=temp[:,1:]-temp[:,:-1]
            f[:,3:,2]=temp[:,3:]-temp[:,:-3];f[:,2:,3]=temp[:,2:]-2*temp[:,1:-1]+temp[:,:-2]
            with torch.no_grad():p=model(torch.tensor(f/.5)).numpy()*.5+last[:,None]
        else:
            with torch.no_grad():p=model(torch.tensor(d['X'])).numpy()*sc['std']+sc['mean']
        for j,h in enumerate([15,30,60]):
            g=a[a.horizon==h]
            assert g.origin.tolist()==d['origin_times'].tolist() and g.target.tolist()==d['target_times'][:,j].tolist()
            np.testing.assert_allclose(g.actual,d['y_raw'][:,j],atol=1e-10,rtol=0)
            np.testing.assert_allclose(g.predicted,p[:,j],atol=2e-6,rtol=0)
            err=g.predicted-g.actual
            np.testing.assert_allclose([abs(err).mean(),np.sqrt((err**2).mean())],[getattr(row,f'mae_{h}'),getattr(row,f'rmse_{h}')],atol=1e-10)
        residual=a.predicted-a.actual
        np.testing.assert_allclose([abs(residual).mean(),np.sqrt((residual**2).mean()),residual.mean()],[row.mae,row.rmse,row.bias],atol=1e-10)
        g=a[a.horizon==15];truth=g.actual-g['last']>=.5;forecast=g.predicted-g['last']>=.5
        tp=int((truth&forecast).sum());fp=int((~truth&forecast).sum());fn=int((truth&~forecast).sum());tn=int((~truth&~forecast).sum())
        assert [tp,fp,fn,tn]==[row.tp,row.fp,row.fn,row.tn]
        assert abs(row.f2-(5*tp/(5*tp+4*fn+fp) if 5*tp+4*fn+fp else 0.))<1e-10
        if tp+fn:assert abs(row.recall-tp/(tp+fn))<1e-10
        else:assert pd.isna(row.recall)
        if tp+fp:assert abs(row.precision-tp/(tp+fp))<1e-10
        else:assert pd.isna(row.precision)
        if fp+tn:assert abs(row.fpr-fp/(fp+tn))<1e-10
    means=pd.read_csv(OUT/'metrics_mean.csv');stds=pd.read_csv(OUT/'metrics_seed_std.csv')
    for key,g in scores.groupby(['split','domain','variant','policy']):
        av=means;sd=stds
        for col,value in zip(['split','domain','variant','policy'],key):av=av[av[col]==value];sd=sd[sd[col]==value]
        for col in ['mae','mae_15','mae_30','mae_60','tp','fp','fn','tn','f2']:
            np.testing.assert_allclose([av[col].iloc[0],sd[col].iloc[0]],[g[col].mean(),g[col].std(ddof=0)],atol=1e-10)
    if lock['strict_selected'] is not None:
        chosen=lock['strict_selected'];assert chosen['strict_feasible']
        assert chosen==min(lock['all_strict_candidates'],key=lambda x:x['ranking'])
        v=chosen['variant'];g=scores[(scores.split=='validation')&(scores.variant==v)&(scores.policy=='strict')]
        assert g[g.domain=='real'].seed.nunique()==3
        for row in g[g.domain=='real'].itertuples():assert all(getattr(row,f'mae_{h}')<=refs[j]+1e-12 for j,h in enumerate([15,30,60])) and row.fpr<=ref_fpr+1e-12
        assert (g[g.domain=='synthetic'].fpr<=.1+1e-12).all()
    assert lock['sensitivity_selected']==min(lock['all_sensitivity_candidates'],key=lambda x:x['sensitivity_score'])
    result={'all_checks_passed':True,'metric_rows_recomputed':len(scores),'checkpoint_domain_predictions_reproduced':len(scores),
      'checkpoint_hashes_verified':len(lock['model_sha256']),'independent_feature_reconstruction':True,'unchanged_05C_threshold':True,
      'source_and_previous_experiments_unchanged':True,'strict_selection_verified_each_horizon_and_each_seed':True,
      'all_fits_equal_budget':True,'review':'local self-verification, no independent reviewer','script_sha256':e.sha(__file__)}
    e.save_json(OUT/'verification.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
