"""Recompute results from saved checkpoints and independently check provenance."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import run_experiment_v2 as e

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_v2'
DATA=ROOT.parents[1]/'prepared/aquaponic_20261206_01/dataset_v1'

def main():
    torch.set_num_threads(4)
    complete=json.loads((OUT/'completion.json').read_text())
    lock=json.loads((OUT/'selection_locked_before_test.json').read_text())
    manifest=json.loads((DATA/'artifact_manifest.json').read_text())
    assert all(e.sha(DATA/p)==v['sha256'] for p,v in manifest.items())
    assert all(e.sha(OUT/p)==h for p,h in lock['model_files_sha256'].items())
    runs=json.loads((OUT/'training_runs.json').read_text())
    assert len(runs)==24 and len(lock['model_files_sha256'])==24
    pred=pd.read_csv(OUT/'predictions.csv')
    scores=pd.read_csv(OUT/'metrics_per_seed.csv')
    checked=0
    for row in scores.itertuples():
        a=pred[(pred.metric==row.metric)&(pred.variant==row.variant)&(pred.seed==row.seed)&(pred.domain==row.domain)&(pred.horizon_minutes==row.horizon_minutes)]
        assert len(a)==row.n
        residual=a.predicted.to_numpy()-a.actual.to_numpy()
        np.testing.assert_allclose([abs(residual).mean(),np.sqrt((residual**2).mean()),residual.mean()],[row.mae,row.rmse,row.bias],atol=1e-10)
        if row.metric=='temperature':
            b=pred[(pred.metric==row.metric)&(pred.variant==row.variant)&(pred.seed==row.seed)&(pred.domain==row.domain)&(pred.horizon_minutes==15)]
            truth=(b.actual-b.last_observed)>=.5
            forecast=(b.predicted-b.last_observed)>=.5
            assert [int((truth&forecast).sum()),int((~truth&forecast).sum()),int((truth&~forecast).sum()),int((~truth&~forecast).sum())]==[row.tp,row.fp,row.fn,row.tn]
        checked+=1
    reloaded=0
    for metric in ['temperature','ph']:
        L=lock['selected_lookbacks'][metric]
        sc=json.loads((DATA/metric/'scaler_train_only.json').read_text())
        real=e.load_npz(DATA/metric/f'test_lookback_{L:03d}min.npz')
        cases=[('real_test',real)]
        if metric=='temperature':cases.append(('synthetic_stress_test',e.load_npz(OUT/'synthetic_stress_test.npz')))
        variants=['real','aug10','aug25'] if metric=='temperature' else ['real']
        for domain,data in cases:
            for variant in variants+['persistence','linear_trend']:
                for seed in (e.CONFIG['seeds'] if variant in variants else [-1]):
                    if seed==-1:
                        x=data['X']*sc['std']+sc['mean']
                        output=getattr(e,variant)(x)
                    else:
                        model=e.Forecaster()
                        model.load_state_dict(torch.load(OUT/'models'/f'{metric}_{variant}_L{L}_seed{seed}'/'weights.pt',weights_only=True,map_location='cpu'))
                        with torch.no_grad():output=model(torch.tensor(data['X'])).numpy()*sc['std']+sc['mean']
                        reloaded+=1
                    for h,minutes in enumerate([15,30,60]):
                        stored=pred[(pred.metric==metric)&(pred.domain==domain)&(pred.variant==variant)&(pred.seed==seed)&(pred.horizon_minutes==minutes)]
                        assert stored.origin_time.tolist()==data['origin_times'].tolist()
                        np.testing.assert_allclose(stored.predicted,output[:,h],atol=1e-6,rtol=0)
                        np.testing.assert_allclose(stored.actual,data['y_raw'][:,h],atol=1e-10)
    L=lock['selected_lookbacks']['temperature']; points=L//5
    sc=json.loads((DATA/'temperature/scaler_train_only.json').read_text())
    lineage={}
    for partition,filename,metafile in [('train','synthetic_train_pool_25pct.npz','synthetic_train_lineage.csv'),('test','synthetic_stress_test.npz','synthetic_stress_lineage.csv')]:
        pool=e.load_npz(OUT/filename); meta=pd.read_csv(OUT/metafile)
        base=e.load_npz(DATA/'temperature'/f'{partition}_lookback_{L:03d}min.npz')
        assert meta.base_partition.eq(partition).all()
        assert set(pool['origin_times'])<=set(base['origin_times'])
        indices=meta.base_window_index.to_numpy()
        np.testing.assert_array_equal(pool['origin_times'],base['origin_times'][indices])
        np.testing.assert_allclose(pool['base_trajectory'][:,:points],base['X'][indices,:,0]*sc['std']+sc['mean'],atol=4e-6,rtol=0)
        np.testing.assert_allclose(pool['base_trajectory'][:,points-1+np.array([3,6,12])],base['y_raw'][indices],atol=4e-6,rtol=0)
        np.testing.assert_allclose(pool['X'][:,:,0]*sc['std']+sc['mean'],pool['full_trajectory'][:,:points],atol=4e-6,rtol=0)
        np.testing.assert_array_equal(pool['y_raw'],pool['full_trajectory'][:,points-1+np.array([3,6,12])])
        np.testing.assert_allclose(pool['y_scaled']*sc['std']+sc['mean'],pool['y_raw'],atol=4e-6,rtol=0)
        lineage[partition]=meta
    assert set(lineage['train'].base_origin).isdisjoint(set(lineage['test'].base_origin))
    assert set(lineage['train'].rate_degC_per_15min).isdisjoint(set(lineage['test'].rate_degC_per_15min))
    assert set(lineage['train'].rise_steps).isdisjoint(set(lineage['test'].rise_steps))
    chosen=[r for r in runs if r['metric']=='temperature' and r['lookback_minutes']==L]
    assert len(set(r['examples_per_epoch'] for r in chosen))==1
    assert len(set(r['optimizer_steps_per_epoch'] for r in chosen))==1
    for r in chosen:
        if r['variant']!='real':
            fraction={'aug10':.1,'aug25':.25}[r['variant']]
            assert r['synthetic_samples']==round(r['examples_per_epoch']*fraction)
    for (metric,domain,variant,h),g in scores.groupby(['metric','domain','variant','horizon_minutes']):
        summary=pd.read_csv(OUT/'metrics_summary.csv')
        a=summary[(summary.metric==metric)&(summary.domain==domain)&(summary.variant==variant)&(summary.horizon_minutes==h)].iloc[0]
        np.testing.assert_allclose([a.mae_mean,a.mae_seed_std,a.rmse_mean,a.rmse_seed_std],[g.mae.mean(),g.mae.std(ddof=0),g.rmse.mean(),g.rmse.std(ddof=0)],atol=1e-10)
    result={'all_checks_passed':True,'verification_type':'Separate local verification script, not independent human/agent review',
            'score_rows_recomputed':checked,'checkpoint_domain_evaluations_reproduced':reloaded,
            'all_24_checkpoint_hashes_match':True,'prepared_dataset_hashes_unchanged':True,
            'synthetic_input_target_coherence':True,'train_test_synthetic_lineage_disjoint':True,
            'equal_maximum_optimizer_step_budget':True,'summary_statistics_recomputed':True,
            'verification_script_sha256':e.sha(__file__)}
    e.save_json(OUT/'local_verification.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
