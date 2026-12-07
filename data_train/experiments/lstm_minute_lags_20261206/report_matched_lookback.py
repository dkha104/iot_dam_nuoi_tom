"""Independent read-back audit and paired-study summary. Creates new artifacts only."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from minute_core import minute_series

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'matched_lookback_20261207'

def measure(x,f,p):
    actual=f[:,195]-f[:,180]>=.5;alarm=p[:,0]-x[:,-1]>=.5
    tp=int((actual&alarm).sum());fn=int((actual&~alarm).sum());fp=int((~actual&alarm).sum());tn=int((~actual&~alarm).sum())
    error=np.abs(p-f[:,[195,210,240]])
    return {'tp':tp,'fn':fn,'fp':fp,'tn':tn,'recall':tp/(tp+fn) if tp+fn else np.nan,'fpr':fp/(fp+tn) if fp+tn else np.nan,'mae':float(error.mean()),**{f'mae_{h}':float(error[:,i].mean()) for i,h in enumerate([15,30,60])}}

def main():
    table=pd.read_csv(OUT/'test_metrics.csv');locked=json.loads((OUT/'locked_before_test.json').read_text())
    meta=pd.read_csv(OUT/'test_cases.csv');data=np.load(OUT/'test.npz');x,f=data['observed'],data['latent']
    series=minute_series(pd.read_csv(ROOT.parents[1]/'pond_iot_2023_raw.csv')).temperature
    origins=pd.to_datetime(pd.read_csv(OUT/'test_real_origins.csv').origin_time)
    real_full=np.asarray([series.reindex(pd.date_range(o-pd.Timedelta(minutes=180),o+pd.Timedelta(minutes=60),freq='min')).to_numpy() for o in origins],dtype=np.float32)
    assert np.isfinite(real_full).all()
    rows=[];pair=[]
    for item in locked:
        arm,seed=item['arm'],item['seed'];weight=OUT/f'{arm}_seed{seed}.pt'
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==item['checkpoint_sha256']
        history=pd.read_csv(OUT/f'history_seed{seed}.csv');history=history[history.arm==arm]
        assert len(history)==80 and history.epoch.nunique()==80
        def rank(row):
            return (0,row.fpr,-row.recall) if row.strict else (1,10*row.normal_excess+max(.8-row.recall,0)*5+row.fpr,row.mae)
        best=min((row for _,row in history.iterrows()),key=rank)
        assert best.epoch==item['epoch'] and bool(best.strict)==item['strict']
        pred=np.load(OUT/f'pred_{arm}_{seed}_synthetic.npz');p=pred['prediction']
        for family in ['ALL',*meta.family.unique()]:
            ix=np.ones(len(x),bool) if family=='ALL' else meta.family.eq(family).to_numpy()
            m=measure(x[ix],f[ix],p[ix]);saved=table[(table.arm==arm)&(table.seed==seed)&(table.split=='synthetic')&(table.family==family)].iloc[0]
            for k,v in m.items():assert np.isclose(saved[k],v,equal_nan=True,rtol=1e-6,atol=1e-7),(arm,seed,family,k)
        ix=~meta.family.eq('unobservable_future_onset').to_numpy();obs=measure(x[ix],f[ix],p[ix])
        families=table[(table.arm==arm)&(table.seed==seed)&(table.split=='synthetic')&(table.family!='ALL')]
        normal=meta.family.str.startswith('natural_').to_numpy()
        normal_mae=np.abs(p[normal]-f[normal][:,[195,210,240]]).mean(0)
        base_mae=np.abs(pred['baseline'][normal]-f[normal][:,[195,210,240]]).mean(0)
        real=np.load(OUT/f'pred_{arm}_{seed}_real.npz')
        for arr in [pred,real]:
            off=arr['gate']==0;assert np.array_equal(arr['prediction'][off],arr['baseline'][off])
        rm=table[(table.arm==arm)&(table.seed==seed)&(table.split=='real')&(table.family=='ALL')].iloc[0]
        real_check=measure(real_full[:,:181],real_full,real['prediction'])
        for k,v in real_check.items():assert np.isclose(rm[k],v,equal_nan=True,rtol=1e-6,atol=1e-7),(arm,seed,'real',k)
        rows.append({'arm':arm,'seed':seed,'epoch':item['epoch'],'strict_validation':item['strict'],
            'all_recall':measure(x,f,p)['recall'],
            'observable_recall':obs['recall'],'observable_fpr':obs['fpr'],'macro_family_fpr':families.fpr.mean(),
            'real_mae':rm.mae,'natural_mae':float(normal_mae.mean()),'natural_baseline_mae':float(base_mae.mean()),
            'natural_worst_horizon_increase':float((normal_mae-base_mae).max()),'real_max_prediction_change':float(np.abs(real['prediction']-real['baseline']).max()),
            'turnaround_fpr':float(families[families.family=='heldout_turnaround'].fpr.iloc[0]),
            'early_1_5_recall':float(families[families.family=='early_onset_1_5'].recall.iloc[0])})
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'comparison_by_seed.csv',index=False)
    mean=summary.groupby('arm').mean(numeric_only=True);std=summary.groupby('arm').std(numeric_only=True)
    mean.to_csv(OUT/'comparison_mean.csv');std.to_csv(OUT/'comparison_std.csv')
    for seed in summary.seed.unique():
        s=summary[summary.seed==seed].set_index('arm')
        for arm in ['L180_common','L180_long']:
            pair.append({'seed':seed,'contrast':arm+' - L60_common',**{k:float(s.loc[arm,k]-s.loc['L60_common',k]) for k in ['observable_recall','observable_fpr','macro_family_fpr','real_mae','natural_mae']}})
    pd.DataFrame(pair).to_csv(OUT/'paired_differences.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,col,title in zip(axes,['observable_recall','macro_family_fpr','natural_mae'],['Observable-event recall (higher better)','Mean family FPR (lower better)','Synthetic normal MAE (C)']):
        ax.bar(mean.index,mean[col],yerr=std[col],capsize=4,color=['#4477AA','#66CCEE','#228833']);ax.set_title(title);ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Matched histories: 3 training seeds; bars show mean +/- SD');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160)
    protected=json.loads((OUT/'system_unchanged.json').read_text())
    assert protected and all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    text='PAIRED 60 / 180 MINUTE HISTORY STUDY\n\n'+summary.to_string(index=False)+'\n\nMEAN\n'+mean.to_string()+'\n\nPAIRED DIFFERENCES\n'+pd.DataFrame(pair).to_string(index=False)
    text+='\n\nInterpretation and limits:\n- Frozen 60-minute baseline shared by all arms. Only correction history/features differ. Not a replication of original Teacher180.\n- Common channels: relative temperature, delta15, delta45, acceleration15. Long arm adds delta90, delta120, acceleration45. Same 32-unit LSTM and parameter count.\n- Shared train/validation/test cases and origins. No test-driven checkpoint selection. 3 seeds quantify optimizer variability, not independent ponds.\n- Event label: latent temperature rise >=0.5 C in next15min. Alarm: predicted15 minus current measured temperature >=0.5 C.\n- Observable recall excludes future onset with no past signal. ALL rows retain those cases. NaN means zero positives or negatives, not zero performance.\n- Sensor faults perturb observations, not true temperature. New 1-5min onset family is harder than original 3-18min onset. Results are not directly comparable with pasted 180-minute table.\n- Strict checkpoint requires validation recall>=80%, FPR<=10%, and no per-horizon MAE degradation beyond 1e-6C on real and synthetic normal data. Diagnostic fallback is not deployment-qualified.\n- Real test has only143 overlapping windows from one source, not independent field events. Synthetic event performance is not field validation.\n- Gate-off predictions independently verified bit-identical to shared teacher. Gate-on normal predictions require separate MAE assessment.\n- Test metrics recomputed from saved predictions; checkpoint hashes and deployed artifacts verified. System model was not changed.\n'
    with (OUT/'report.txt').open('x',encoding='utf-8') as out:out.write(text)
    print(summary.to_string(index=False));print('AUDIT PASS')

if __name__=='__main__':main()
