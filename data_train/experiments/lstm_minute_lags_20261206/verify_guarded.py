"""Verify frozen weights, single LSTM, inactive identity and saved metrics."""
import json
import numpy as np
import pandas as pd
import torch
import run_guarded as r
g=r.g;c=r.c;e=r.e;ROOT=r.ROOT;DATA=r.DATA

def verify(out):
    protocol=json.loads((out/'protocol_locked_before_training.json').read_text())
    for p,h in protocol['sha256'].items():assert e.sha(p)==h
    for seed,h in protocol['teacher_hashes'].items():assert e.sha(DATA/'models'/f'real_only_seed{seed}'/'normal.pt')==h
    lock=json.loads((out/'selection_locked_before_test.json').read_text())
    for p,h in lock['model_sha256'].items():assert e.sha(out/p)==h
    runs=json.loads((out/'training_runs.json').read_text());scores=pd.read_csv(out/'metrics_per_seed.csv');pred=pd.read_csv(out/'predictions.csv')
    groups={key:df for key,df in pred.groupby(['split','domain','gate','seed','policy'])}
    datasets={(p,d):e.load_npz(DATA/f'{p}_{d}.npz') for p in ['validation','test'] for d in ['real','core','hard']}
    for run in runs:
        folder=out/'models'/f'gate{round(run["gate"]*100):02d}_seed{run["seed"]}'
        hist=pd.read_csv(folder/'history.csv');assert len(hist)==protocol['epochs']
        assert run['examples_per_epoch']==protocol['examples_per_epoch']
        for policy,info in run['checkpoints'].items():
            x=hist[hist.epoch==info['epoch']].iloc[0]
            if policy=='diagnostic':assert x.diagnostic_score<=hist.diagnostic_score.min()+1e-12
            else:
                assert x.strict_feasible
                assert x.epoch==hist[hist.strict_feasible].sort_values(['core_f2','core_mae','real_mae'],ascending=[False,True,True]).iloc[0].epoch
            gate,_,_=r.assess(info['validation'],run['reference'])
            assert gate==info['strict_feasible']
        if 'parent_checkpoint_sha256' in run:
            parent=ROOT/'guarded_v1/models'/f'gate{round(run["gate"]*100):02d}_seed{run["seed"]}'/'diagnostic.pt'
            assert e.sha(parent)==run['parent_checkpoint_sha256']
    inactive_total=0
    for row in scores.itertuples():
        data=datasets[(row.split,row.domain)];base=r.teacher(row.seed);model=g.Guarded(base,row.gate)
        model.load_state_dict(torch.load(out/'models'/f'gate{round(row.gate*100):02d}_seed{row.seed}'/f'{row.policy}.pt',weights_only=True,map_location='cpu'))
        assert sum(isinstance(m,torch.nn.LSTM) for m in model.modules())==1
        for name in ['weight_hh_l0','bias_ih_l0','bias_hh_l0']:
            np.testing.assert_array_equal(getattr(model.lstm,name).detach(),getattr(base.lstm,name).detach())
        for name in ['weight','bias']:np.testing.assert_array_equal(getattr(model.head,name).detach(),getattr(base.head,name).detach())
        np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[:,[0,4,5,7]],base.lstm.weight_ih_l0.detach()[:,[0,4,5,7]])
        p=r.predict(model,data,row.gate);baseline=r.s.predict(base,data,[5,15])
        raw=data['X_raw'];off=(raw[:,-1]-raw[:,-16])<row.gate
        np.testing.assert_array_equal(p[off],baseline[off]);inactive_total+=int(off.sum())
        a=groups[(row.split,row.domain,row.gate,row.seed,row.policy)]
        for j,h in enumerate([15,30,60]):
            b=a[a.horizon==h]
            assert b.origin.tolist()==data['origin_times'].tolist() and b.target.tolist()==data['target_times'][:,j].tolist()
            np.testing.assert_allclose(b.predicted,p[:,j],atol=1e-6,rtol=0);np.testing.assert_allclose(b.actual,data['y_raw'][:,j],atol=1e-10,rtol=0)
            assert abs(abs(b.predicted-b.actual).mean()-getattr(row,f'mae_{h}'))<1e-10
            np.testing.assert_array_equal(b.active.to_numpy(bool),~off)
            np.testing.assert_array_equal(b.loc[off,'predicted'],b.loc[off,'baseline'])
        residual=a.predicted-a.actual
        np.testing.assert_allclose([abs(residual).mean(),np.sqrt((residual**2).mean())],[row.mae,row.rmse],atol=1e-10)
        b=a[a.horizon==15];truth=(b.actual-b['last'])>=.5;forecast=(b.predicted-b['last'])>=.5
        tp=int((truth&forecast).sum());fp=int((~truth&forecast).sum());fn=int((truth&~forecast).sum());tn=int((~truth&~forecast).sum())
        assert [tp,fp,fn,tn]==[row.tp,row.fp,row.fn,row.tn]
        for name,n,den in [('recall',tp,tp+fn),('precision',tp,tp+fp),('fpr',fp,fp+tn)]:
            if den:assert abs(getattr(row,name)-n/den)<1e-10
            else:assert pd.isna(getattr(row,name))
    if lock['strict_selected']:
        selected=lock['strict_selected'];assert selected==min(lock['strict_candidates'],key=lambda a:a['rank'])
        rr=[run for run in runs if run['gate']==selected['gate']];assert len(rr)==3
        assert all(run['checkpoints']['strict']['strict_feasible'] for run in rr)
    assert lock['diagnostic_selected']==min(lock['diagnostic_candidates'],key=lambda a:a['mean_score'])
    av=pd.read_csv(out/'metrics_mean.csv');sd=pd.read_csv(out/'metrics_seed_std.csv')
    for key,df in scores.groupby(['split','domain','gate','policy']):
        a=av;b=sd
        for k,v in zip(['split','domain','gate','policy'],key):a=a[a[k]==v];b=b[b[k]==v]
        for col in ['mae','mae_15','mae_30','mae_60','tp','fp','fn','tn']:
            np.testing.assert_allclose([a[col].iloc[0],b[col].iloc[0]],[df[col].mean(),df[col].std(ddof=0)],atol=1e-10)
    result={'all_checks_passed':True,'checkpoint_metric_groups_reproduced':len(scores),'checkpoint_hashes_verified':len(lock['model_sha256']),
      'inactive_window_predictions_exactly_preserved':inactive_total,'single_lstm_verified':True,'frozen_weights_bitwise_unchanged':True,
      'future_event_threshold_still_05C':True,'paired_teacher_strict_gate_verified':True,'review':'local self-verification',
      'verification_script_sha256':e.sha(__file__)}
    e.save_json(out/'verification.json',result);print(out.name,json.dumps(result))

if __name__=='__main__':
    torch.set_num_threads(4)
    for name in ['guarded_v1','guarded_v2']:verify(ROOT/name)
