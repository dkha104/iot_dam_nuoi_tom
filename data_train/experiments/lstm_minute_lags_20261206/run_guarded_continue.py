"""Additional frozen-normal-output experiment; all outputs are new."""
import copy,json,random,time
import numpy as np
import pandas as pd
import torch
import run_minute as s
import guarded_core as g
c=s.c;e=s.e;ROOT=s.ROOT;DATA=ROOT/'results_v1';OUT=ROOT/'guarded_v2'
THRESHOLDS=[.15,.20]

def teacher(seed):
    model=c.Forecaster();model.load_state_dict(torch.load(DATA/'models'/f'real_only_seed{seed}'/'normal.pt',weights_only=True,map_location='cpu'))
    model.eval();return model

def predict(model,data,threshold):
    x,last,gate=g.inputs(data['X_raw'],threshold);model.eval()
    with torch.no_grad():return model(torch.tensor(x),torch.tensor(last),torch.tensor(gate)).numpy()

def assess(metric,ref):
    real,core,hard=metric['real'],metric['core'],metric['hard'];mae=[real[f'mae_{h}'] for h in [15,30,60]]
    rmae=[ref[f'mae_{h}'] for h in [15,30,60]]
    feasible=c.gate(mae,rmae,real['fpr'],ref['fpr'],core['recall'],core['fpr'],hard['fpr'])
    score=float(1-core['recall']+core['fpr']+hard['fpr']+.1*np.mean(np.array(mae)/rmae))
    return feasible,score,(-core['f2'],core['mae'],real['mae'])

def run():
    OUT.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    def log(text):
        print(text,flush=True)
        with (OUT/'progress.log').open('a',encoding='utf-8') as f:f.write(text+'\n')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    audit=json.loads((DATA/'data_audit.json').read_text());sc=audit['scaler']
    tr=e.load_npz(DATA/'train_real.npz');pool=e.load_npz(DATA/'train_enhanced.npz')
    raw=np.concatenate([tr['X_raw'],pool['X_raw']]);target=np.concatenate([tr['y_raw'],pool['y_raw']])
    counts={str(t):int(g.inputs(raw,t)[2].sum()) for t in THRESHOLDS}
    epoch_samples=min(512,min(counts.values()))
    val={k:e.load_npz(DATA/f'validation_{k}.npz') for k in ['real','core','hard']}
    provenance={'thresholds_observed_past15_C':THRESHOLDS,'future_event_threshold_C':.5,'seeds':s.SEEDS,'epochs':120,
      'active_train_counts':counts,'examples_per_epoch':epoch_samples,'batch':128,'learning_rate':.003,'weight_decay':0.,
      'single_lstm':True,'frozen_normal_weights':True,'trainable':'new input columns only + additive correction head',
      'native_minute_dataset':str(DATA),'test_evaluated_only_after_selection':True,'previously_explored_calendar':True,
      'sha256':{str(p):e.sha(p) for p in [ROOT/'PLAN_GUARDED.md',ROOT/'guarded_core.py',ROOT/'run_guarded_continue.py',ROOT/'CONTINUATION.txt',DATA/'data_manifest.json']},
      'teacher_hashes':{str(seed):e.sha(DATA/'models'/f'real_only_seed{seed}'/'normal.pt') for seed in s.SEEDS}}
    provenance['warm_start_hashes']={f'{t}_{seed}':e.sha(ROOT/'guarded_v1/models'/f'gate{round(t*100):02d}_seed{seed}'/'diagnostic.pt') for t in THRESHOLDS for seed in s.SEEDS}
    provenance['continuation_epochs']=120
    provenance['optimizer_reset']=True
    e.save_json(OUT/'protocol_locked_before_training.json',provenance)
    log('LOCKED: active counts '+str(counts)+'; fixed samples/epoch='+str(epoch_samples))
    runs=[]
    for threshold in THRESHOLDS:
        x,last,gate=g.inputs(raw,threshold);active=np.flatnonzero(gate)
        xt=torch.tensor(x);lt=torch.tensor(last);gt=torch.tensor(gate);yt=torch.tensor(target)
        for seed in s.SEEDS:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            base=teacher(seed);model=g.Guarded(base,threshold)
            parent=ROOT/'guarded_v1/models'/f'gate{round(threshold*100):02d}_seed{seed}'/'diagnostic.pt'
            model.load_state_dict(torch.load(parent,weights_only=True,map_location='cpu'))
            ref=c.metric(val['real'],s.predict(base,val['real'],[5,15]))
            opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.003,weight_decay=0.)
            gen=torch.Generator().manual_seed(seed+20000)
            folder=OUT/'models'/f'gate{round(threshold*100):02d}_seed{seed}';folder.mkdir(parents=True,exist_ok=False)
            best={'diagnostic':float('inf'),'strict':(float('inf'),)*3};states={};infos={};hist=[]
            for epoch in range(1,121):
                model.train();ix=torch.tensor(active)[torch.randperm(len(active),generator=gen)[:epoch_samples]];loss_sum=0.
                for j in range(0,len(ix),128):
                    z=ix[j:j+128];opt.zero_grad(set_to_none=True);pr=model(xt[z],lt[z],gt[z])
                    loss=((pr-yt[z])**2).mean()/sc['std']**2+.1*c.negative_penalty(pr-lt[z,None],yt[z]-lt[z,None])
                    loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);opt.step()
                    loss_sum+=float(loss.detach())*len(z)
                metrics={k:c.metric(d,predict(model,d,threshold)) for k,d in val.items()}
                feasible,score,rank=assess(metrics,ref)
                record={'epoch':epoch,'loss':loss_sum/epoch_samples,'strict_feasible':feasible,'diagnostic_score':score}
                for domain,vals in metrics.items():record.update({f'{domain}_{k}':v for k,v in vals.items()})
                hist.append(record)
                for policy,value in [('diagnostic',score)]+([('strict',rank)] if feasible else []):
                    if value<best[policy]:
                        best[policy]=value;states[policy]=copy.deepcopy(model.state_dict());infos[policy]={'epoch':epoch,'value':value,'strict_feasible':feasible,'validation':metrics}
                if epoch in [1,40,80,120]:log(f'gate={threshold} seed={seed} epoch={epoch} recall={metrics["core"]["recall"]:.3f} coreFPR={metrics["core"]["fpr"]:.3f} hardFPR={metrics["hard"]["fpr"]:.3f} normalMAE={metrics["real"]["mae"]:.5f} strict={feasible}')
            for policy,state in states.items():
                with (folder/f'{policy}.pt').open('xb') as f:torch.save(state,f)
            info={'gate':threshold,'seed':seed,'reference':ref,'checkpoints':infos,'epochs':120,'examples_per_epoch':epoch_samples,'parent_checkpoint_sha256':e.sha(parent)}
            e.save_csv(folder/'history.csv',hist);e.save_json(folder/'info.json',info);runs.append(info)
    e.save_json(OUT/'training_runs.json',runs)
    candidates=[];diagnostics=[]
    for threshold in THRESHOLDS:
        for policy in ['strict','diagnostic']:
            rr=[r for r in runs if r['gate']==threshold and policy in r['checkpoints']]
            if len(rr)!=3:continue
            ms={domain:{k:float(np.mean([r['checkpoints'][policy]['validation'][domain][k] for r in rr])) for k in ['mae','f2','fpr']} for domain in ['real','core','hard']}
            recall=float(np.mean([r['checkpoints'][policy]['validation']['core']['recall'] for r in rr]))
            scores=[assess(r['checkpoints'][policy]['validation'],r['reference'])[1] for r in rr]
            item={'gate':threshold,'policy':policy,'mean_score':float(np.mean(scores)),'core_recall':recall,'core_fpr':ms['core']['fpr'],
              'hard_fpr':ms['hard']['fpr'],'real_mae':ms['real']['mae'],'rank':[-ms['core']['f2'],ms['core']['mae'],ms['real']['mae']]}
            (candidates if policy=='strict' else diagnostics).append(item)
    lock={'strict_selected':min(candidates,key=lambda a:a['rank']) if candidates else None,'diagnostic_selected':min(diagnostics,key=lambda a:a['mean_score']),
      'strict_candidates':candidates,'diagnostic_candidates':diagnostics,'test_evaluated_for_selection':False,
      'model_sha256':{str(p.relative_to(OUT)).replace('\\','/'):e.sha(p) for p in (OUT/'models').rglob('*.pt')}}
    e.save_json(OUT/'selection_locked_before_test.json',lock);log('FROZEN '+json.dumps(lock['strict_selected'] or lock['diagnostic_selected']))
    scores=[];predrows=[];preservation=[]
    for split in ['validation','test']:
        for domain in ['real','core','hard']:
            data=e.load_npz(DATA/f'{split}_{domain}.npz')
            for run in runs:
                threshold=run['gate'];seed=run['seed'];base=teacher(seed);baseline=s.predict(base,data,[5,15]);off=g.inputs(data['X_raw'],threshold)[2]==0
                for policy in run['checkpoints']:
                    model=g.Guarded(base,threshold);model.load_state_dict(torch.load(OUT/'models'/f'gate{round(threshold*100):02d}_seed{seed}'/f'{policy}.pt',weights_only=True,map_location='cpu'))
                    pr=predict(model,data,threshold);np.testing.assert_array_equal(pr[off],baseline[off])
                    preservation.append({'split':split,'domain':domain,'gate':threshold,'seed':seed,'policy':policy,'inactive':int(off.sum()),'total':len(off),'inactive_output_exact':True})
                    scores.append({'split':split,'domain':domain,'gate':threshold,'seed':seed,'policy':policy,**c.metric(data,pr)})
                    for i in range(len(pr)):
                        for j,h in enumerate([15,30,60]):predrows.append({'split':split,'domain':domain,'gate':threshold,'seed':seed,'policy':policy,'origin':data['origin_times'][i],
                          'target':data['target_times'][i,j],'horizon':h,'last':float(data['X_raw'][i,-1]),'actual':float(data['y_raw'][i,j]),'predicted':float(pr[i,j]),'baseline':float(baseline[i,j]),'active':bool(not off[i])})
    e.save_csv(OUT/'metrics_per_seed.csv',scores);e.save_csv(OUT/'predictions.csv',predrows);e.save_csv(OUT/'inactive_preservation.csv',preservation)
    df=pd.DataFrame(scores);e.save_csv(OUT/'metrics_mean.csv',df.groupby(['split','domain','gate','policy']).mean(numeric_only=True).reset_index())
    e.save_csv(OUT/'metrics_seed_std.csv',df.groupby(['split','domain','gate','policy']).std(numeric_only=True,ddof=0).reset_index())
    e.save_json(OUT/'completion.json',{'fits':len(runs),'checkpoints':len(lock['model_sha256']),'seconds':time.perf_counter()-started,'single_lstm':True,'inactive_output_exact':True,'no_integration':True})
    log('COMPLETE guarded single-LSTM experiment')

if __name__=='__main__':run()
