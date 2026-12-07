"""Offline single-LSTM ratio sweep. Exclusive outputs; never touches live systems."""
import argparse,copy,json,math,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_20261206_01'))
import run_experiment_v2 as e
import sweep_math as m
DATA=ROOT.parents[1]/'prepared/aquaponic_20261206_01/dataset_v1'
RATIOS=[0,15,20,25,30,35,40,45,50]
SEEDS=[17,29,43]
POLICIES=['normal','balanced']

def metrics(data,pred,sc):
    error=np.asarray(pred,dtype=float)-data['y_raw']
    last=data['X'][:,-1,0]*sc['std']+sc['mean']
    out={'mae':float(abs(error).mean()),'rmse':float(np.sqrt((error**2).mean())),'bias':float(error.mean()),'n':len(error)}
    for k,h in enumerate([15,30,60]):
        out[f'mae_{h}']=float(abs(error[:,k]).mean());out[f'rmse_{h}']=float(np.sqrt((error[:,k]**2).mean()))
    return {**out,**m.event_metrics(data['y_raw'][:,0]-last,pred[:,0]-last)}

def train(tr,pool,vr,vs,sc,ratio,seed,refs,out,log):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    n=m.sample_count(len(tr['X']),ratio)
    x=np.concatenate([tr['X'],pool['X'][:n]]);y=np.concatenate([tr['y_scaled'],pool['y_scaled'][:n]])
    xt=torch.tensor(x,dtype=torch.float32);yt=torch.tensor(y,dtype=torch.float32)
    model=e.Forecaster();opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    generator=torch.Generator().manual_seed(seed+10000)
    best={p:float('inf') for p in POLICIES};states={};infos={};history=[]
    folder=out/'models'/f'ratio_{ratio:02d}_seed_{seed}';folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    for epoch in range(1,61):
        model.train();order=torch.randperm(len(xt),generator=generator)[:len(tr['X'])];loss_sum=0.
        for j in range(0,len(order),128):
            rows=order[j:j+128];opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(model(xt[rows]),yt[rows]);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            loss_sum+=float(loss.detach())*len(rows)
        pr=e.predict(model,vr['X'])*sc['std']+sc['mean'];ps=e.predict(model,vs['X'])*sc['std']+sc['mean']
        rm=metrics(vr,pr,sc);sm=metrics(vs,ps,sc)
        b=m.balanced_score(rm['mae'],sm['mae'],*refs)
        assert np.isfinite(b)
        history.append({'epoch':epoch,'train_mse_scaled':loss_sum/len(tr['X']),'normal_mae':rm['mae'],'synthetic_mae':sm['mae'],'balanced_score':b,'synthetic_recall':sm['recall'],'synthetic_fpr':sm['fpr'],'normal_fpr':rm['fpr']})
        for policy,value in [('normal',rm['mae']),('balanced',b)]:
            if value<best[policy]-1e-8:
                best[policy]=value;states[policy]=copy.deepcopy(model.state_dict())
                infos[policy]={'epoch':epoch,'selection_value':value,'validation_normal':rm,'validation_synthetic':sm}
        if epoch in [1,20,40,60]:log(f'ratio={ratio}% seed={seed} epoch={epoch} normal_MAE={rm["mae"]:.4f} synth_MAE={sm["mae"]:.4f} recall={sm["recall"]:.3f}')
    for policy in POLICIES:
        with (folder/f'{policy}.pt').open('xb') as f:torch.save(states[policy],f)
    info={'ratio_percent_of_real':ratio,'synthetic_count':n,'real_count':len(tr['X']),'combined_count':len(x),
          'seed':seed,'epochs':60,'examples_per_epoch':len(tr['X']),'optimizer_steps_per_epoch':math.ceil(len(tr['X'])/128),
          'checkpoints':infos,'elapsed_seconds':time.perf_counter()-start,'scaler':sc,'lookback_points':72}
    e.save_csv(folder/'history.csv',history);e.save_json(folder/'info.json',info)
    return info

def run(out):
    start=time.perf_counter();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    def log(s):
        print(s,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as f:f.write(s+'\n')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    manifest=json.loads((DATA/'artifact_manifest.json').read_text())
    assert all(e.sha(DATA/p)==v['sha256'] for p,v in manifest.items())
    protocol={'ratios_percent_of_real':RATIOS,'seeds':SEEDS,'epochs':60,'lookback_minutes':360,'horizons_minutes':[15,30,60],
      'architecture':e.CONFIG['architecture'],'loss':'MSE standardized; no extra event weighting',
      'optimizer':'Adam lr .001, weight_decay .0001, clip 1, batch 128','selection_policies':POLICIES,
      'balanced_selection_formula':'0.5*(real_validation_MAE/real_persistence_MAE + synthetic_validation_MAE/synthetic_persistence_MAE)',
      'equal_budget':'N_real randomly shuffled combined-pool samples per epoch, 60 epochs for every ratio and seed',
      'knee':'Pareto real/synthetic MAE; normalized positive interior chord distance >= .05; no clear knee otherwise',
      'normal_protection':'Each horizon validation mean MAE <= ratio0 and normal FPR <= ratio0. Separate +5% sensitivity, not deployment approval.',
      'synthetic_seeds':{'train':20261209,'validation':20261210,'test':20261207},
      'synthetic_parameters':e.CONFIG,'test_status':'Chronological test reused from earlier experiment; exploratory, not untouched validation of the new approach.',
      'quality_selection':'Inherited retrospective quality masks and previous 360-minute choice; errors conditional on selected clean intervals.',
      'sha256':{str(p.name):e.sha(p) for p in [Path(__file__),ROOT/'sweep_math.py',ROOT/'PLAN.md',DATA/'artifact_manifest.json',Path(e.__file__)]},
      'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    e.save_json(out/'protocol_locked_before_training.json',protocol)
    sc=json.loads((DATA/'temperature/scaler_train_only.json').read_text())
    tr=e.load_npz(DATA/'temperature/train_lookback_360min.npz');vr=e.load_npz(DATA/'temperature/validation_lookback_360min.npz')
    series=pd.read_csv(DATA/'series_5min_with_quality.csv',parse_dates=['timestamp']).set_index('timestamp')
    pool,tm=e.make_synthetic(tr,series.loc[series.split.eq('train')],sc,m.sample_count(len(tr['X']),50),20261209,'train')
    vs,vm=e.make_synthetic(vr,series.loc[series.split.eq('validation')],sc,len(vr['X']),20261210,'validation',stress=True)
    e.save_npz(out/'synthetic_train_pool.npz',pool);e.save_csv(out/'synthetic_train_lineage.csv',tm)
    e.save_npz(out/'synthetic_validation.npz',vs);e.save_csv(out/'synthetic_validation_lineage.csv',vm)
    refs=[metrics(d,e.persistence(d['X']*sc['std']+sc['mean']),sc)['mae'] for d in [vr,vs]]
    e.save_json(out/'validation_reference.json',{'real_persistence_mae':refs[0],'synthetic_persistence_mae':refs[1]})
    log(f'LOCKED: {len(tr["X"])} real train, {len(pool["X"])} synthetic pool, {len(vr["X"])} validation per domain; 27 fits x 60 epochs')
    runs=[]
    for ratio in RATIOS:
        for seed in SEEDS:runs.append(train(tr,pool,vr,vs,sc,ratio,seed,refs,out,log))
    e.save_json(out/'training_runs.json',runs)
    rows=[]
    for r in runs:
        for policy in POLICIES:
            for domain,key in [('real','validation_normal'),('synthetic','validation_synthetic')]:
                rows.append({'ratio':r['ratio_percent_of_real'],'seed':r['seed'],'policy':policy,'domain':domain,'epoch':r['checkpoints'][policy]['epoch'],**r['checkpoints'][policy][key]})
    val=pd.DataFrame(rows);e.save_csv(out/'validation_per_seed.csv',rows)
    avg=val.groupby(['policy','ratio','domain']).mean(numeric_only=True).reset_index()
    e.save_csv(out/'validation_summary.csv',avg)
    selections={}
    for policy in POLICIES:
        a=avg[(avg.policy==policy)&(avg.domain=='real')].sort_values('ratio').set_index('ratio')
        b=avg[(avg.policy==policy)&(avg.domain=='synthetic')].sort_values('ratio').set_index('ratio')
        knee=m.pareto_knee(a.index,a.mae,b.mae)
        score=[m.balanced_score(a.loc[r,'mae'],b.loc[r,'mae'],*refs) for r in a.index]
        feasible={str(tol):[int(r) for r in a.index if m.normal_feasible(a.loc[r,['mae_15','mae_30','mae_60']].to_numpy(float),a.loc[0,['mae_15','mae_30','mae_60']].to_numpy(float),a.loc[r,'fpr'],a.loc[0,'fpr'],tol)] for tol in [0.,.05]}
        seed_knees=[]
        for seed in SEEDS:
            sa=val[(val.policy==policy)&(val.seed==seed)&(val.domain=='real')].sort_values('ratio')
            sb=val[(val.policy==policy)&(val.seed==seed)&(val.domain=='synthetic')].sort_values('ratio')
            seed_knees.append({'seed':seed,**m.pareto_knee(sa.ratio,sa.mae,sb.mae)})
        selections[policy]={'knee':knee,'best_balanced_ratio':int(a.index[int(np.argmin(score))]),'normal_feasible_ratios':feasible,'seed_knees':seed_knees}
    e.save_json(out/'selection_locked_before_test.json',{'selection':selections,'checkpoint_sha256':{str(p.relative_to(out)).replace('\\','/'):e.sha(p) for p in (out/'models').rglob('*.pt')},'test_used_for_selection':False,'test_is_reused_exploratory':True})
    log('FROZEN selection: '+json.dumps(selections))
    test=e.load_npz(DATA/'temperature/test_lookback_360min.npz')
    ts,meta=e.make_synthetic(test,series.loc[series.split.eq('test')],sc,len(test['X']),20261207,'test',stress=True)
    e.save_npz(out/'synthetic_test.npz',ts);e.save_csv(out/'synthetic_test_lineage.csv',meta)
    scores=[];pred_rows=[]
    for split,cases in [('validation',[('real',vr),('synthetic',vs)]),('test_reused',[('real',test),('synthetic',ts)])]:
        for domain,data in cases:
            def record(ratio,seed,policy,pred):
                scores.append({'split':split,'domain':domain,'ratio':ratio,'seed':seed,'policy':policy,**metrics(data,pred,sc)})
                last=data['X'][:,-1,0]*sc['std']+sc['mean']
                for i in range(len(pred)):
                    for h,minute in enumerate([15,30,60]):
                        pred_rows.append({'split':split,'domain':domain,'ratio':ratio,'seed':seed,'policy':policy,'origin':data['origin_times'][i],'target':data['target_times'][i,h],'horizon':minute,'actual':float(data['y_raw'][i,h]),'predicted':float(pred[i,h]),'last':float(last[i])})
            for name,fn in [('persistence',e.persistence),('linear',e.linear_trend)]:record(-1,-1,name,fn(data['X']*sc['std']+sc['mean']))
            for ratio in RATIOS:
                for seed in SEEDS:
                    for policy in POLICIES:
                        model=e.Forecaster();model.load_state_dict(torch.load(out/'models'/f'ratio_{ratio:02d}_seed_{seed}'/f'{policy}.pt',weights_only=True,map_location='cpu'))
                        record(ratio,seed,policy,e.predict(model,data['X'])*sc['std']+sc['mean'])
    e.save_csv(out/'metrics_per_seed.csv',scores);e.save_csv(out/'predictions.csv',pred_rows)
    df=pd.DataFrame(scores)
    mean=df.groupby(['split','domain','policy','ratio']).mean(numeric_only=True).reset_index()
    e.save_csv(out/'metrics_mean.csv',mean)
    std=df.groupby(['split','domain','policy','ratio']).std(numeric_only=True,ddof=0).reset_index()
    e.save_csv(out/'metrics_seed_std.csv',std)
    assert all(e.sha(DATA/p)==v['sha256'] for p,v in manifest.items())
    e.save_json(out/'completion.json',{'fits':len(runs),'saved_checkpoints':54,'epochs_per_fit':60,'source_unchanged':True,'integration':False,'elapsed_seconds':time.perf_counter()-start})
    log('COMPLETE: all 27 fits and 54 checkpoint evaluations saved')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
