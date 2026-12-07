"""Controlled offline sensitivity improvement; never writes existing artifacts."""
import argparse,copy,json,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_ratio_sweep_20261206'))
import run_sweep as old
import sensitive_core as c
e=old.e;DATA=old.DATA;PREVIOUS=ROOT.parent/'lstm_ratio_sweep_20261206/results_v1'
VARIANTS={'original_mse':{'relative':False,'event_weight':0.},'relative_mse':{'relative':True,'event_weight':0.},
          'relative_event01':{'relative':True,'event_weight':.1},'relative_event03':{'relative':True,'event_weight':.3}}
SEEDS=[17,29,43]

def prepare(data,sc,relative):
    raw=data['X']*sc['std']+sc['mean']
    return (c.features(raw) if relative else data['X']),raw[:,-1,0]

def model_for(variant):return c.RelativeLSTM() if VARIANTS[variant]['relative'] else e.Forecaster()

def forecast(model,x,last,sc,relative):
    out=model(x)
    return c.absolute_forecast(out,last) if relative else out*sc['std']+sc['mean']

def predict(model,data,sc,relative):
    x,last=prepare(data,sc,relative);model.eval()
    with torch.no_grad():return forecast(model,torch.tensor(x),torch.tensor(last),sc,relative).numpy()

def metrics(data,pred,sc):
    out=old.metrics(data,pred,sc);out['f2']=c.f2(out)
    return out

def assess(real,synth,refs,ref_fpr):
    maes=[real[f'mae_{h}'] for h in [15,30,60]]
    feasible=c.strict_gate(maes,refs,real['fpr'],ref_fpr,synth['fpr'])
    sensitivity=float((1-synth['recall'])+synth['fpr']+.1*np.mean(np.asarray(maes)/refs))
    return feasible,sensitivity,c.strict_rank(synth['f2'],synth['mae'],real['mae'])

def train(tr,pool,vr,vs,sc,variant,seed,refs,ref_fpr,out,log):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    conf=VARIANTS[variant];relative=conf['relative'];n=round(len(tr['X'])*.25)
    combined={k:np.concatenate([tr[k],pool[k][:n]]) for k in ['X','y_raw']}
    x,last=prepare(combined,sc,relative);xt=torch.tensor(x);lt=torch.tensor(last);yt=torch.tensor(combined['y_raw'])
    model=model_for(variant);opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    gen=torch.Generator().manual_seed(seed+10000)
    best={'normal':float('inf'),'sensitivity':float('inf'),'strict':(float('inf'),)*3}
    states={};infos={};history=[];started=time.perf_counter()
    folder=out/'models'/f'{variant}_seed{seed}';folder.mkdir(parents=True,exist_ok=False)
    for epoch in range(1,61):
        model.train();order=torch.randperm(len(xt),generator=gen)[:len(tr['X'])];loss_sum=0.
        for j in range(0,len(order),128):
            ix=order[j:j+128];opt.zero_grad(set_to_none=True)
            pred=forecast(model,xt[ix],lt[ix],sc,relative)
            loss=((pred-yt[ix])**2).mean()/(sc['std']**2)
            if conf['event_weight']:
                loss=loss+conf['event_weight']*c.event_penalty(pred-lt[ix,None],yt[ix]-lt[ix,None])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            loss_sum+=float(loss.detach())*len(ix)
        rm=metrics(vr,predict(model,vr,sc,relative),sc);sm=metrics(vs,predict(model,vs,sc,relative),sc)
        feasible,score,rank=assess(rm,sm,refs,ref_fpr)
        assert np.isfinite(score)
        history.append({'epoch':epoch,'train_loss':loss_sum/len(tr['X']),'normal_mae':rm['mae'],'synthetic_mae':sm['mae'],
          'synthetic_recall':sm['recall'],'synthetic_precision':sm['precision'],'synthetic_fpr':sm['fpr'],'synthetic_f2':sm['f2'],
          'normal_fpr':rm['fpr'],'strict_feasible':feasible,'sensitivity_score':score,
          **{f'normal_mae_{h}':rm[f'mae_{h}'] for h in [15,30,60]}})
        choices=[('normal',rm['mae']),('sensitivity',score)]+([('strict',rank)] if feasible else [])
        for policy,value in choices:
            if value<best[policy]:
                best[policy]=value;states[policy]=copy.deepcopy(model.state_dict())
                infos[policy]={'epoch':epoch,'selection_value':value,'strict_feasible':feasible,'validation_real':rm,'validation_synthetic':sm}
        if epoch in [1,20,40,60]:log(f'{variant} seed={seed} epoch={epoch} normal_MAE={rm["mae"]:.4f} recall={sm["recall"]:.3f} synth_FPR={sm["fpr"]:.3f} strict={feasible}')
    for policy,state in states.items():
        with (folder/f'{policy}.pt').open('xb') as f:torch.save(state,f)
    info={'variant':variant,'seed':seed,'config':conf,'train_real':len(tr['X']),'train_synthetic':n,'epochs':60,
      'examples_per_epoch':len(tr['X']),'optimizer_steps_per_epoch':27,'scaler':sc,'checkpoints':infos,'elapsed_seconds':time.perf_counter()-started}
    e.save_csv(folder/'history.csv',history);e.save_json(folder/'info.json',info)
    return info

def run(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    def log(msg):
        print(msg,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    source_manifest=json.loads((DATA/'artifact_manifest.json').read_text())
    assert all(e.sha(DATA/p)==v['sha256'] for p,v in source_manifest.items())
    previous_manifest=json.loads((PREVIOUS/'delivery_manifest_final.json').read_text())
    assert all(e.sha(PREVIOUS/p)==v['sha256'] for p,v in previous_manifest.items())
    refdf=pd.read_csv(PREVIOUS/'metrics_mean.csv')
    refrow=refdf[(refdf.policy=='normal')&(refdf.ratio==0)&(refdf.split=='validation')&(refdf.domain=='real')].iloc[0]
    refs=np.array([refrow[f'mae_{h}'] for h in [15,30,60]]);ref_fpr=float(refrow.fpr)
    protocol={'variants':VARIANTS,'seeds':SEEDS,'ratio_percent_of_real':25,'epochs':60,'batch':128,'lookback_minutes':360,
       'horizons_minutes':[15,30,60],'event_definition':'actual and numerical predicted future rise >= 0.5 C at +15min; unchanged',
       'normal_reference_mae_per_horizon':refs.tolist(),'normal_reference_fpr':ref_fpr,
       'strict_gate':'Each real-validation horizon MAE <= reference; real FPR <= reference; synthetic FPR <= .10',
       'strict_ranking':'max F2, then min synthetic MAE, then min real MAE',
       'sensitivity_score':'1-recall + synthetic FPR + 0.1*mean(real MAE per horizon / reference)',
       'loss':'physical MSE/train_std^2 + lambda*BCEWithLogits((pred_delta15-.5)/.1, actual_delta15>=.5), pos_weight=2',
       'feature_scale_C':.5,'optimizer':'Adam lr .001 weight_decay .0001 clip 1','test_is_reused_exploratory':True,
       'independent_test_claim':False,'no_integration':True,'python':sys.version,'torch':torch.__version__,
       'sha256':{str(p):e.sha(p) for p in [Path(__file__),ROOT/'sensitive_core.py',ROOT/'PLAN.md',DATA/'artifact_manifest.json',PREVIOUS/'synthetic_train_pool.npz',PREVIOUS/'synthetic_validation.npz',PREVIOUS/'metrics_mean.csv']}}
    e.save_json(out/'protocol_locked_before_training.json',protocol)
    sc=json.loads((DATA/'temperature/scaler_train_only.json').read_text())
    tr=e.load_npz(DATA/'temperature/train_lookback_360min.npz');vr=e.load_npz(DATA/'temperature/validation_lookback_360min.npz')
    pool=e.load_npz(PREVIOUS/'synthetic_train_pool.npz');vs=e.load_npz(PREVIOUS/'synthetic_validation.npz')
    log('LOCKED 12 fits: original matched control, relative MSE, event weights .1/.3; unchanged 25% pool and .5 C threshold')
    runs=[]
    for variant in VARIANTS:
        for seed in SEEDS:runs.append(train(tr,pool,vr,vs,sc,variant,seed,refs,ref_fpr,out,log))
    e.save_json(out/'training_runs.json',runs)
    rows=[]
    for run in runs:
        for policy,info in run['checkpoints'].items():
            for domain,key in [('real','validation_real'),('synthetic','validation_synthetic')]:
                rows.append({'variant':run['variant'],'seed':run['seed'],'policy':policy,'domain':domain,'epoch':info['epoch'],**info[key]})
    val=pd.DataFrame(rows);e.save_csv(out/'validation_per_seed.csv',rows)
    agg=val.groupby(['variant','policy','domain']).mean(numeric_only=True).reset_index();e.save_csv(out/'validation_mean.csv',agg)
    candidates=[];diagnostics=[]
    for variant in VARIANTS:
        for policy in ['strict','sensitivity']:
            a=val[(val.variant==variant)&(val.policy==policy)&(val.domain=='real')]
            b=val[(val.variant==variant)&(val.policy==policy)&(val.domain=='synthetic')]
            if len(a)!=3:continue
            rm=a.mean(numeric_only=True).to_dict();sm=b.mean(numeric_only=True).to_dict()
            gate,score,rank=assess(rm,sm,refs,ref_fpr)
            item={'variant':variant,'policy':policy,'normal_mae':rm['mae'],'recall':sm['recall'],'precision':sm['precision'] if np.isfinite(sm['precision']) else None,
               'f2':sm['f2'],'synthetic_fpr':sm['fpr'],'sensitivity_score':score,'strict_feasible':gate,'ranking':rank}
            if policy=='strict' and gate:candidates.append(item)
            if policy=='sensitivity':diagnostics.append(item)
    strict=sorted(candidates,key=lambda r:r['ranking'])[0] if candidates else None
    fallback=min(diagnostics,key=lambda r:r['sensitivity_score'])
    lock={'strict_selected':strict,'sensitivity_selected':fallback,'all_strict_candidates':candidates,'all_sensitivity_candidates':diagnostics,
      'test_used_for_selection':False,'test_is_reused_exploratory':True,'model_sha256':{str(p.relative_to(out)).replace('\\','/'):e.sha(p) for p in (out/'models').rglob('*.pt')}}
    e.save_json(out/'selection_locked_before_test.json',lock)
    log('FROZEN: '+json.dumps({'strict_selected':strict,'sensitivity_selected':fallback}))
    test=e.load_npz(DATA/'temperature/test_lookback_360min.npz');ts=e.load_npz(PREVIOUS/'synthetic_test.npz')
    scores=[];predrows=[]
    for split,cases in [('validation',[('real',vr),('synthetic',vs)]),('test_reused',[('real',test),('synthetic',ts)])]:
        for domain,data in cases:
            _,last=prepare(data,sc,False)
            for run in runs:
                for policy in run['checkpoints']:
                    model=model_for(run['variant']);model.load_state_dict(torch.load(out/'models'/f'{run["variant"]}_seed{run["seed"]}'/f'{policy}.pt',weights_only=True,map_location='cpu'))
                    pr=predict(model,data,sc,VARIANTS[run['variant']]['relative'])
                    scores.append({'split':split,'domain':domain,'variant':run['variant'],'seed':run['seed'],'policy':policy,**metrics(data,pr,sc)})
                    for i in range(len(pr)):
                        for j,h in enumerate([15,30,60]):
                            predrows.append({'split':split,'domain':domain,'variant':run['variant'],'seed':run['seed'],'policy':policy,'origin':data['origin_times'][i],'target':data['target_times'][i,j],
                              'horizon':h,'actual':float(data['y_raw'][i,j]),'predicted':float(pr[i,j]),'last':float(last[i])})
    e.save_csv(out/'metrics_per_seed.csv',scores);e.save_csv(out/'predictions.csv',predrows)
    df=pd.DataFrame(scores)
    e.save_csv(out/'metrics_mean.csv',df.groupby(['split','domain','variant','policy']).mean(numeric_only=True).reset_index())
    e.save_csv(out/'metrics_seed_std.csv',df.groupby(['split','domain','variant','policy']).std(numeric_only=True,ddof=0).reset_index())
    assert all(e.sha(DATA/p)==v['sha256'] for p,v in source_manifest.items())
    assert all(e.sha(PREVIOUS/p)==v['sha256'] for p,v in previous_manifest.items())
    e.save_json(out/'completion.json',{'training_runs':len(runs),'checkpoints':len(lock['model_sha256']),'elapsed_seconds':time.perf_counter()-started,'source_and_previous_outputs_unchanged':True,'no_integration':True})
    log('COMPLETE: forecasts, metrics and checkpoints saved')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
