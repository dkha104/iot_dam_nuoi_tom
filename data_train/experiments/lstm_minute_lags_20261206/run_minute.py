"""Controlled minute-resolution lag and false-positive experiment; offline only."""
import argparse,copy,json,math,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'lstm_20261206_01'))
import run_experiment_v2 as e
import minute_core as c
RAW=ROOT.parents[1]/'pond_iot_2023_raw.csv'
SEEDS=[17,29,43]
ARMS={'real_only':{'lags':[5,15],'pool':None,'penalty':0.},
      'ordinary_5_15':{'lags':[5,15],'pool':'ordinary','penalty':0.},
      'hard_5_15_mse':{'lags':[5,15],'pool':'enhanced','penalty':0.},
      'lags_5_15':{'lags':[5,15],'pool':'enhanced','penalty':.1},
      'lags_1':{'lags':[1],'pool':'enhanced','penalty':.1},
      'lags_2':{'lags':[2],'pool':'enhanced','penalty':.1},
      'lags_3':{'lags':[3],'pool':'enhanced','penalty':.1},
      'lags_30':{'lags':[30],'pool':'enhanced','penalty':.1},
      'lags_1_2_3':{'lags':[1,2,3],'pool':'enhanced','penalty':.1},
      'lags_1_2_3_30':{'lags':[1,2,3,30],'pool':'enhanced','penalty':.1}}

def prepare(out):
    rawsha=e.sha(RAW);assert rawsha=='ac69aff715a31f3f35439247b02d9e7bf95e409652bf88e5f15329c6effb9dba'
    frame=c.minute_series(pd.read_csv(RAW))
    e.save_csv(out/'minute_series.csv',frame.reset_index())
    datasets={p:c.windows(frame,p) for p in ['train','validation','test']}
    for p,d in datasets.items():e.save_npz(out/f'{p}_real.npz',d)
    count=round(len(datasets['train']['X_raw'])*.25)
    ordinary,om=c.synthetic(datasets['train'],count,20261221,'train','ordinary')
    enhanced,em=c.synthetic(datasets['train'],count,20261221,'train','enhanced')
    e.save_npz(out/'train_ordinary.npz',ordinary);e.save_csv(out/'train_ordinary_lineage.csv',om)
    e.save_npz(out/'train_enhanced.npz',enhanced);e.save_csv(out/'train_enhanced_lineage.csv',em)
    ordinary_idx=np.array([not row['hard_example'] for row in em])
    np.testing.assert_array_equal(ordinary['full'][ordinary_idx],enhanced['full'][ordinary_idx])
    for p,seed in [('validation',20261222),('test',20261223)]:
        for mode,name in [('ordinary','core'),('hard','hard')]:
            data,meta=c.synthetic(datasets[p],len(datasets[p]['X_raw']),seed,p,mode,stress=True)
            e.save_npz(out/f'{p}_{name}.npz',data);e.save_csv(out/f'{p}_{name}_lineage.csv',meta)
    trainvalues=frame.loc[frame.eligible & frame.split.eq('train'),'temperature'].to_numpy()
    scaler={'mean':float(trainvalues.mean()),'std':float(trainvalues.std()),'fit_partition':'train','count':len(trainvalues)}
    audit={'raw_sha256':rawsha,'cadence_minutes':1,'lookback_points':61,'lookback_elapsed_minutes':60,
      'horizons_minutes':[15,30,60],'origin_stride_minutes':5,'interpolation':False,
      'minute_count':len(frame),'eligible_minutes':int(frame.eligible.sum()),'windows':{p:len(d['X_raw']) for p,d in datasets.items()},
      'synthetic_train_count':count,'enhanced_hard_count':int((~ordinary_idx).sum()),'ordinary_cases_paired_exactly':True,
      'target_definition':'completed native-minute median at +15/+30/+60; differs from older five-minute median targets',
      'scaler':scaler,'timezone':'unknown; original naive timestamps retained'}
    e.save_json(out/'data_audit.json',audit)
    files=[p for p in out.iterdir() if p.suffix in ['.npz','.csv']]+[out/'data_audit.json']
    e.save_json(out/'data_manifest.json',{p.name:e.sha(p) for p in files})
    return audit

def predict(model,data,lags):
    model.eval()
    with torch.no_grad():return model(torch.tensor(c.features(data['X_raw'],lags)),torch.tensor(data['X_raw'][:,-1])).numpy()

def train(arm,seed,tr,pools,validation,sc,reference,out,log):
    conf=ARMS[arm];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    raw=tr['X_raw'];y=tr['y_raw']
    if conf['pool']:
        pool=pools[conf['pool']];raw=np.concatenate([raw,pool['X_raw']]);y=np.concatenate([y,pool['y_raw']])
    xt=torch.tensor(c.features(raw,conf['lags']));lt=torch.tensor(raw[:,-1]);yt=torch.tensor(y)
    vx=torch.tensor(np.concatenate([c.features(d['X_raw'],conf['lags']) for d in validation.values()]))
    vl=torch.tensor(np.concatenate([d['X_raw'][:,-1] for d in validation.values()]))
    boundaries=np.cumsum([len(d['X_raw']) for d in validation.values()])[:-1]
    model=c.Forecaster();opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001);gen=torch.Generator().manual_seed(seed+10000)
    best={'normal':float('inf'),'diagnostic':float('inf'),'strict':(float('inf'),)*3};states={};infos={};history=[];started=time.perf_counter()
    folder=out/'models'/f'{arm}_seed{seed}';folder.mkdir(parents=True,exist_ok=False)
    for epoch in range(1,61):
        model.train();order=torch.randperm(len(xt),generator=gen)[:len(tr['X_raw'])];total=0.
        for j in range(0,len(order),128):
            ix=order[j:j+128];opt.zero_grad(set_to_none=True);pr=model(xt[ix],lt[ix])
            loss=((pr-yt[ix])**2).mean()/sc['std']**2
            if conf['penalty']:loss=loss+conf['penalty']*c.negative_penalty(pr-lt[ix,None],yt[ix]-lt[ix,None])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();total+=float(loss.detach())*len(ix)
        model.eval()
        with torch.no_grad():predictions=np.split(model(vx,vl).numpy(),boundaries)
        metric={k:c.metric(d,pr) for (k,d),pr in zip(validation.items(),predictions)}
        real,core,hard=metric['real'],metric['core'],metric['hard'];gate=False;score=None
        choices=[('normal',real['mae'])]
        if reference is not None:
            maes=np.array([real[f'mae_{h}'] for h in [15,30,60]])
            gate=c.gate(maes,reference['mae_per_horizon'],real['fpr'],reference['fpr'],core['recall'],core['fpr'],hard['fpr'])
            score=float(1-core['recall']+core['fpr']+hard['fpr']+.1*np.mean(maes/reference['mae_per_horizon']))
            choices.append(('diagnostic',score))
            if gate:choices.append(('strict',(-core['f2'],core['mae'],real['mae'])))
        row={'epoch':epoch,'train_loss':total/len(tr['X_raw']),'strict_feasible':gate,'diagnostic_score':score}
        for domain,values in metric.items():
            row.update({f'{domain}_{k}':v for k,v in values.items()})
        history.append(row)
        for policy,value in choices:
            if value<best[policy]:
                best[policy]=value;states[policy]=copy.deepcopy(model.state_dict())
                infos[policy]={'epoch':epoch,'selection_value':value,'strict_feasible':gate,'validation':metric}
        if epoch in [1,20,40,60]:log(f'{arm} seed={seed} epoch={epoch} normal_MAE={real["mae"]:.4f} core_recall={core["recall"]:.3f} core_FPR={core["fpr"]:.3f} hard_FPR={hard["fpr"]:.3f} strict={gate}')
    for policy,state in states.items():
        with (folder/f'{policy}.pt').open('xb') as f:torch.save(state,f)
    info={'arm':arm,'seed':seed,'config':conf,'checkpoints':infos,'epochs':60,'real_samples':len(tr['X_raw']),
      'synthetic_samples':len(raw)-len(tr['X_raw']),'examples_per_epoch':len(tr['X_raw']),
      'optimizer_steps_per_epoch':math.ceil(len(tr['X_raw'])/128),'elapsed_seconds':time.perf_counter()-started,'parameter_count':sum(p.numel() for p in model.parameters())}
    e.save_csv(folder/'history.csv',history);e.save_json(folder/'info.json',info)
    return info

def run(out):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    def log(msg):
        print(msg,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as f:f.write(msg+'\n')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    protocol={'arms':ARMS,'seeds':SEEDS,'epochs':60,'lstm_hidden':32,'input_slots':8,'threshold_C_at_15min':.5,'synthetic_ratio':.25,
      'feature_scale_C':.5,'strict_gate':'every real horizon MAE <= real-only reference; real FPR <= reference; core recall >= .8; core FPR <= .1; hard FPR <= .1',
      'diagnostic_score':'1-core recall + core FPR + hard FPR + .1*mean(real horizon MAE/reference)',
      'negative_penalty':'lambda .1, negative weight3/positive weight1, weight-normalized BCE of (predicted delta15-.5)/.1',
      'native_minute_targets':True,'test_calendar_previously_explored':True,'test_evaluated_only_after_selection':True,
      'no_integration':True,'sha256':{str(p):e.sha(p) for p in [Path(__file__),ROOT/'minute_core.py',ROOT/'PLAN.md',RAW]},
      'python':sys.version,'torch':torch.__version__}
    e.save_json(out/'protocol_locked_before_training.json',protocol)
    audit=prepare(out);log('DATA: '+json.dumps(audit['windows'])+f'; synthetic train={audit["synthetic_train_count"]}')
    sc=audit['scaler'];tr=e.load_npz(out/'train_real.npz')
    pools={k:e.load_npz(out/f'train_{k}.npz') for k in ['ordinary','enhanced']}
    val={k:e.load_npz(out/f'validation_{k}.npz') for k in ['real','core','hard']}
    runs=[]
    for seed in SEEDS:runs.append(train('real_only',seed,tr,pools,val,sc,None,out,log))
    normal=[r['checkpoints']['normal']['validation']['real'] for r in runs]
    reference={'mae_per_horizon':np.mean([[r[f'mae_{h}'] for h in [15,30,60]] for r in normal],axis=0).tolist(),'fpr':float(np.mean([r['fpr'] for r in normal]))}
    e.save_json(out/'normal_reference_locked.json',reference);log('REFERENCE: '+json.dumps(reference))
    for arm in ARMS:
        if arm=='real_only':continue
        for seed in SEEDS:runs.append(train(arm,seed,tr,pools,val,sc,reference,out,log))
    e.save_json(out/'training_runs.json',runs)
    records=[]
    for r in runs:
        for policy,info in r['checkpoints'].items():
            for domain,metrics in info['validation'].items():records.append({'arm':r['arm'],'seed':r['seed'],'policy':policy,'domain':domain,'epoch':info['epoch'],**metrics})
    vf=pd.DataFrame(records);e.save_csv(out/'validation_per_seed.csv',vf)
    e.save_csv(out/'validation_mean.csv',vf.groupby(['arm','policy','domain']).mean(numeric_only=True).reset_index())
    stricts=[];diagnostics=[]
    for arm in ARMS:
        if arm=='real_only':continue
        for policy in ['strict','diagnostic']:
            df=vf[(vf.arm==arm)&(vf.policy==policy)]
            if len(df[df.domain=='real'])!=3:continue
            metrics={k:df[df.domain==k].mean(numeric_only=True).to_dict() for k in ['real','core','hard']}
            real,core,hard=metrics['real'],metrics['core'],metrics['hard']
            maes=np.array([real[f'mae_{h}'] for h in [15,30,60]])
            feasible=c.gate(maes,reference['mae_per_horizon'],real['fpr'],reference['fpr'],core['recall'],core['fpr'],hard['fpr'])
            score=float(1-core['recall']+core['fpr']+hard['fpr']+.1*np.mean(maes/reference['mae_per_horizon']))
            entry={'arm':arm,'policy':policy,'real_mae':real['mae'],'core_recall':core['recall'],'core_fpr':core['fpr'],'hard_fpr':hard['fpr'],
              'strict_feasible':feasible,'diagnostic_score':score,'ranking':[-core['f2'],core['mae'],real['mae']]}
            if policy=='strict' and feasible:stricts.append(entry)
            if policy=='diagnostic':diagnostics.append(entry)
    strict=min(stricts,key=lambda x:x['ranking']) if stricts else None;diagnostic=min(diagnostics,key=lambda x:x['diagnostic_score'])
    lock={'strict_selected':strict,'diagnostic_selected':diagnostic,'strict_candidates':stricts,'diagnostic_candidates':diagnostics,
      'test_evaluated_for_selection':False,'model_sha256':{str(p.relative_to(out)).replace('\\','/'):e.sha(p) for p in (out/'models').rglob('*.pt')}}
    e.save_json(out/'selection_locked_before_test.json',lock);log('FROZEN: '+json.dumps({'strict':strict,'diagnostic':diagnostic}))
    scores=[];predrows=[]
    for split in ['validation','test']:
        for domain in ['real','core','hard']:
            data=e.load_npz(out/f'{split}_{domain}.npz')
            for r in runs:
                for policy in r['checkpoints']:
                    model=c.Forecaster();model.load_state_dict(torch.load(out/'models'/f'{r["arm"]}_seed{r["seed"]}'/f'{policy}.pt',weights_only=True,map_location='cpu'))
                    pr=predict(model,data,r['config']['lags']);scores.append({'split':split,'domain':domain,'arm':r['arm'],'seed':r['seed'],'policy':policy,**c.metric(data,pr)})
                    for i in range(len(pr)):
                        for j,h in enumerate([15,30,60]):predrows.append({'split':split,'domain':domain,'arm':r['arm'],'seed':r['seed'],'policy':policy,
                          'origin':data['origin_times'][i],'target':data['target_times'][i,j],'horizon':h,'last':float(data['X_raw'][i,-1]),'actual':float(data['y_raw'][i,j]),'predicted':float(pr[i,j])})
    e.save_csv(out/'metrics_per_seed.csv',scores);e.save_csv(out/'predictions.csv',predrows)
    df=pd.DataFrame(scores)
    e.save_csv(out/'metrics_mean.csv',df.groupby(['split','domain','arm','policy']).mean(numeric_only=True).reset_index())
    e.save_csv(out/'metrics_seed_std.csv',df.groupby(['split','domain','arm','policy']).std(numeric_only=True,ddof=0).reset_index())
    manifest=json.loads((out/'data_manifest.json').read_text());assert all(e.sha(out/p)==h for p,h in manifest.items())
    assert e.sha(RAW)==audit['raw_sha256']
    e.save_json(out/'completion.json',{'fits':len(runs),'checkpoints':len(lock['model_sha256']),'epochs_each':60,
      'elapsed_seconds':time.perf_counter()-started,'data_and_raw_unchanged':True,'no_integration':True})
    log('COMPLETE: all 30 fits and native-minute evaluations saved')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();run(args.output)
