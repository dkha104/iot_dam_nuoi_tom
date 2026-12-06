import copy,json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import v8_core as c
import run_guarded_v3 as r

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'alarm_v8'
SEEDS=[17,29,43]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)

def dataset(seed,n,split):
    d=c.generate(seed,n,test=split=='test')
    real=r.e.load_npz(ROOT/f'results_v1/{split}_real.npz')
    ix=np.arange(len(real['X_raw']))
    if split=='train':ix=np.random.default_rng(seed+3).choice(ix,1500,replace=False)
    d['X']=np.concatenate([d['X'],real['X_raw'][ix]])
    d['latent']=np.concatenate([d['latent'],real['full'][ix]])
    d['family']=np.r_[d['family'],np.repeat('real_normal',len(ix))]
    d['y']=d['latent'][:,75]-d['latent'][:,60]>=.5
    return d

def frozen(seed):
    model=c.v5.g.BlockGuardedLSTM(r.teacher(seed))
    model.load_state_dict(torch.load(ROOT/'guarded_v5'/f'seed{seed}.pt',weights_only=True))
    model.eval();model.requires_grad_(False)
    return model

def prepare(model,d,mean,std):
    x=d['X'];inputs=c.v5.inputs(x)
    seq=c.v5.g.inputs(x,-1e6)[0]
    hidden=[];forecast=[]
    with torch.no_grad():
        for i in range(0,len(x),512):
            z=[torch.tensor(t[i:i+512]) for t in inputs]
            hidden.append(model.lstm(z[0])[0][:,-1].numpy())
            forecast.append(model(*z).numpy())
    feat=(c.features(x)-mean)/std
    return (torch.tensor(seq),torch.tensor(np.concatenate(hidden)),torch.tensor(feat)),np.concatenate(forecast)

def probabilities(model,tensors):
    model.eval();values=[]
    with torch.no_grad():
        for i in range(0,len(tensors[0]),512):values.append(torch.sigmoid(model(*[z[i:i+512] for z in tensors])).numpy())
    return np.concatenate(values)

def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    sources=[Path(__file__),ROOT/'v8_core.py',ROOT/'PLAN_V8.txt',ROOT/'v7_core.py',ROOT/'v6_core.py',ROOT/'v5_core.py',ROOT/'v4_core.py',ROOT/'guarded_v3_core.py',ROOT/'evaluate_v3_fresh.py',ROOT/'minute_core.py']
    sources += [ROOT/'guarded_v5'/f'seed{s}.pt' for s in SEEDS]
    save('protocol_before_training.json',{'source_hashes':{str(p):sha(p) for p in sources},'arms':c.ARMS,'seeds':SEEDS,'epochs':35,'batch':128,'learning_rate':.001,'dataset_seeds':[810271,810272,810273],'thresholds':c.THRESHOLDS.tolist(),'frozen_forecast':'V5','no_integration':True})
    train=dataset(810271,240,'train');val=dataset(810272,160,'validation')
    for name,d in [('train',train),('validation',val)]:np.savez_compressed(OUT/f'{name}.npz',**d)
    f=c.features(train['X']);mean=f.mean(axis=0);std=np.maximum(f.std(axis=0),1e-5)
    np.savez_compressed(OUT/'feature_scaler.npz',mean=mean,std=std)
    labels=torch.tensor(train['y'],dtype=torch.float32)
    selections=[];history=[];states={};preds={};parameters={}
    for seed in SEEDS:
        base=frozen(seed);tr,_=prepare(base,train,mean,std);va,_=prepare(base,val,mean,std)
        for arm in c.ARMS:
            torch.manual_seed(seed);model=c.Alarm(arm,len(mean));opt=torch.optim.Adam(model.parameters(),lr=.001)
            params=sum(p.numel() for p in model.parameters());parameters[arm]=params
            generator=torch.Generator().manual_seed(seed+100)
            best=(2,float('inf'));state=None;chosen=None;started=time.perf_counter()
            for epoch in range(1,36):
                model.train()
                for ix in torch.randperm(len(labels),generator=generator).split(128):
                    opt.zero_grad();logits=model(*[z[ix] for z in tr]);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels[ix])
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                p=probabilities(model,va);choice=c.choose(val['y'],p,val['family'])
                rank=(0 if choice['strict'] else 1,choice['value'])
                history.append(dict(seed=seed,arm=arm,epoch=epoch,**choice))
                if rank<best:best=rank;state=copy.deepcopy(model.state_dict());chosen=dict(seed=seed,arm=arm,epoch=epoch,**choice)
            chosen['seconds']=time.perf_counter()-started;chosen['parameters']=params
            with (OUT/f'{arm}_{seed}.pt').open('xb') as file:torch.save(state,file)
            model.load_state_dict(state);preds[f'{arm}_{seed}']=probabilities(model,va)
            selections.append(chosen);states[(arm,seed)]=state
            print('FIT',seed,arm,'strict',chosen['strict'],'recall',round(chosen['pooled_recall'],3),'macroFPR',round(chosen['macro_fpr'],3),'seconds',round(chosen['seconds'],1),flush=True)
    pd.DataFrame(history).to_csv(OUT/'history.csv',index=False)
    np.savez_compressed(OUT/'validation_probabilities.npz',**preds)
    family_selection=[]
    for arm in c.ARMS:
        choices=[z for z in selections if z['arm']==arm]
        family_selection.append({'arm':arm,'strict_seeds':sum(z['strict'] for z in choices),'mean_value':float(np.mean([z['value'] for z in choices])),'mean_recall':float(np.mean([z['pooled_recall'] for z in choices])),'mean_macro_fpr':float(np.mean([z['macro_fpr'] for z in choices]))})
    winner=min(family_selection,key=lambda z:(-z['strict_seeds'],z['mean_value']))
    save('group_choice_before_test.json',{'selected':winner,'all_arms':family_selection,'qualified_all_seeds':winner['strict_seeds']==3,'rule':'maximize strict seed count, then minimize mean validation objective'})
    save('selection_before_test.json',{'selected':selections,'parameter_counts':parameters,'checkpoint_hashes':{p.name:sha(p) for p in OUT.glob('*.pt')}})
    # New test cases are first generated here, after all heads and thresholds are fixed.
    test=dataset(810273,400,'test');np.savez_compressed(OUT/'test.npz',**test)
    rows=[];pdict={};forecasts={};identities=[]
    for seed in SEEDS:
        base=frozen(seed);te,forecast=prepare(base,test,mean,std);forecasts[str(seed)]=forecast
        ref=forecast[:,0]-test['X'][:,-1]>=.5
        for family in np.unique(test['family']):
            mask=test['family']==family
            rows.append(dict(seed=seed,arm='V5_forecast_rule',family=family,threshold=.5,**c.metrics(test['y'][mask],ref[mask].astype(float),.5)))
        for arm in c.ARMS:
            model=c.Alarm(arm,len(mean));model.load_state_dict(states[(arm,seed)])
            p=probabilities(model,te);pdict[f'{arm}_{seed}']=p
            threshold=next(z['threshold'] for z in selections if z['seed']==seed and z['arm']==arm)
            for family in np.unique(test['family']):
                mask=test['family']==family
                rows.append(dict(seed=seed,arm=arm,family=family,threshold=threshold,disagreement=float(((p[mask]>=threshold)!=ref[mask]).mean()),**c.metrics(test['y'][mask],p[mask],threshold)))
            # Running a head has no side effect on the frozen forecasting branch.
            _,after=prepare(base,test,mean,std);np.testing.assert_array_equal(after,forecast)
            identities.append(dict(seed=seed,arm=arm,all_test_forecasts_exact=True))
    np.savez_compressed(OUT/'test_probabilities.npz',**pdict)
    np.savez_compressed(OUT/'frozen_forecasts.npz',**forecasts)
    pd.DataFrame(rows).to_csv(OUT/'metrics_per_seed.csv',index=False)
    avg=pd.DataFrame(rows).groupby(['family','arm']).mean(numeric_only=True).reset_index()
    avg.to_csv(OUT/'metrics_mean.csv',index=False)
    save('forecast_preservation.json',identities)
    lock=json.loads((OUT/'protocol_before_training.json').read_text())
    assert all(sha(p)==h for p,h in lock['source_hashes'].items())
    save('completion.json',{'fits':30,'test_samples':len(test['X']),'frozen_hashes_unchanged':True,'no_integration':True})
    print('COMPLETE',len(test['X']),'test cases',parameters,flush=True)

if __name__=='__main__':main()
