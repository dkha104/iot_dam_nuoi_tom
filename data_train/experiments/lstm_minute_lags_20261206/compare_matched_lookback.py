"""Offline paired correction-branch study; never writes deployed artifacts."""
import copy, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import minute_core as mc
import run_v5_lookback180_lags15_45_90_120 as old
from checkpoint_selection import strict_event_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'matched_lookback_20261207'
ARMS=['L60_common','L180_common','L180_long']
SEEDS=[17,29,43]
EPOCHS=80

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False)

def scenarios(seed,n,heldout=False):
    x,f,m=old.generate_scenarios(seed,n,heldout)
    r=np.random.default_rng(seed+91);t=np.arange(-180,61)
    for i,fam in enumerate(m.family):
        if not fam.startswith('sensor_'): continue
        truth=r.uniform(22,32)+.08*np.sin((t+r.uniform(0,100))/60)
        obs=truth+r.normal(0,.012,len(t))
        if fam=='sensor_spike': obs+=r.uniform(.5,1.5)*np.exp(-.5*((t-r.choice([-2,-1,0]))/r.uniform(.4,.9))**2)
        if fam=='sensor_drift': obs+=r.uniform(.005,.015)*np.maximum(t+r.uniform(40,140),0)
        if fam=='sensor_stuck':
            start=180-int(r.integers(5,100));obs[start:]=obs[start]
        x[i]=obs[:181];f[i]=truth
    extra=[];obs=[]
    for i in range(n):
        truth=r.uniform(22,32)+.04*np.sin(t/40)+r.uniform(.04,.12)*np.maximum(t+r.uniform(1,5),0)
        extra.append(truth);obs.append((truth+r.normal(0,.012,len(t)))[:181])
    x=np.concatenate([x,np.asarray(obs,dtype=np.float32)])
    f=np.concatenate([f,np.asarray(extra,dtype=np.float32)])
    m=pd.concat([m,pd.DataFrame({'family':['early_onset_1_5']*n,'case_id':[f'early1_5-{i}' for i in range(n)]})],ignore_index=True)
    return x,f,m

def inputs(raw,arm):
    a=raw[:,-61:] if arm=='L60_common' else raw
    z=np.zeros((*a.shape,7),np.float32);z[:,:,0]=a-a[:,-1,None]
    for j,lag in enumerate([15,45,90,120],1):
        if lag<a.shape[1] and (j<3 or arm=='L180_long'):z[:,lag:,j]=a[:,lag:]-a[:,:-lag]
    for j,lag in [(5,15),(6,45)]:
        if 2*lag<a.shape[1] and (j==5 or arm=='L180_long'):z[:,2*lag:,j]=a[:,2*lag:]-2*a[:,lag:-lag]+a[:,:-2*lag]
    steps=np.diff(raw[:,-4:],axis=1)
    gate=((np.median(raw[:,-3:],axis=1)-np.median(raw[:,-18:-15],axis=1)>=.15)|((steps.sum(1)>=.12)&(steps.min(1)>.015))).astype(np.float32)
    return torch.tensor(z/.5),torch.tensor(gate)

class Correction(nn.Module):
    def __init__(self):
        super().__init__();self.lstm=nn.LSTM(7,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,3))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,g,b):return b+.5*g[:,None]*self.head(self.lstm(x)[0][:,-1])

@torch.no_grad()
def baseline(model,raw):
    return torch.cat([model(torch.tensor(mc.features(a[:,-61:],[5,15])),torch.tensor(a[:,-1])) for a in np.array_split(raw,max(1,int(np.ceil(len(raw)/256))))]).numpy()

@torch.no_grad()
def predict(model,x,g,b):
    return torch.cat([model(x[i:i+256],g[i:i+256],b[i:i+256]) for i in range(0,len(x),256)]).numpy()

def metrics(x,f,m,p):
    rows=[{'family':'ALL',**old.calc_metrics(f,x,p)}]
    for fam in sorted(m.family.unique()):
        ix=m.family.eq(fam).to_numpy();rows.append({'family':fam,**old.calc_metrics(f[ix],x[ix],p[ix])})
    return rows

def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    deployed=ROOT.parents[2]/'ml'/'temperature_v5'
    protected={str(p):sha(p) for p in deployed.glob('*') if p.is_file()}
    source=ROOT.parents[1]/'pond_iot_2023_raw.csv'
    save('protocol.json',{'arms':ARMS,'seeds':SEEDS,'epochs':EPOCHS,'train_per_family':240,'validation_per_family':120,'test_per_family':300,'rng':[910271,910272,910273], 'scope':'Shared frozen real-only 60m teacher; paired history comparison in correction branch, not exact replication of original 180m teacher experiment.', 'checkpoint':'Validation only; strict recall>=.8,FPR<=.1; each real and synthetic natural MAE horizon <= baseline +1e-6. Rank strict by FPR then recall. Fallback diagnostic only.', 'faults':'Observed sensor error separated from latent true temperature; positive event is latent rise >=.5C/15m; forecast alarm relative to observed last value.', 'data_sha256':sha(source),'script_sha256':sha(Path(__file__)),'protected':protected})
    frame=mc.minute_series(pd.read_csv(source));real={}
    for split in ['train','validation','test']:
        real[split]=old.windows_180(frame,split)
        eligible=(frame.eligible&frame.split.eq(split)&frame.temperature.notna()).to_numpy()
        ends=np.flatnonzero(pd.Series(eligible).rolling(241).sum().eq(241).to_numpy())-60
        ends=ends[frame.index[ends].minute%5==0]
        assert len(ends)==len(real[split]['X_raw'])
        pd.Series(frame.index[ends],name='origin_time').to_csv(OUT/f'{split}_real_origins.csv',index=False)
    print('real counts', {k:len(v['X_raw']) for k,v in real.items()},flush=True)
    tr=scenarios(910271,240);va=scenarios(910272,120)
    for name,(x,f,m) in [('train',tr),('validation',va)]:
        np.savez_compressed(OUT/f'{name}.npz',observed=x,latent=f);m.to_csv(OUT/f'{name}_cases.csv',index=False)
    locked=[]
    for seed in SEEDS:
        teacher=mc.Forecaster();teacherpath=ROOT/f'results_v1/models/real_only_seed{seed}/normal.pt'
        teacher.load_state_dict(torch.load(teacherpath,weights_only=True));teacher.eval()
        tx=np.concatenate([tr[0],real['train']['X_raw']]);ty=np.concatenate([tr[1][:,[195,210,240]],real['train']['y_raw']])
        tb=baseline(teacher,tx);vb=baseline(teacher,va[0]);rb=baseline(teacher,real['validation']['X_raw'])
        normal=np.concatenate([tr[2].family.str.startswith('natural_').to_numpy(),np.ones(len(real['train']['X_raw']),bool)])
        vn=va[2].family.str.startswith('natural_').to_numpy()
        vref=np.abs(vb[vn]-va[1][vn][:,[195,210,240]]).mean(0);rref=np.abs(rb-real['validation']['y_raw']).mean(0)
        targets=torch.tensor(ty);bases=torch.tensor(tb);norm=torch.tensor(normal)
        labels=torch.tensor(np.concatenate([(tr[1][:,195]-tr[1][:,180]>=.5),(real['train']['y_raw'][:,0]-real['train']['X_raw'][:,-1]>=.5)]),dtype=torch.float32)
        last=torch.tensor(tx[:,-1]);history=[]
        for arm in ARMS:
            torch.manual_seed(seed);model=Correction();opt=torch.optim.Adam(model.parameters(),lr=.001)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
            xt,gt=inputs(tx,arm);xv,gv=inputs(va[0],arm);xr,gr=inputs(real['validation']['X_raw'],arm)
            best=None;rank=None
            for epoch in range(1,EPOCHS+1):
                order=torch.randperm(len(tx),generator=torch.Generator().manual_seed(seed*1000+epoch))
                model.train()
                for idx in order.split(128):
                    p=model(xt[idx],gt[idx],bases[idx]);w=torch.where(labels[idx]>0,1.,3.)
                    loss=(((p-targets[idx])**2)*torch.tensor([2.,1.,.5])).mean()
                    loss+=.6*(nn.functional.binary_cross_entropy_with_logits((p[:,0]-last[idx]-.5)/.1,labels[idx],reduction='none')*w).sum()/w.sum()
                    ni=norm[idx]
                    if ni.any():loss+=2*((p[ni]-bases[idx][ni])**2).mean()
                    loss+=1e-5*sum((q*q).sum() for q in model.parameters())
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
                scheduler.step();model.eval();pv=predict(model,xv,gv,torch.tensor(vb));pr=predict(model,xr,gr,torch.tensor(rb))
                met=old.calc_metrics(va[1],va[0],pv)
                vm=np.abs(pv[vn]-va[1][vn][:,[195,210,240]]).mean(0);rm=np.abs(pr-real['validation']['y_raw']).mean(0)
                excess=float(np.maximum(vm-vref-1e-6,0).sum()+np.maximum(rm-rref-1e-6,0).sum())
                strict=bool(excess==0 and strict_event_metrics(met))
                score=(0,met['fpr'],-met['recall']) if strict else (1,10*excess+max(.8-met['recall'],0)*5+met['fpr'],met['mae'])
                if rank is None or score<rank:rank=score;best=copy.deepcopy(model.state_dict());chosen={'seed':seed,'arm':arm,'epoch':epoch,'strict':strict,'validation':met,'normal_excess':excess,'teacher_sha256':sha(teacherpath)}
                history.append({'seed':seed,'arm':arm,'epoch':epoch,'strict':strict,'normal_excess':excess,**met})
                if epoch%10==0:print(seed,arm,epoch,'recall',round(met['recall'],4),'fpr',round(met['fpr'],4),'best',chosen['epoch'],'strict',chosen['strict'],flush=True)
            path=OUT/f'{arm}_seed{seed}.pt';torch.save(best,path);chosen['checkpoint_sha256']=sha(path);locked.append(chosen)
        pd.DataFrame(history).to_csv(OUT/f'history_seed{seed}.csv',index=False)
    save('locked_before_test.json',locked)
    te=scenarios(910273,300,True);np.savez_compressed(OUT/'test.npz',observed=te[0],latent=te[1]);te[2].to_csv(OUT/'test_cases.csv',index=False)
    rows=[];audits=[]
    for item in locked:
        seed,arm=item['seed'],item['arm'];model=Correction();model.load_state_dict(torch.load(OUT/f'{arm}_seed{seed}.pt',weights_only=True));model.eval()
        teacher=mc.Forecaster();teacher.load_state_dict(torch.load(ROOT/f'results_v1/models/real_only_seed{seed}/normal.pt',weights_only=True));teacher.eval()
        for split,x,f,m in [('synthetic',*te),('real',real['test']['X_raw'],real['test']['full'],pd.DataFrame({'family':['real_normal']*len(real['test']['X_raw'])}))]:
            b=baseline(teacher,x);xx,g=inputs(x,arm);p=predict(model,xx,g,torch.tensor(b));off=g.numpy()==0
            assert np.array_equal(p[off],b[off])
            np.savez_compressed(OUT/f'pred_{arm}_{seed}_{split}.npz',prediction=p,baseline=b,gate=g.numpy())
            for row in metrics(x,f,m,p): rows.append({'seed':seed,'arm':arm,'split':split,'strict':item['strict'],**row})
            audits.append({'seed':seed,'arm':arm,'split':split,'gate_off':int(off.sum()),'baseline_mae':float(np.abs(b-f[:,[195,210,240]]).mean()),'model_mae':float(np.abs(p-f[:,[195,210,240]]).mean()),'off_gate_exact':True})
    pd.DataFrame(rows).to_csv(OUT/'test_metrics.csv',index=False);save('preservation.json',audits)
    assert all(sha(Path(p))==h for p,h in protected.items());save('system_unchanged.json',protected)
    print('DONE',OUT,flush=True)

if __name__=='__main__': main()
