import json,copy,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import v5_core as v
import v4_core as v4
import run_guarded_v3 as r

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'guarded_v5'
SEEDS=[17,29,43]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def pred(model,x):
    model.eval()
    with torch.no_grad():return model(*[torch.tensor(z) for z in v.inputs(x)]).numpy()
def score(full,x,p):
    return v.old.metrics(full[:,[75,90,120]],p,full[:,75]-full[:,60]>=.5,p[:,0]-x[:,-1]>=.5)

def predict_v4(model,x):
    model.eval()
    with torch.no_grad():return model(*[torch.tensor(z) for z in v4.inputs(x)]).numpy()

def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    sources=[Path(__file__),ROOT/'v5_core.py',ROOT/'PLAN_V5.txt',ROOT/'v4_core.py',ROOT/'guarded_v3_core.py',ROOT/'evaluate_v3_fresh.py']
    sources += [ROOT/'guarded_v4'/f'seed{s}.pt' for s in SEEDS]
    lock={'train_seed':530172,'validation_seed':530173,'test_seed':530174,'epochs':80,'seeds':SEEDS,
          'threshold_event':.5,'source_hashes':{str(p):sha(p) for p in sources},'no_integration':True}
    save('protocol_before_training.json',lock)
    tx,tf,tm=v.generate(530172,400);vx,vf,vm=v.generate(530173,160)
    np.savez_compressed(OUT/'train.npz',X=tx,latent=tf,family=tm.family.to_numpy(str))
    np.savez_compressed(OUT/'validation.npz',X=vx,latent=vf,family=vm.family.to_numpy(str))
    real=r.e.load_npz(ROOT/'results_v1/validation_real.npz')
    inp=[torch.tensor(z) for z in v.inputs(tx)]
    y=torch.tensor(tf[:,[75,90,120]])
    event=torch.tensor(tf[:,75]-tf[:,60]>=.5,dtype=torch.float32)
    natural=vm.family.isin(['natural_diurnal','natural_gate_crossing']).to_numpy()
    models={};hist=[];selection=[]
    for seed in SEEDS:
        torch.manual_seed(seed);base=r.teacher(seed)
        model=v.g.BlockGuardedLSTM(base)
        model.load_state_dict(torch.load(ROOT/'guarded_v4'/f'seed{seed}.pt',weights_only=True))
        opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=.0001)
        ref=r.s.predict(base,real,[5,15]);ref_mae=np.abs(ref-real['y_raw']).mean(axis=0)
        basev=r.s.predict(base,{'X_raw':vx},[5,15])
        best=float('inf');state=None;info=None;strict_best=float('inf');strict_state=None;strict_info=None
        base_train=torch.tensor(r.s.predict(base,{'X_raw':tx},[5,15]))
        natural_train=torch.tensor(tm.family.isin(['natural_diurnal','natural_gate_crossing']).to_numpy())
        for epoch in range(1,81):
            model.train();ix=torch.randperm(len(tx))
            for batch in ix.split(128):
                opt.zero_grad();p=model(*[z[batch] for z in inp])
                mse=(((p-y[batch])**2)*torch.tensor([2.,1.,.5])).mean()
                logits=(p[:,0]-inp[1][batch]-.5)/.1
                ce=torch.nn.functional.binary_cross_entropy_with_logits(logits,event[batch],reduction='none')
                weights=torch.where(event[batch]>0,1.,3.)
                preserve=((p-base_train[batch])**2).mean(dim=1)
                loss=mse+.6*(ce*weights).mean()+2*(preserve*natural_train[batch]).mean()+1e-5*model.trainable_l2()
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            scheduler.step()
            pv=pred(model,vx);pr=pred(model,real['X_raw'])
            normal_ok=bool(np.all(np.abs(pr-real['y_raw']).mean(axis=0)<=ref_mae+1e-8))
            observable=~vm.family.eq('unobservable_future_onset').to_numpy()
            metrics=score(vf[observable],vx[observable],pv[observable])
            synth_ok=True
            for family in ['natural_diurnal','natural_gate_crossing']:
                mask=vm.family.eq(family).to_numpy()
                synth_ok &= bool(np.all(np.abs(pv[mask]-vf[mask][:,[75,90,120]]).mean(axis=0)<=np.abs(basev[mask]-vf[mask][:,[75,90,120]]).mean(axis=0)+1e-8))
            strict_ok=normal_ok and synth_ok and metrics['recall']>=.8 and metrics['fpr']<=.1
            natural_mae=np.abs(pv[natural]-vf[natural][:,[75,90,120]]).mean()
            baseline_mae=np.abs(basev[natural]-vf[natural][:,[75,90,120]]).mean()
            value=1-metrics['recall']+2*metrics['fpr']+.15*metrics['mae']+max(0,float(natural_mae-baseline_mae))
            hist.append(dict(seed=seed,epoch=epoch,normal_ok=normal_ok,synthetic_normal_ok=synth_ok,strict_ok=strict_ok,value=value,**metrics))
            if normal_ok and value<best:
                best=value;state=copy.deepcopy(model.state_dict());info=dict(seed=seed,epoch=epoch,validation=metrics,normal_ok=True)
            if strict_ok and value<strict_best:
                strict_best=value;strict_state=copy.deepcopy(model.state_dict());strict_info=dict(seed=seed,epoch=epoch,validation=metrics,normal_ok=True,strict_qualified=True)
            if epoch%20==0:print(seed,epoch,'recall',round(metrics['recall'],3),'fpr',round(metrics['fpr'],3),'normal',normal_ok,flush=True)
        if strict_state is not None:state=strict_state;info=strict_info
        else:info['strict_qualified']=False
        if state is None:
            state=torch.load(ROOT/'guarded_v4'/f'seed{seed}.pt',weights_only=True)
            info={'seed':seed,'fallback':True,'reason':'no normal-preserving checkpoint; V3 weights with V4 gate diagnostic only'}
        with (OUT/f'seed{seed}.pt').open('xb') as f:torch.save(state,f)
        models[seed]=state;selection.append(info)
    pd.DataFrame(hist).to_csv(OUT/'history.csv',index=False)
    save('selection_before_test.json',{'selection':selection,'hashes':{str(s):sha(OUT/f'seed{s}.pt') for s in SEEDS}})
    # Final test is generated only after selection; no post-test updates.
    x,full,meta=v.generate(530174,400,heldout=True)
    np.savez_compressed(OUT/'test.npz',X=x,latent=full,family=meta.family.to_numpy(str))
    meta.to_csv(OUT/'test_cases.csv',index=False)
    rows=[];pres=[];allpred={}
    for seed in SEEDS:
        base=r.teacher(seed);baseline=r.s.predict(base,{'X_raw':x},[5,15])
        for version in ['teacher','v4','v5']:
            if version=='teacher':p=baseline
            else:
                model=v.g.BlockGuardedLSTM(base)
                model.load_state_dict(models[seed] if version=='v5' else torch.load(ROOT/'guarded_v4'/f'seed{seed}.pt',weights_only=True))
                p=pred(model,x) if version=='v5' else predict_v4(model,x)
                if version=='v5':
                    off=v.inputs(x)[2]==0
                    np.testing.assert_array_equal(p[off],baseline[off])
                    for split in ['validation','test']:
                        d=r.e.load_npz(ROOT/f'results_v1/{split}_real.npz');a=pred(model,d['X_raw']);b=r.s.predict(base,d,[5,15])
                        pres.append({'seed':seed,'split':split,'exact':bool(np.array_equal(a,b)), 'mae_v5':np.abs(a-d['y_raw']).mean(axis=0).tolist(),'mae_teacher':np.abs(b-d['y_raw']).mean(axis=0).tolist()})
            allpred[f'{version}_{seed}']=p
            for family in meta.family.unique():
                mask=meta.family.eq(family).to_numpy()
                rows.append(dict(seed=seed,version=version,family=family,**score(full[mask],x[mask],p[mask])))
    np.savez_compressed(OUT/'predictions.npz',**allpred)
    pd.DataFrame(rows).to_csv(OUT/'metrics_per_seed.csv',index=False)
    means=pd.DataFrame(rows).groupby(['family','version']).mean(numeric_only=True).reset_index()
    means.to_csv(OUT/'metrics_mean.csv',index=False)
    save('normal_preservation.json',pres)
    assert all(sha(p)==h for p,h in lock['source_hashes'].items())
    save('completion.json',{'source_hashes_unchanged':True,'fits':3,'no_integration':True})
    print(means[['family','version','recall','fpr','mae']].to_string(index=False),flush=True)

if __name__=='__main__':main()
