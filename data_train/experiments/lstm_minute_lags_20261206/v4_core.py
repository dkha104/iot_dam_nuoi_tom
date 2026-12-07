import numpy as np
import evaluate_v3_fresh as old
import guarded_v3_core as g

def inputs(raw):
    x,last,_=g.inputs(raw,-1e6)
    d=np.diff(raw[:,-4:],axis=1)
    gate=((raw[:,-1]-raw[:,-16]>=.15)|((d.sum(axis=1)>=.12)&(d.min(axis=1)>.015))).astype(np.float32)
    x[:,:,g.GATED_COLS]*=gate[:,None,None]
    return x,last,gate

def generate(seed,n,heldout=False):
    old.SEED=seed;old.N=n
    x,full,meta=old.generate()
    if heldout:
        rng=np.random.default_rng(seed+1);t=np.arange(-60,61)
        xx=[];yy=[];mm=[]
        for family in ['heldout_exponential','heldout_turnaround']:
            for i in range(n):
                age=rng.uniform(3,25);tau=rng.uniform(14,45)
                elapsed=np.maximum(t+age,0)
                curve=rng.uniform(1.2,4)*(1-np.exp(-elapsed/tau))
                if family=='heldout_turnaround':
                    turn=rng.uniform(-4,14)
                    curve*=np.exp(-np.maximum(t-turn,0)/rng.uniform(8,35))
                truth=rng.uniform(22,32)+curve+.04*np.sin(t/17)
                obs=truth+rng.normal(0,.018,len(t))
                xx.append(obs[:61]);yy.append(truth)
                mm.append({'case_id':f'{family}-{i:04d}','family':family})
        import pandas as pd
        x=np.concatenate([x,np.array(xx,dtype=np.float32)])
        full=np.concatenate([full,np.array(yy,dtype=np.float32)])
        meta=pd.concat([meta,pd.DataFrame(mm)],ignore_index=True)
    return x,full,meta
