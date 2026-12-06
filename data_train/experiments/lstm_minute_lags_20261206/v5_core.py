import numpy as np
import pandas as pd
import v4_core as prior
g=prior.g
old=prior.old

def inputs(raw):
    x,last,_=g.inputs(raw,-1e6)
    d=np.diff(raw[:,-4:],axis=1)
    robust=np.median(raw[:,-3:],axis=1)-np.median(raw[:,-18:-15],axis=1)
    gate=((robust>=.15)|((d.sum(axis=1)>=.12)&(d.min(axis=1)>.015))).astype(np.float32)
    x[:,:,g.GATED_COLS]*=gate[:,None,None]
    return x,last,gate

def generate(seed,n,heldout=False):
    x,full,meta=prior.generate(seed,n,True)
    rng=np.random.default_rng(seed+991);t=np.arange(-60,61,dtype=float)
    xx=[];yy=[];mm=[]
    families=['threshold_saturation','threshold_linear','threshold_turnaround']
    if heldout: families+=['novel_logistic_decay']
    for family in families:
        for i in range(n):
            age=rng.uniform(5,40);elapsed=np.maximum(t+age,0)
            if family=='threshold_linear':curve=elapsed
            elif family=='threshold_saturation':curve=1-np.exp(-elapsed/rng.uniform(12,50))
            elif family=='threshold_turnaround':
                curve=(1-np.exp(-elapsed/rng.uniform(20,60)))*np.exp(-np.maximum(t-rng.uniform(18,40),0)/rng.uniform(10,40))
            else:
                curve=1/(1+np.exp(-(t+rng.uniform(0,25))/rng.uniform(6,16)))
                curve*=np.exp(-np.maximum(t-rng.uniform(-5,20),0)/rng.uniform(15,45))
            delta=curve[75]-curve[60]
            if family!='novel_logistic_decay':
                desired=rng.uniform(.32,.49) if i%2==0 else rng.uniform(.51,.68)
                curve*=desired/max(delta,1e-4)
            else:curve*=rng.uniform(1,3)
            true=rng.uniform(22,32)+curve
            obs=true+rng.normal(0,.012,len(t))
            xx.append(obs[:61]);yy.append(true);mm.append({'family':family,'case_id':f'{family}-{i:04d}'})
    return np.concatenate([x,np.array(xx,np.float32)]),np.concatenate([full,np.array(yy,np.float32)]),pd.concat([meta,pd.DataFrame(mm)],ignore_index=True)
