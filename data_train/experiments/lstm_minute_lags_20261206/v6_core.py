import numpy as np
import torch
from torch import nn
import v5_core as v5

ARMS=['head','features','uni','bi']
THRESHOLDS=np.r_[np.arange(.1,.951,.025),.99]

def features(raw):
    x=np.asarray(raw,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=61 or not np.isfinite(x).all():raise ValueError('61 finite observed minutes required')
    slopes=[];curves=[];noise=[]
    for n in [3,5,15,30]:
        t=np.arange(n+1,dtype=float);t-=t.mean()
        z=x[:,-n-1:];center=z-z.mean(axis=1,keepdims=True)
        slopes.append(center@t/(t@t))
        coeff=center@np.linalg.pinv(np.stack([t*t,t,np.ones_like(t)],axis=1)).T
        curves.append(coeff[:,0])
        residual=center-slopes[-1][:,None]*t
        noise.append(np.median(np.abs(residual-np.median(residual,axis=1,keepdims=True)),axis=1))
    t=np.arange(6,dtype=float)-2.5
    previous=x[:,-11:-5]@t/(t@t)
    out=slopes+curves+[slopes[1]-previous]+noise
    for n in [15,30]:
        z=x[:,-n-1:];idx=np.argmax(z,axis=1)
        out.extend([z.max(axis=1)-x[:,-1],(n-idx)/n,z.max(axis=1)-z.min(axis=1)])
    for n in [3,15]:
        d=np.diff(x[:,-n-1:],axis=1)
        out.extend([(d>.005).mean(axis=1),(d<-.005).mean(axis=1),np.abs(d).max(axis=1),(np.abs(d)<1e-5).mean(axis=1)])
    return np.stack(out,axis=1).astype(np.float32)

class Alarm(nn.Module):
    def __init__(self,arm,feature_dim):
        super().__init__();self.arm=arm
        if arm in ['uni','bi']:
            self.encoder=nn.LSTM(11,32 if arm=='uni' else 20,batch_first=True,bidirectional=arm=='bi')
            width=(32 if arm=='uni' else 40)+feature_dim
        else:width=64+(feature_dim if arm=='features' else 0)
        self.head=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,seq,hidden,feat):
        if self.arm in ['uni','bi']:
            _,(h,_)=self.encoder(seq)
            hidden=h[-1] if self.arm=='uni' else torch.cat([h[-2],h[-1]],dim=1)
        z=hidden if self.arm=='head' else torch.cat([hidden,feat],dim=1)
        return self.head(z).squeeze(1)

def metrics(y,p,threshold):
    y=np.asarray(y,bool);a=np.asarray(p)>=threshold
    tp=int((y&a).sum());fn=int((y&~a).sum());fp=int((~y&a).sum());tn=int((~y&~a).sum())
    return dict(n=len(y),tp=tp,fn=fn,fp=fp,tn=tn,recall=tp/(tp+fn) if tp+fn else None,
                fpr=fp/(fp+tn) if fp+tn else None,precision=tp/(tp+fp) if tp+fp else None,
                brier=float(np.mean((p-y)**2)))

def choose(y,p,family):
    selected=family!='unobservable_future_onset'
    families=np.unique(family[selected]);alarm=p[:,None]>=THRESHOLDS[None,:]
    rec=[];fp=[]
    for f in families:
        pos=(family==f)&y;neg=(family==f)&~y
        if pos.sum():rec.append(alarm[pos].mean(axis=0))
        if neg.sum():fp.append(alarm[neg].mean(axis=0))
    macro_rec=np.mean(rec,axis=0);macro_fp=np.mean(fp,axis=0)
    pooled=alarm[selected&y].mean(axis=0)
    real_fp=alarm[family=='real_normal'].mean(axis=0)
    day_fp=alarm[family=='natural_diurnal'].mean(axis=0)
    brier=np.mean((p[selected]-y[selected])**2)
    strict=(pooled>=.8)&(macro_fp<=.1)&(real_fp==0)&(day_fp<=.005)
    value=1-macro_rec+2*macro_fp+5*real_fp+.5*brier
    indices=np.flatnonzero(strict) if strict.any() else np.arange(len(THRESHOLDS))
    i=indices[np.argmin(value[indices])]
    return {'threshold':float(THRESHOLDS[i]),'strict':bool(strict[i]),'value':float(value[i]),
            'pooled_recall':float(pooled[i]),'macro_recall':float(macro_rec[i]),'macro_fpr':float(macro_fp[i]),
            'real_fpr':float(real_fp[i]),'diurnal_fpr':float(day_fp[i]),'brier':float(brier)}

def generate(seed,n,test=False):
    x,full,meta=v5.generate(seed,n,heldout=test)
    families=meta.family.to_numpy(str)
    if test:
        rng=np.random.default_rng(seed+999);t=np.arange(-60,61,dtype=float);xx=[];yy=[]
        for i in range(n):
            elapsed=np.maximum(t+rng.uniform(5,35),0)
            curve=rng.uniform(1,3.5)*(1-np.exp(-(elapsed/rng.uniform(15,45))**rng.uniform(1.2,2.4)))
            if i%2:curve*=np.exp(-np.maximum(t-rng.uniform(-5,25),0)/rng.uniform(12,35))
            true=rng.uniform(22,32)+curve
            obs=true+rng.normal(0,rng.uniform(.005,.025),121)
            xx.append(obs[:61]);yy.append(true)
        x=np.concatenate([x,np.array(xx,np.float32)]);full=np.concatenate([full,np.array(yy,np.float32)])
        families=np.r_[families,np.repeat('novel_stretched_exponential',n)]
    return {'X':x,'latent':full,'family':families,'y':full[:,75]-full[:,60]>=.5}
