import numpy as np
import torch
from torch import nn
import v6_core as prior
v5=prior.v5
features=prior.features
metrics=prior.metrics
THRESHOLDS=prior.THRESHOLDS
GROUPS={'slope':list(range(4)),'curvature':list(range(4,9)),
        'residual_noise':list(range(9,13)),'peak_turn':list(range(13,19)),
        'persistence':[19,20,23,24],'sensor_quality':[21,22,25,26]}
ARMS=['none','all']+['add_'+g for g in GROUPS]+['drop_'+g for g in GROUPS]

class Alarm(nn.Module):
    def __init__(self,arm,feature_dim):
        super().__init__();assert feature_dim==27
        if arm=='none':cols=[]
        elif arm=='all':cols=list(range(27))
        elif arm.startswith('add_'):cols=GROUPS[arm[4:]]
        else:cols=[i for i in range(27) if i not in GROUPS[arm[5:]]]
        mask=torch.zeros(27);mask[cols]=1
        self.register_buffer('mask',mask)
        self.head=nn.Sequential(nn.Linear(91,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,seq,hidden,feat):
        return self.head(torch.cat([hidden,feat*self.mask],dim=1)).squeeze(1)

def choose(y,p,family):
    selected=family!='unobservable_future_onset'
    a=p[:,None]>=THRESHOLDS[None,:];rec=[];fp=[]
    for f in np.unique(family[selected]):
        pos=(family==f)&y;neg=(family==f)&~y
        if pos.any():rec.append(a[pos].mean(axis=0))
        if neg.any():fp.append(a[neg].mean(axis=0))
    macro_rec=np.mean(rec,axis=0);macro_fp=np.mean(fp,axis=0)
    pooled=a[selected&y].mean(axis=0)
    real_fp=a[family=='real_normal'].mean(axis=0);day_fp=a[family=='natural_diurnal'].mean(axis=0)
    brier=float(np.mean((p[selected]-y[selected])**2))
    strict=(pooled>=.8)&(macro_fp<=.1)&(real_fp==0)&(day_fp<=.005)
    diagnostic=5*np.maximum(.8-pooled,0)+2*macro_fp+5*real_fp+2*day_fp+.2*(1-macro_rec)+.1*brier
    value=np.where(strict,macro_fp-.001*pooled,diagnostic)
    candidates=np.flatnonzero(strict) if strict.any() else np.arange(len(THRESHOLDS))
    i=candidates[np.argmin(value[candidates])]
    return dict(threshold=float(THRESHOLDS[i]),strict=bool(strict[i]),value=float(value[i]),pooled_recall=float(pooled[i]),
                macro_recall=float(macro_rec[i]),macro_fpr=float(macro_fp[i]),real_fpr=float(real_fp[i]),diurnal_fpr=float(day_fp[i]),brier=brier)

def generate(seed,n,test=False):
    d=prior.generate(seed,n,test)
    if test:
        rng=np.random.default_rng(seed+611);t=np.arange(-60,61,dtype=float);xx=[];yy=[]
        for i in range(n):
            elapsed=np.maximum(t+rng.uniform(3,35),0)
            f=np.clip(elapsed/rng.uniform(25,70),0,1)
            curve=rng.uniform(.8,3.5)*(.5-.5*np.cos(np.pi*f))
            if i%2:curve*=np.exp(-np.maximum(t-rng.uniform(-4,24),0)/rng.uniform(15,40))
            true=rng.uniform(22,32)+curve
            obs=true+rng.normal(0,rng.uniform(.005,.025),121)
            xx.append(obs[:61]);yy.append(true)
        d['X']=np.concatenate([d['X'],np.array(xx,np.float32)])
        d['latent']=np.concatenate([d['latent'],np.array(yy,np.float32)])
        d['family']=np.r_[d['family'],np.repeat('novel_cosine_plateau',n)]
        d['y']=d['latent'][:,75]-d['latent'][:,60]>=.5
    return d
