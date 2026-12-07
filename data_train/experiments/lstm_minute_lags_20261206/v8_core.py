import numpy as np
import torch
from torch import nn
import v7_core as prior
v5=prior.v5
features=prior.features
metrics=prior.metrics
choose=prior.choose
THRESHOLDS=prior.THRESHOLDS
LAG_SETS={'full':[1,2,3,5,15,30],'lag3_15_30':[3,15,30],
          'lag1_5_15_30':[1,5,15,30],'lag5_15_30':[5,15,30],'lag3_15':[3,15]}
ARMS=[group+'_'+mode for group in LAG_SETS for mode in ['plain','combo']]

class Alarm(nn.Module):
    def __init__(self,arm,feature_dim):
        super().__init__();assert feature_dim==27
        group,mode=arm.rsplit('_',1)
        cols=[0,7,8,9,10]+[[1,2,3,5,15,30].index(lag)+1 for lag in LAG_SETS[group]]
        mask=torch.zeros(11);mask[cols]=1
        self.register_buffer('seq_mask',mask)
        self.register_buffer('extra_mask',torch.tensor(float(mode=='combo')))
        self.encoder=nn.LSTM(11,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(41,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,seq,hidden,feat):
        _,(h,_)=self.encoder(seq*self.seq_mask)
        return self.head(torch.cat([h[-1],feat[:,4:13]*self.extra_mask],dim=1)).squeeze(1)

def generate(seed,n,test=False):
    d=prior.generate(seed,n,test)
    if test:
        rng=np.random.default_rng(seed+414);t=np.arange(-60,61,dtype=float);xx=[];yy=[]
        for i in range(n):
            center=rng.uniform(-10,30);width=rng.uniform(10,40)
            true=rng.uniform(22,32)+rng.uniform(.8,3.5)*np.exp(-.5*((t-center)/width)**2)
            obs=true+rng.normal(0,rng.uniform(.005,.025),121)
            xx.append(obs[:61]);yy.append(true)
        d['X']=np.concatenate([d['X'],np.array(xx,np.float32)])
        d['latent']=np.concatenate([d['latent'],np.array(yy,np.float32)])
        d['family']=np.r_[d['family'],np.repeat('novel_gaussian_heat_pulse',n)]
        d['y']=d['latent'][:,75]-d['latent'][:,60]>=.5
    return d
