"""Native-minute data and causal lag features for offline experiments."""
import numpy as np
import pandas as pd
import torch
from torch import nn

LAGS=[1,2,3,5,15,30]

def minute_series(raw):
    x=raw[['created_date','water_temp']].copy()
    x['timestamp']=pd.to_datetime(x.created_date,format='%m/%d/%Y %H:%M')
    assert np.isfinite(x.water_temp).all()
    m=x.groupby('timestamp').water_temp.agg(['median','min','max','count']).asfreq('1min')
    m.index=m.index+pd.Timedelta(minutes=1)
    m.index.name='timestamp'
    m=m.rename(columns={'median':'temperature'})
    m['eligible']=m.temperature.notna()&((m['max']-m['min'])<.5)
    m['split']=np.where(m.index<=pd.Timestamp('2023-03-06 03:40'),'train',np.where(m.index<=pd.Timestamp('2023-03-14 10:45'),'validation','test'))
    return m

def windows(frame,partition):
    assert (frame.index.to_series().diff().dropna()==pd.Timedelta(minutes=1)).all()
    eligible=(frame.eligible & frame.split.eq(partition)&frame.temperature.notna()).to_numpy()
    ends=np.flatnonzero(pd.Series(eligible).rolling(121).sum().eq(121).to_numpy())-60
    ends=ends[frame.index[ends].minute%5==0]
    xi=ends[:,None]+np.arange(-60,1);yi=ends[:,None]+np.array([15,30,60]);fi=ends[:,None]+np.arange(-60,61)
    values=frame.temperature.to_numpy(dtype=np.float32);times=frame.index.strftime('%Y-%m-%dT%H:%M:%S').to_numpy(dtype='U19')
    return {'X_raw':values[xi],'y_raw':values[yi],'full':values[fi],
      'input_times':times[xi],'target_times':times[yi],'origin_times':times[ends]}

def features(raw,lags):
    raw=np.asarray(raw,dtype=np.float32)
    out=np.zeros((*raw.shape,8),dtype=np.float32);out[:,:,0]=raw-raw[:,-1,None]
    for lag in lags:out[:,lag:,LAGS.index(lag)+1]=raw[:,lag:]-raw[:,:-lag]
    q=min(lags)
    out[:,2*q:,7]=(raw[:,2*q:]-raw[:,q:-q])-(raw[:,q:-q]-raw[:,:-2*q])
    return out/.5

class Forecaster(nn.Module):
    def __init__(self):
        super().__init__();self.lstm=nn.LSTM(8,32,batch_first=True);self.head=nn.Linear(32,3)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x,last):
        y,_=self.lstm(x)
        return self.head(y[:,-1,:])*.5+last[:,None]

def negative_penalty(pred_delta,target_delta):
    positive=(target_delta[:,0]>=.5).to(pred_delta.dtype)
    weights=torch.where(positive.bool(),torch.ones_like(positive),torch.full_like(positive,3.))
    loss=nn.functional.binary_cross_entropy_with_logits((pred_delta[:,0]-.5)/.1,positive,reduction='none')
    return (loss*weights).sum()/weights.sum()

def synthetic(data,count,seed,partition,mode='ordinary',stress=False):
    rng=np.random.default_rng(seed);choices=rng.choice(len(data['full']),count,replace=False)
    fulls=[];meta=[]
    for j,ix in enumerate(choices):
        r=np.random.default_rng(seed+100000+j);base=data['full'][ix].astype(float)
        rate=float(r.choice([.35,.75,.9] if stress else [.25,.5,1.]))
        rise=int(r.choice([35,50,65] if stress else [30,45,60]))
        hold=int(r.choice([5,20,35] if stress else [10,15,25]));tau=int(r.choice([35,55,85] if stress else [30,45,75]))
        exponent=float(r.choice([1.3,2.1] if stress else [1.5,2.]));age=int(r.integers(10,31))
        kind=['rise_hold','accelerating_hold','rise_recover'][j%3];profile=kind
        hard=(mode=='hard') or (mode=='enhanced' and j%5>=3)
        if hard:
            profile=['plateau','recovering','slow_rise','transient_spike'][j%4]
            if profile=='plateau':kind='rise_hold';age=rise+hold+int(r.integers(0,16))
            elif profile=='recovering':kind='rise_recover';age=rise+hold+int(r.integers(5,21))
            elif profile=='slow_rise':kind='rise_hold';rate=float(r.choice([.04,.09,.14] if stress else [.03,.08,.12]));rise=int(r.choice([80,110] if stress else [90,120]));age=int(r.integers(5,46))
        onset=60-age;elapsed=np.maximum(np.arange(121)-onset,0.)
        fraction=np.clip(elapsed/rise,0,1);amplitude=rate*rise/15
        offset=amplitude*(fraction**exponent if kind=='accelerating_hold' else fraction)
        if kind=='rise_recover':offset=np.where(elapsed>rise+hold,amplitude*np.exp(-np.maximum(elapsed-rise-hold,0)/tau),offset)
        if profile=='transient_spike':
            width=float(r.choice([.45,.9] if stress else [.35,.75]));amp=float(r.uniform(.5,1.5));center=int(r.choice([59,60]))
            offset=amp*np.exp(-.5*((np.arange(121)-center)/width)**2)
        noise_std=.015 if stress else .01
        noise=r.normal(0,noise_std,121)*(np.arange(121)>=max(0,onset))
        full=(base+offset+noise).astype(np.float32);fulls.append(full)
        meta.append({'case_id':f'{partition}-{mode}-{j:04d}','source_type':'synthetic','base_partition':partition,
          'base_window_index':int(ix),'base_origin':str(data['origin_times'][ix]),'profile':profile,'curve_kind':kind,
          'rate_C_per15min':rate,'rise_minutes':rise,'age_at_origin_minutes':age,'onset_index':onset,'hold_minutes':hold,
          'tau_minutes':tau,'exponent':exponent,'hard_example':bool(hard),'noise_std':noise_std,'generator_seed':seed,
          'spike_width':width if profile=='transient_spike' else None,'spike_amplitude':amp if profile=='transient_spike' else None,
          'spike_center':center if profile=='transient_spike' else None})
    full=np.asarray(fulls,dtype=np.float32)
    out={'full':full,'X_raw':full[:,:61],'y_raw':full[:,[75,90,120]],'base_full':data['full'][choices],
      'origin_times':data['origin_times'][choices],'case_ids':np.array([x['case_id'] for x in meta])}
    for k in ['input_times','target_times']:
        if k in data:out[k]=data[k][choices]
    return out,meta

def metric(data,pred):
    err=pred.astype(float)-data['y_raw'];last=data['X_raw'][:,-1]
    actual=data['y_raw'][:,0]-last>=.5;forecast=pred[:,0]-last>=.5
    tp=int((actual&forecast).sum());fp=int((~actual&forecast).sum());fn=int((actual&~forecast).sum());tn=int((~actual&~forecast).sum())
    result={'n':len(pred),'mae':float(abs(err).mean()),'rmse':float(np.sqrt((err**2).mean())),'tp':tp,'fp':fp,'fn':fn,'tn':tn,
      'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,
      'fpr':fp/(fp+tn) if fp+tn else None,'f2':5*tp/(5*tp+4*fn+fp) if 5*tp+4*fn+fp else 0.}
    for j,h in enumerate([15,30,60]):result[f'mae_{h}']=float(abs(err[:,j]).mean())
    return result

def gate(maes,refs,real_fpr,reference_fpr,core_recall,core_fpr,hard_fpr):
    return bool(np.all(np.asarray(maes)<=np.asarray(refs)+1e-12) and real_fpr<=reference_fpr+1e-12 and core_recall>=.8 and core_fpr<=.1 and hard_fpr<=.1)
