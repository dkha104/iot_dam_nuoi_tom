"""Forecast-origin causal features and a single LSTM numerical forecaster."""
import numpy as np
import torch
from torch import nn

def features(raw):
    a=np.asarray(raw,dtype=np.float32)[:,:,0]
    d5=np.zeros_like(a);d5[:,1:]=a[:,1:]-a[:,:-1]
    d15=np.zeros_like(a);d15[:,3:]=a[:,3:]-a[:,:-3]
    acc=np.zeros_like(a);acc[:,2:]=d5[:,2:]-d5[:,1:-1]
    return (np.stack([a-a[:,-1,None],d5,d15,acc],axis=-1)/.5).astype(np.float32)

class RelativeLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(4,32,batch_first=True)
        self.head=nn.Linear(32,3)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
    def forward(self,x):
        output,_=self.lstm(x)
        return self.head(output[:,-1,:])

def absolute_forecast(delta_scaled,last):
    return delta_scaled*.5+last[:,None]

def event_penalty(predicted_delta,target_delta):
    return nn.functional.binary_cross_entropy_with_logits((predicted_delta[:,0]-.5)/.1,
            (target_delta[:,0]>=.5).to(predicted_delta.dtype),pos_weight=predicted_delta.new_tensor(2.))

def f2(counts):
    tp,fp,fn=counts['tp'],counts['fp'],counts['fn']
    return float(5*tp/(5*tp+4*fn+fp)) if 5*tp+4*fn+fp else 0.

def strict_gate(maes,refs,real_fpr,reference_fpr,synthetic_fpr):
    return bool(np.all(np.asarray(maes)<=np.asarray(refs)+1e-12) and real_fpr<=reference_fpr+1e-12 and synthetic_fpr<=.10+1e-12)

def strict_rank(event_f2,synthetic_mae,normal_mae):
    return (-float(event_f2),float(synthetic_mae),float(normal_mae))
