"""One LSTM with frozen normal dynamics and observed-rise-gated correction."""
import copy
import numpy as np
import torch
from torch import nn
import minute_core as c

def inputs(raw,threshold):
    gate=(raw[:,-1]-raw[:,-16]>=threshold).astype(np.float32)
    x=c.features(raw,[1,2,3,5,15,30])
    x[:,:,7]=c.features(raw,[5,15])[:,:,7]
    x[:,:,[1,2,3,6]]*=gate[:,None,None]
    return x,raw[:,-1],gate

class Guarded(nn.Module):
    def __init__(self,teacher,threshold):
        super().__init__();self.threshold=threshold
        self.lstm=copy.deepcopy(teacher.lstm);self.head=copy.deepcopy(teacher.head)
        for p in self.parameters():p.requires_grad_(False)
        self.correction=nn.Linear(32,3)
        nn.init.zeros_(self.correction.weight);nn.init.zeros_(self.correction.bias)
        with torch.no_grad():self.lstm.weight_ih_l0[:,[1,2,3,6]]=0
        mask=torch.zeros_like(self.lstm.weight_ih_l0);mask[:,[1,2,3,6]]=1
        self.register_buffer('input_gradient_mask',mask)
        self.lstm.weight_ih_l0.requires_grad_(True)
        self.lstm.weight_ih_l0.register_hook(lambda grad:grad*self.input_gradient_mask)
    def forward(self,x,last,gate):
        output,_=self.lstm(x);h=output[:,-1,:]
        return last[:,None]+.5*(self.head(h)+gate[:,None]*self.correction(h))
