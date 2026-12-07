"""Frozen 180-minute common-feature inference; no DB, network or hardware access."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch


def features(values):
    raw=np.asarray(values,dtype=np.float32).reshape(-1,181)
    short=raw[:,-61:]
    base=np.zeros((*short.shape,8),dtype=np.float32)
    base[:,:,0]=short-short[:,-1,None]
    for lag,col in [(5,4),(15,5)]:base[:,lag:,col]=short[:,lag:]-short[:,:-lag]
    base[:,10:,7]=(short[:,10:]-short[:,5:-5])-(short[:,5:-5]-short[:,:-10])
    x=np.zeros((*raw.shape,7),dtype=np.float32)
    x[:,:,0]=raw-raw[:,-1,None]
    for lag,col in [(15,1),(45,2)]:x[:,lag:,col]=raw[:,lag:]-raw[:,:-lag]
    x[:,30:,5]=raw[:,30:]-2*raw[:,15:-15]+raw[:,:-30]
    steps=np.diff(raw[:,-4:],axis=1)
    gate=((np.median(raw[:,-3:],axis=1)-np.median(raw[:,-18:-15],axis=1)>=.15)|((steps.sum(1)>=.12)&(steps.min(1)>.015))).astype(np.float32)
    return base/.5,raw[:,-1],x/.5,gate


def main():
    payload=json.loads(sys.stdin.read(32768));values=payload['values']
    if not isinstance(values,list) or len(values)!=181 or any(type(v) not in (float,int) or not np.isfinite(v) or not -10<=v<=80 for v in values):
        raise ValueError('Expected 181 finite minute temperatures')
    root=Path(__file__).resolve().parent
    meta=json.loads((root/'model.json').read_text(encoding='utf-8'))
    if hashlib.sha256((root/'model.pt').read_bytes()).hexdigest()!=meta['artifact_sha256']:
        raise ValueError('Model integrity failure')
    torch.set_num_threads(2)
    model=torch.jit.load(str(root/'model.pt'),map_location='cpu');model.eval()
    with torch.no_grad():p=model(*[torch.tensor(v) for v in features(values)]).numpy()[0]
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Invalid prediction')
    print(json.dumps({'values':p.tolist(),'model':meta['model'],'experimental':True,'lookbackMinutes':180}))


if __name__=='__main__':main()
