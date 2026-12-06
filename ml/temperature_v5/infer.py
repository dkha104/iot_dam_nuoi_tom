"""Local frozen inference. No database, network, training or hardware access."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch

def features(raw):
    raw=np.asarray(raw,np.float32).reshape(1,61)
    x=np.zeros((1,61,11),np.float32)
    x[:,:,0]=(raw-raw[:,-1,None])/.5
    for col,lag in enumerate([1,2,3,5,15,30],1):x[:,lag:,col]=(raw[:,lag:]-raw[:,:-lag])/.5
    for lag,col in [(5,7),(15,10)]:x[:,2*lag:,col]=((raw[:,2*lag:]-raw[:,lag:-lag])-(raw[:,lag:-lag]-raw[:,:-2*lag]))/.5
    for lag,col in [(45,8),(60,9)]:x[:,lag:,col]=(raw[:,lag:]-raw[:,:-lag])/.5
    diff=np.diff(raw[:,-4:],axis=1)
    gate=((raw[:,-1]-raw[:,-16]>=.15)|((diff.sum(axis=1)>=.12)&(diff.min(axis=1)>.015))).astype(np.float32)
    x[:,:,[1,2,3,6,8,9,10]]*=gate[:,None,None]
    return x,raw[:,-1],gate

def main():
    payload=json.loads(sys.stdin.read(32768));values=payload['values']
    if len(values)!=61 or any(type(v) not in (float,int) or not np.isfinite(v) or not -10<=v<=80 for v in values):raise ValueError('Invalid minute temperatures')
    root=Path(__file__).resolve().parent
    meta=json.loads((root/'model.json').read_text())
    if hashlib.sha256((root/'model.pt').read_bytes()).hexdigest()!=meta['artifact_sha256']:raise ValueError('Model integrity failure')
    torch.set_num_threads(2)
    model=torch.jit.load(str(root/'model.pt'),map_location='cpu');model.eval()
    with torch.no_grad():p=model(*[torch.tensor(v) for v in features(values)]).numpy()[0]
    if not np.isfinite(p).all():raise ValueError('Nonfinite prediction')
    print(json.dumps({'values':p.tolist(),'model':meta['model'],'experimental':True}))

if __name__=='__main__':main()
