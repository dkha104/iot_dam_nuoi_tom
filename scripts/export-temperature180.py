"""Package the already trained paired-study winner; refuse to replace artifacts."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/'data_train/experiments/lstm_minute_lags_20261206'
OUT=ROOT/'ml/temperature_180_seed17'
sys.path.insert(0,str(EXP))
import compare_matched_lookback as study

class Combined(nn.Module):
    def __init__(self,teacher,correction):
        super().__init__();self.teacher=teacher;self.correction=correction
    def forward(self,base,last,x,gate):
        return self.correction(x,gate,self.teacher(base,last))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if (OUT/'model.pt').exists() or (OUT/'model.json').exists():raise FileExistsError('Existing package must be preserved; export to a new version directory.')
    locked=EXP/'matched_lookback_20261207/locked_before_test.json'
    options=[v for v in json.loads(locked.read_text()) if v['arm']=='L180_common']
    def rank(v):
        m=v['validation']
        return (0,m['fpr'],-m['recall']) if v['strict'] else (1,10*v['normal_excess']+max(.8-m['recall'],0)*5+m['fpr'],m['mae'])
    # Preserve the deployed seed17 baseline before ranking candidates. This
    # compatibility constraint is independent of test scores.
    deployed=json.loads((ROOT/'ml/temperature_v5/model.json').read_text())
    if deployed['model']!='temperature-v5-seed17':raise ValueError('Reassess baseline compatibility before exporting')
    selected=min([v for v in options if v['seed']==17],key=rank);seed=selected['seed']
    teacherpath=EXP/f'results_v1/models/real_only_seed{seed}/normal.pt'
    corrpath=EXP/f'matched_lookback_20261207/L180_common_seed{seed}.pt'
    assert sha(teacherpath)==selected['teacher_sha256'] and sha(corrpath)==selected['checkpoint_sha256']
    teacher=study.mc.Forecaster();teacher.load_state_dict(torch.load(teacherpath,weights_only=True))
    corr=study.Correction();corr.load_state_dict(torch.load(corrpath,weights_only=True))
    model=Combined(teacher,corr).eval();torch.set_num_threads(2)
    packaged=torch.jit.script(model)
    # Check combined export against eager inference before saving.
    raw=np.full((2,181),25,np.float32);raw[1]+=np.maximum(np.arange(-180,1)+20,0)*.05
    x,g=study.inputs(raw,'L180_common');args=(torch.tensor(study.mc.features(raw[:,-61:],[5,15])),torch.tensor(raw[:,-1]),x,g)
    with torch.no_grad():torch.testing.assert_close(packaged(*args),model(*args),rtol=0,atol=1e-6)
    OUT.mkdir(exist_ok=True)
    packaged.save(str(OUT/'model.pt'))
    meta={'model':f'temperature-180-common-seed{seed}','seed':seed,'epoch':selected['epoch'],'experimental':True,
          'strict_validation':selected['strict'],'lookback_minutes':180,'input_points':181,'horizons_minutes':[15,30,60],
          'correction_features':['relative_temperature','delta15','delta45','acceleration15'],
          'baseline':'frozen real-only 60-minute teacher from the SAME seed',
          'selection':'Preserve deployed seed17 baseline; use its L180_common epoch selected by original validation ranking. No test-based epoch selection. Diagnostic experimental integration.',
          'validation':selected['validation'],'normal_excess':selected['normal_excess'],
          'checkpoint_sha256':sha(corrpath),'teacher_sha256':sha(teacherpath),'selection_record_sha256':sha(locked),
          'artifact_sha256':sha(OUT/'model.pt')}
    with (OUT/'model.json').open('x',encoding='utf-8') as f:json.dump(meta,f,indent=2,ensure_ascii=False)
    print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
