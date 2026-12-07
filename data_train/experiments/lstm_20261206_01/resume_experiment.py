"""Reuse verified real-only checkpoints; continue augmentation in a fresh output.
The original run and all artifacts are retained. No test data enters selection.
"""
from pathlib import Path
import json
import shutil
import numpy as np
import torch
import run_experiment_v2 as e

ROOT = Path(__file__).resolve().parent
OLD = ROOT/'results_v1'
NEW = ROOT/'results_v2'
DATA = ROOT.parents[1]/'prepared/aquaponic_20261206_01/dataset_v1'
original_train = e.train_model
reused = []

def resume_train(x, y, val, scaler, seed, epoch_samples, folder, label, progress):
    source = OLD/'models'/folder.name
    if '_real_' not in label:
        return original_train(x,y,val,scaler,seed,epoch_samples,folder,label,progress)
    info = json.loads((source/'model_info.json').read_text())
    assert info['label']==label and info['seed']==seed
    assert info['scaler']==scaler and info['lookback_points']==x.shape[1]
    assert info['examples_per_epoch']==epoch_samples and info['train_pool_samples']==len(x)
    model=e.Forecaster()
    model.load_state_dict(torch.load(source/'weights.pt',map_location='cpu',weights_only=True))
    score=e.errors(val['y_raw'],e.predict(model,val['X'])*scaler['std']+scaler['mean'])['mean_mae']
    assert abs(score-info['validation_mae']) < 1e-7
    folder.mkdir(parents=True,exist_ok=False)
    for filename in ['weights.pt','model_info.json','history.csv']:
        with (folder/filename).open('xb') as dest, (source/filename).open('rb') as src:
            shutil.copyfileobj(src,dest)
    reused.append({'model':folder.name,'original_sha256':e.sha(source/'weights.pt'),'validation_mae_recomputed':score})
    progress(f'REUSED verified checkpoint {folder.name} validation_MAE={score:.6f}')
    return model,info

if __name__=='__main__':
    prior=json.loads((OLD/'protocol_locked_before_training.json').read_text())
    assert all(prior[k]==v for k,v in e.CONFIG.items())
    assert prior['prepared_manifest_sha256']==e.sha(DATA/'artifact_manifest.json')
    e.train_model=resume_train
    e.run(DATA,NEW)
    e.save_json(NEW/'resume_provenance.json',{
        'reason':'Original run stopped at pd.Timestamp(numpy.str_) before synthesis; fixed with str conversion.',
        'original_outputs_preserved':True,'original_runner_sha256':e.sha(ROOT/'run_experiment.py'),
        'fixed_runner_sha256':e.sha(ROOT/'run_experiment_v2.py'),
        'resume_script_sha256':e.sha(__file__),'reused_real_checkpoints':reused,
        'new_training_runs':6,'original_training_runs':18,
        'protocol_unchanged':True,'no_test_driven_changes':True})
