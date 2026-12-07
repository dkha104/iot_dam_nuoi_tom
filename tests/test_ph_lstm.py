"""Verify deployed pH checkpoint against the saved experiment, without training."""
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ph_infer', ROOT / 'ml/ph_lstm/infer.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model, meta = module.load_model()
data = np.load(ROOT / 'data_train/prepared/aquaponic_20261206_01/dataset_v1/ph/test_lookback_180min.npz', allow_pickle=False)
with torch.no_grad():
    result = model(torch.tensor(data['X'])).numpy() * meta['scaler']['std'] + meta['scaler']['mean']
with (ROOT / 'data_train/experiments/lstm_20261206_01/results_v2/predictions.csv').open() as f:
    saved = [r for r in csv.DictReader(f) if r['metric']=='ph' and r['variant']=='real' and r['seed']=='17' and r['domain']=='real_test']
for i, horizon in enumerate([15, 30, 60]):
    rows = [r for r in saved if int(r['horizon_minutes']) == horizon]
    assert [r['origin_time'] for r in rows] == data['origin_times'].tolist()
    np.testing.assert_allclose(result[:, i], [float(r['predicted']) for r in rows], atol=1e-6, rtol=0)
# Verify raw input normalization independently of the NPZ forward pass.
raw = data['X'].astype(np.float64) * meta['scaler']['std'] + meta['scaler']['mean']
np.testing.assert_allclose(module.predict(model, meta, raw), result, atol=1e-6, rtol=0)
print(json.dumps({'saved_forecasts_verified': result.size, 'windows': len(result), 'max_tolerance': 1e-6, 'model': meta['model']}))
