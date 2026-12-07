"""Frozen pH LSTM inference. No database, network, training or hardware access."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, num_layers=1, batch_first=True)
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1, :]) + x[:, -1, :]


def load_model():
    root = Path(__file__).resolve().parent
    meta = json.loads((root / 'model.json').read_text(encoding='utf-8'))
    weights = root / 'weights.pt'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta['artifact_sha256']:
        raise ValueError('pH checkpoint integrity failure')
    torch.set_num_threads(2)
    model = Forecaster()
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()
    return model, meta


def predict(model, meta, values):
    raw = np.asarray(values, dtype=np.float64).reshape(-1, 36, 1)
    scaler = meta['scaler']
    x = ((raw - scaler['mean']) / scaler['std']).astype(np.float32)
    with torch.no_grad():
        result = model(torch.tensor(x)).numpy() * scaler['std'] + scaler['mean']
    if not np.isfinite(result).all():
        raise ValueError('Invalid pH prediction')
    return result


def main():
    values = json.loads(sys.stdin.read(32768))['values']
    if not isinstance(values, list) or len(values) != 36 or any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= 14 for v in values):
        raise ValueError('Expected 36 finite five-minute pH values')
    model, meta = load_model()
    print(json.dumps({'model': meta['model'], 'values': predict(model, meta, values)[0].tolist()}))


if __name__ == '__main__':
    main()
