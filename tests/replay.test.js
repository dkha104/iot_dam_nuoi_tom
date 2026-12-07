// Kiểm thử chế độ phát lại dữ liệu thật (src/replay.js và route /api/replay/temp).
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {loadModel} from '../src/lstm.js';
import {buildReplay} from '../src/replay.js';

const model = loadModel();

test('phát lại: LSTM tốt hơn "giữ nguyên" ở mọi thời hạn trên các đoạn test', () => {
  const D = buildReplay(model);
  assert.equal(D.status, 'ready');
  assert.equal(D.segments.length, 3);
  for (const s of D.segments) {
    const e = [0, 0, 0], g = [0, 0, 0], n = [0, 0, 0];
    for (const st of s.steps) st.forecast.forEach((f, j) => {
      if (f.actual === null) return;
      e[j] += Math.abs(f.value - f.actual); g[j] += Math.abs(s.values[st.t] - f.actual); n[j]++;
    });
    for (let j = 0; j < 3; j++) { assert.ok(n[j] > 50); assert.ok(e[j] / n[j] < g[j] / n[j], `đoạn ${s.id} thời hạn ${j}`); }
    // Giá trị thật của mốc cuối đoạn chưa biết thì phải để trống, không được bịa.
    assert.equal(s.steps.at(-1).forecast[2].actual, null);
  }
});

test('phát lại: không có mô hình thì báo no_model, không văng lỗi', () => {
  assert.equal(buildReplay(null).status, 'no_model');
});

test('route /api/replay/temp trả dữ liệu phát lại', async () => {
  const port = 3191; // cổng riêng, không trùng các bài test khác
  const env = {...process.env, APP_MODE: 'demo', HOST: '127.0.0.1', APP_PIN: '', PIN_ON_LOCALHOST: ''};
  const child = spawn(process.execPath, ['src/server.js', '--port', String(port)], {env, stdio: ['ignore', 'pipe', 'pipe']});
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Startup timeout')), 10000);
      child.stdout.on('data', b => { if (String(b).includes(`http://localhost:${port}`)) { clearTimeout(timer); resolve(); } });
      child.on('exit', code => { clearTimeout(timer); reject(Error('exit ' + code)); });
    });
    const base = `http://127.0.0.1:${port}`;
    const D = await (await fetch(base + '/api/replay/temp')).json();
    assert.equal(D.status, 'ready');
    assert.deepEqual(D.horizons, [15, 30, 60]);
    const page = await fetch(base + '/phat-lai.html');
    assert.equal(page.status, 200);
    assert.match(page.headers.get('content-type'), /text\/html/);
    assert.equal((await fetch(base + '/phat-lai.js')).status, 200);
  } finally { child.kill(); }
});
