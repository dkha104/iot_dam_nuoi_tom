// Kiểm thử các file để cài web lên màn hình chính điện thoại (chỉ chạy demo).
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';

test('manifest và icon app được phục vụ đúng loại file', async () => {
  const port = 3192; // cổng riêng: trước đây trùng 3197 với app.test.js nên lỗi khi hai bài chạy song song
  const env = {...process.env, APP_MODE: 'demo', HOST: '127.0.0.1', APP_PIN: '', PIN_ON_LOCALHOST: ''};
  const child = spawn(process.execPath, ['src/server.js', '--port', String(port)], {env, stdio: ['ignore', 'pipe', 'pipe']});
  try {
    // Chờ server in dòng "http://localhost:<port>"
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Startup timeout')), 10000);
      child.stdout.on('data', b => { if (String(b).includes(`http://localhost:${port}`)) { clearTimeout(timer); resolve(); } });
      child.on('exit', code => { clearTimeout(timer); reject(Error('exit ' + code)); });
    });
    const base = `http://127.0.0.1:${port}`;
    // Manifest là JSON hợp lệ, có icon 192/512 và icon maskable.
    const r = await fetch(base + '/manifest.webmanifest');
    assert.equal(r.status, 200);
    assert.match(r.headers.get('content-type'), /application\/manifest\+json/);
    const m = await r.json();
    assert.equal(m.display, 'standalone');
    assert.equal(m.start_url, '/');
    assert.ok(m.icons.some(i => i.sizes === '512x512' && i.purpose === 'maskable'));
    // Mọi icon khai báo trong manifest và icon của iPhone đều tải được dưới dạng PNG.
    for (const src of [...m.icons.map(i => i.src), '/apple-touch-icon.png']) {
      const img = await fetch(base + src);
      assert.equal(img.status, 200, src);
      assert.equal(img.headers.get('content-type'), 'image/png', src);
      const head = Buffer.from(await img.arrayBuffer()).subarray(0, 4);
      assert.deepEqual([...head], [0x89, 0x50, 0x4e, 0x47], src); // chữ ký PNG
    }
    // index.html có khai báo manifest và apple-touch-icon.
    const html = await (await fetch(base + '/')).text();
    assert.match(html, /rel="manifest"/);
    assert.match(html, /rel="apple-touch-icon"/);
    // Service Worker và module lstm.js được phục vụ đúng loại JS.
    const sw = await fetch(base + '/sw.js');
    assert.equal(sw.status, 200);
    assert.match(sw.headers.get('content-type'), /text\/javascript/);
    assert.match(await sw.text(), /\/api\//);
    const lstm = await fetch(base + '/lstm.js');
    assert.equal(lstm.status, 200);
    assert.match(lstm.headers.get('content-type'), /text\/javascript/);
  } finally {
    child.kill();
  }
});
