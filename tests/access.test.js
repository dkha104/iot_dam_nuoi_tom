// Kiểm thử mã PIN và chế độ mở cho Wi-Fi (chỉ chạy demo, không kết nối mạch thật).
import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';

// Khởi động server demo với biến môi trường riêng, chờ dòng "http://localhost:<port>".
function start(port, extraEnv) {
  const env = {...process.env, APP_MODE: 'demo', HOST: '127.0.0.1', APP_PIN: '', PIN_ON_LOCALHOST: '', ...extraEnv};
  const child = spawn(process.execPath, ['src/server.js', '--port', String(port)], {env, stdio: ['ignore', 'pipe', 'pipe']});
  let err = '';
  child.stderr.on('data', b => { err += b; });
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('Startup timeout')), 10000);
    child.stdout.on('data', b => { if (String(b).includes(`http://localhost:${port}`)) { clearTimeout(timer); resolve(); } });
    child.on('exit', code => { clearTimeout(timer); reject(Object.assign(Error('exit ' + code), {stderr: err, code})); });
  });
  return {child, ready};
}

test('mở LAN mà thiếu APP_PIN thì server từ chối khởi động', async () => {
  const {ready} = start(3195, {HOST: '0.0.0.0'});
  await assert.rejects(ready, e => /APP_PIN/.test(e.stderr));
});

test('APP_PIN sai định dạng thì server từ chối khởi động', async () => {
  const {ready} = start(3194, {APP_PIN: '12ab'});
  await assert.rejects(ready, e => /6 đến 12 chữ số/.test(e.stderr));
});

test('PIN: chặn API khi chưa đăng nhập, đăng nhập, khoá khi sai nhiều lần, đăng xuất', async () => {
  const {child, ready} = start(3196, {APP_PIN: '246810', PIN_ON_LOCALHOST: '1'});
  const base = 'http://127.0.0.1:3196';
  const login = (pin, extra = {}) => fetch(base + '/api/login', {method: 'POST', headers: {'Content-Type': 'application/json', ...extra}, body: JSON.stringify({pin})});
  try {
    await ready;
    // Trang tĩnh vẫn tải được, API dữ liệu thì không.
    assert.equal((await fetch(base + '/')).status, 200);
    const denied = await fetch(base + '/api/state');
    assert.equal(denied.status, 401);
    assert.equal((await denied.json()).needPin, true);
    assert.equal((await fetch(base + '/api/history?metric=temp')).status, 401);
    assert.deepEqual(await (await fetch(base + '/api/auth')).json(), {pinRequired: true, authenticated: false});
    // Đăng nhập từ trang khác nguồn bị từ chối.
    assert.equal((await login('246810', {Origin: 'https://evil.invalid'})).status, 403);
    // Sai PIN: báo số lần còn lại.
    const wrong = await login('000000');
    assert.equal(wrong.status, 401);
    assert.match((await wrong.json()).error, /Còn 4 lần/);
    // Đúng PIN: nhận cookie HttpOnly, SameSite=Strict.
    const ok = await login('246810');
    assert.equal(ok.status, 200);
    const cookie = ok.headers.get('set-cookie');
    assert.match(cookie, /HttpOnly/);
    assert.match(cookie, /SameSite=Strict/);
    const sid = cookie.split(';')[0];
    const state = await fetch(base + '/api/state', {headers: {Cookie: sid}});
    assert.equal(state.status, 200);
    const s = await state.json();
    assert.equal(s.auth.pin, true);
    // Lệnh điều khiển (demo) vẫn cần X-App-Token như cũ.
    const cmd = (token) => fetch(base + '/api/commands', {method: 'POST', headers: {'Content-Type': 'application/json', Cookie: sid, 'X-App-Token': token}, body: JSON.stringify({method: 'setFan', value: true, idempotencyKey: 'access-test-12345'})});
    assert.equal((await cmd('bad')).status, 403);
    assert.equal((await cmd(s.token)).status, 200);
    // Đăng xuất: cookie cũ không dùng được nữa.
    const out = await fetch(base + '/api/logout', {method: 'POST', headers: {'Content-Type': 'application/json', Cookie: sid, 'X-App-Token': s.token}, body: '{}'});
    assert.equal(out.status, 200);
    assert.equal((await fetch(base + '/api/state', {headers: {Cookie: sid}})).status, 401);
    // Sai 5 lần liên tiếp -> bị khoá, kể cả nhập đúng.
    for (let i = 0; i < 5; i++) await login('111111');
    const blocked = await login('246810');
    assert.equal(blocked.status, 429);
  } finally {
    child.kill('SIGTERM');
    await once(child, 'exit');
  }
});

test('Có APP_PIN nhưng chỉ chạy trên máy này: máy chạy server không cần nhập PIN', async () => {
  const {child, ready} = start(3193, {APP_PIN: '246810'});
  try {
    await ready;
    const r = await fetch('http://127.0.0.1:3193/api/state');
    assert.equal(r.status, 200);
    assert.equal((await r.json()).auth.pin, false);
  } finally {
    child.kill('SIGTERM');
    await once(child, 'exit');
  }
});

test('mở TUNNEL_HOSTS mà thiếu APP_PIN thì server từ chối khởi động', async () => {
  const {ready} = start(3189, {TUNNEL_HOSTS: '*.trycloudflare.com'});
  await assert.rejects(ready, e => /APP_PIN/.test(e.stderr));
});

test('TUNNEL_HOSTS qua HTTPS proxy luôn yêu cầu mã PIN và cấp cookie Secure', async () => {
  const {child, ready} = start(3188, {APP_PIN: '246810', TUNNEL_HOSTS: '*.trycloudflare.com'});
  const {request} = await import('node:http');
  const send = (method, path, headers = {}, body = null) => new Promise((resolve, reject) => {
    const req = request({hostname: '127.0.0.1', port: 3188, method, path, headers}, res => {
      let data = '';
      res.on('data', c => { data += c; });
      res.on('end', () => resolve({status: res.statusCode, headers: res.headers, body: data}));
    });
    req.on('error', reject);
    if (body) req.write(body);
    req.end();
  });
  try {
    await ready;
    const tunnelHeaders = {Host: 'aotom-demo.trycloudflare.com', 'X-Forwarded-Proto': 'https', 'CF-Connecting-IP': '203.0.113.10'};
    // Host ngoài danh sách bị chặn 403.
    assert.equal((await send('GET', '/api/state', {Host: 'evil.example.com'})).status, 403);
    // Truy cập qua tunnel bắt buộc PIN dù socket từ 127.0.0.1.
    const denied = await send('GET', '/api/state', tunnelHeaders);
    assert.equal(denied.status, 401);
    // Đăng nhập qua Origin HTTPS thành công và nhận cookie có Secure.
    const ok = await send('POST', '/api/login', {
      ...tunnelHeaders,
      Origin: 'https://aotom-demo.trycloudflare.com',
      'Content-Type': 'application/json',
    }, JSON.stringify({pin: '246810'}));
    assert.equal(ok.status, 200);
    const cookie = String(ok.headers['set-cookie']?.[0] || '');
    assert.match(cookie, /Secure/);
    const sid = cookie.split(';')[0];
    const authed = await send('GET', '/api/state', {...tunnelHeaders, Cookie: sid});
    assert.equal(authed.status, 200);
    assert.equal(JSON.parse(authed.body).auth.pin, true);
  } finally {
    child.kill('SIGTERM');
    await once(child, 'exit');
  }
});
