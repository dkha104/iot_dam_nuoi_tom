// Service Worker cho AoTom Nexus PWA.
// Chỉ cache vỏ giao diện tĩnh; KHÔNG BAO GIỜ cache dữ liệu /api/ (cảm biến, lệnh, xác thực).
const CACHE = 'aotom-shell-v3';
const SHELL = [
  '/',
  '/index.html',
  '/styles.css',
  '/app.js',
  '/lstm.js',
  '/ph-lstm.js',
  '/icons.js',
  '/theme.js',
  '/manifest.webmanifest',
  '/favicon.svg',
  '/icon-192.png',
  '/icon-512.png',
];

const OFFLINE_HTML = `<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AoTom Nexus · Ngoại tuyến</title><style>body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px;background:#f2f6f3;color:#14211b;font:16px/1.5 system-ui,sans-serif}.box{max-width:400px;padding:24px;border-radius:18px;background:#fff;border:1px solid #dbe4de;text-align:center}h1{margin:0 0 8px;font-size:20px}p{margin:0 0 18px;color:#52665c;font-size:14px}button{padding:10px 18px;border:0;border-radius:10px;background:#0f5c43;color:#fff;font:600 14px system-ui,sans-serif;cursor:pointer}</style></head><body><div class="box"><h1>Không kết nối được máy chủ AoTom</h1><p>Kiểm tra máy tính chạy server đã bật (<code>npm start</code>) và điện thoại đang cùng Wi-Fi hoặc link Tunnel còn hoạt động.</p><button onclick="location.reload()">Thử kết nối lại</button></div></body></html>`;

self.addEventListener('install', event => {
  event.waitUntil(
    caches.open(CACHE).then(c => c.addAll(SHELL)).catch(() => {}).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', event => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  // Mọi API dữ liệu, stream camera và ảnh chụp luôn đi thẳng mạng.
  if (url.pathname.startsWith('/api/')) return;

  event.respondWith(
    fetch(req).then(res => {
      if (res && res.ok && SHELL.includes(url.pathname)) {
        const copy = res.clone();
        caches.open(CACHE).then(c => c.put(req, copy)).catch(() => {});
      }
      return res;
    }).catch(async () => {
      const cached = await caches.match(req);
      if (cached) return cached;
      if (req.mode === 'navigate') {
        return (await caches.match('/index.html')) || new Response(OFFLINE_HTML, {headers: {'Content-Type': 'text/html; charset=utf-8'}});
      }
      throw new Error('offline');
    })
  );
});
