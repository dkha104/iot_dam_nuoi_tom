// =====================================================================
// Truy cập từ điện thoại cùng Wi-Fi (LAN) + bảo vệ bằng mã PIN.
//
// Cấu hình trong file .env (KHÔNG ghi PIN vào code):
//   HOST=0.0.0.0          -> mở cho các máy cùng mạng Wi-Fi (mặc định 127.0.0.1 = chỉ máy này)
//   APP_PIN=123456        -> mã PIN 6–12 chữ số; BẮT BUỘC khi HOST không phải 127.0.0.1
//   PIN_ON_LOCALHOST=1    -> (tuỳ chọn) bắt nhập PIN cả trên chính máy chạy server
//   PIN_SESSION_DAYS=7    -> (tuỳ chọn) số ngày giữ đăng nhập trên mỗi thiết bị
//
// Quy tắc an toàn:
//   - Mở ra mạng LAN mà không có PIN hợp lệ -> server từ chối khởi động.
//   - Chỉ nhận Host là localhost hoặc địa chỉ IP của chính máy này (chống DNS rebinding).
//   - Sai PIN 5 lần trong 10 phút -> khoá địa chỉ đó 10 phút.
//   - Phiên đăng nhập lưu trong RAM (khởi động lại server thì phải nhập lại PIN),
//     cookie HttpOnly + SameSite=Strict để trang khác không dùng được.
// =====================================================================
import {networkInterfaces} from 'node:os';
import {createHash, randomBytes, timingSafeEqual} from 'node:crypto';

const LOOPBACK_HOSTS = ['localhost', '127.0.0.1', '[::1]'];
const MAX_FAILS = 5;
const FAIL_WINDOW_MS = 10 * 60 * 1000;
const LOCK_MS = 10 * 60 * 1000;
const MAX_SESSIONS = 200;
const COOKIE = 'aotom_sid';

export const HOST = (process.env.HOST || '127.0.0.1').trim();
export const lanMode = !['127.0.0.1', 'localhost', '::1'].includes(HOST);
const tunnelHosts = (process.env.TUNNEL_HOSTS || '').split(',').map(s => s.trim().toLowerCase()).filter(Boolean);
export const tunnelMode = tunnelHosts.length > 0;
const rawPin = (process.env.APP_PIN || '').trim();
export const pinEnabled = rawPin !== '';
const pinOnLocalhost = process.env.PIN_ON_LOCALHOST === '1';
const sessionDays = Math.min(30, Math.max(1, Number(process.env.PIN_SESSION_DAYS) || 7));
const sessionMs = sessionDays * 86400000;

// Kiểm tra cấu hình ngay khi khởi động.
if (pinEnabled && !/^\d{6,12}$/.test(rawPin)) {
  throw new Error('APP_PIN phải gồm 6 đến 12 chữ số. Sửa trong file .env rồi chạy lại.');
}
if ((lanMode || tunnelMode) && !pinEnabled) {
  throw new Error('Đang mở truy cập từ xa (HOST hoặc TUNNEL_HOSTS) nhưng chưa có APP_PIN. Thêm APP_PIN (6–12 chữ số) vào file .env.');
}

// Chỉ giữ bản băm của PIN trong bộ nhớ để so sánh.
const pinHash = pinEnabled ? createHash('sha256').update(rawPin).digest() : null;
const sessions = new Map(); // sid -> hạn dùng (ms)
const fails = new Map(); // địa chỉ IP -> {count, first, lockedUntil}

/** Địa chỉ IPv4 của các card mạng trên máy này (Wi-Fi, Ethernet). */
export function lanAddresses() {
  const out = [];
  for (const list of Object.values(networkInterfaces())) {
    for (const a of list || []) if (a.family === 'IPv4' && !a.internal) out.push(a.address);
  }
  return out;
}

function stripPort(host = '') {
  const h = host.trim().toLowerCase();
  if (h.startsWith('[')) {
    const end = h.indexOf(']');
    return end >= 0 ? h.slice(0, end + 1) : h;
  }
  const idx = h.indexOf(':');
  return idx >= 0 ? h.slice(0, idx) : h;
}

function matchHost(hostname, pattern) {
  const p = pattern.trim().toLowerCase();
  if (!p) return false;
  if (p.startsWith('*.')) {
    const suffix = p.slice(1); // '.trycloudflare.com'
    return hostname.length > suffix.length && hostname.endsWith(suffix);
  }
  return hostname === stripPort(p);
}

/** Host được phép: localhost, PREVIEW_HOSTS, TUNNEL_HOSTS và (khi mở LAN) IP của chính máy này. */
export function hostAllowed(host) {
  const hostname = stripPort(host);
  if (!hostname) return false;
  const allowed = [
    ...LOOPBACK_HOSTS,
    ...(process.env.PREVIEW_HOSTS || '').split(',').filter(Boolean),
    ...tunnelHosts,
  ];
  if (lanMode) allowed.push(...lanAddresses());
  return allowed.some(h => matchHost(hostname, h));
}

function isLoopback(addr = '') {
  return addr === '127.0.0.1' || addr === '::1' || addr === '::ffff:127.0.0.1';
}

function isLoopbackHost(host = '') {
  return LOOPBACK_HOSTS.includes(stripPort(host));
}

export function isHttpsProxy(req) {
  return isLoopback(req.socket.remoteAddress) &&
    String(req.headers['x-forwarded-proto'] || '').split(',')[0].trim().toLowerCase() === 'https';
}

function clientIp(req) {
  const remote = req.socket.remoteAddress || 'unknown';
  if (isLoopback(remote)) {
    const forwarded = req.headers['cf-connecting-ip'] || String(req.headers['x-forwarded-for'] || '').split(',')[0].trim();
    if (forwarded) return String(forwarded).trim();
  }
  return remote;
}

function readCookie(req) {
  const raw = req.headers.cookie || '';
  for (const part of raw.split(';')) {
    const [k, ...v] = part.trim().split('=');
    if (k === COOKIE) return v.join('=');
  }
  return null;
}

/** Yêu cầu này có cần PIN không (máy chạy server được miễn, trừ khi PIN_ON_LOCALHOST=1 hoặc đi qua tunnel/LAN). */
export function pinRequired(req) {
  if (!pinEnabled) return false;
  const proxied = isLoopback(req.socket.remoteAddress) &&
    Boolean(req.headers['cf-connecting-ip'] || req.headers['x-forwarded-for'] || !isLoopbackHost(req.headers.host));
  return pinOnLocalhost || !isLoopback(req.socket.remoteAddress) || proxied;
}

/** Đã đăng nhập bằng PIN (cookie hợp lệ, chưa hết hạn)? */
export function authenticated(req) {
  const sid = readCookie(req);
  if (!sid) return false;
  const expires = sessions.get(sid);
  if (!expires) return false;
  if (expires < Date.now()) { sessions.delete(sid); return false; }
  return true;
}

/** Trạng thái khoá của một địa chỉ IP (số giây còn bị khoá, 0 = không khoá). */
function lockSeconds(ip) {
  const f = fails.get(ip);
  if (!f || !f.lockedUntil) return 0;
  const left = f.lockedUntil - Date.now();
  if (left <= 0) { fails.delete(ip); return 0; }
  return Math.ceil(left / 1000);
}

function recordFail(ip) {
  const now = Date.now();
  let f = fails.get(ip);
  if (!f || now - f.first > FAIL_WINDOW_MS) f = {count: 0, first: now, lockedUntil: 0};
  f.count += 1;
  if (f.count >= MAX_FAILS) f.lockedUntil = now + LOCK_MS;
  fails.set(ip, f);
  return MAX_FAILS - f.count;
}

/**
 * Kiểm tra PIN. Trả về {ok, cookie} hoặc {ok:false, status, error}.
 * So sánh bằng timingSafeEqual trên bản băm để không lộ PIN qua thời gian phản hồi.
 */
export function login(req, pin) {
  const ip = clientIp(req);
  const locked = lockSeconds(ip);
  if (locked) return {ok: false, status: 429, error: `Nhập sai quá nhiều lần. Thử lại sau ${Math.ceil(locked / 60)} phút.`};
  const given = createHash('sha256').update(String(pin ?? '')).digest();
  if (!pinHash || !timingSafeEqual(given, pinHash)) {
    const left = recordFail(ip);
    return {ok: false, status: 401, error: left > 0 ? `Mã PIN không đúng. Còn ${left} lần thử.` : 'Nhập sai quá nhiều lần. Đã khoá 10 phút.'};
  }
  fails.delete(ip);
  // Giới hạn số phiên: xoá phiên cũ nhất khi quá nhiều.
  if (sessions.size >= MAX_SESSIONS) sessions.delete(sessions.keys().next().value);
  const sid = randomBytes(32).toString('hex');
  sessions.set(sid, Date.now() + sessionMs);
  const secure = isHttpsProxy(req) ? '; Secure' : '';
  return {ok: true, cookie: `${COOKIE}=${sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${Math.floor(sessionMs / 1000)}${secure}`};
}

/** Đăng xuất: huỷ phiên hiện tại, trả về cookie hết hạn. */
export function logout(req) {
  const sid = readCookie(req);
  if (sid) sessions.delete(sid);
  const secure = isHttpsProxy(req) ? '; Secure' : '';
  return `${COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0${secure}`;
}
