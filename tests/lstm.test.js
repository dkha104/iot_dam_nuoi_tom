// Kiểm thử bộ chạy LSTM nhiệt độ bằng JavaScript (src/lstm.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import {loadModel, predictWindow, forecastTemperature, bucketize, lastWindow, hourOfDay} from '../src/lstm.js';
import {measurement} from '../src/domain.js';

const model = loadModel();
const BUOC = 300000;

// Tạo bản ghi nhiệt độ mỗi 5 phút, kết thúc ở `cuoi`, bỏ qua các ô trong `boQua`.
function chuoi(soO, cuoi, giaTriTai = i => 29 + Math.sin(i / 20) * 0.5, boQua = new Set()) {
  const rows = [];
  for (let i = 0; i < soO; i++) {
    if (boQua.has(i)) continue;
    rows.push(measurement('temp', giaTriTai(i), cuoi - (soO - 1 - i) * BUOC));
  }
  return rows;
}

test('mô hình JSON có mặt và đúng kích thước', () => {
  assert.ok(model, 'Thiếu models/lstm-nhiet-do-v2.json');
  assert.equal(model.so_diem_lich_su, 72);
  assert.deepEqual(model.thoi_han_phut, [15, 30, 60]);
});

test('kết quả JavaScript khớp PyTorch trên các ca mẫu (sai lệch < 1e-4 °C)', () => {
  for (const ca of model.ca_kiem_tra) {
    const p = predictWindow(model, ca.gia_tri, ca.gio);
    p.forEach((v, i) => assert.ok(Math.abs(v - ca.ky_vong[i]) < 1e-4, `lệch ${v} so với ${ca.ky_vong[i]}`));
  }
});

test('không phụ thuộc mức nhiệt: cộng +5 °C thì dự báo cũng +5 °C', () => {
  const ca = model.ca_kiem_tra[0];
  const a = predictWindow(model, ca.gia_tri, ca.gio), b = predictWindow(model, ca.gia_tri.map(v => v + 5), ca.gio);
  a.forEach((v, i) => assert.ok(Math.abs(b[i] - v - 5) < 1e-9));
});

test('giờ trong ngày tính theo giờ Việt Nam', () => {
  assert.equal(hourOfDay(Date.UTC(2026, 0, 1, 0, 0)), 7);
  assert.equal(hourOfDay(Date.UTC(2026, 0, 1, 17, 30)), 0.5);
});

test('gộp 5 phút dùng trung vị và bỏ bản ghi không hợp lệ', () => {
  const t0 = Date.UTC(2026, 0, 1, 0, 0);
  const rows = [measurement('temp', 29, t0 + 1000), measurement('temp', 30, t0 + 2000), measurement('temp', 35, t0 + 3000),
    {...measurement('temp', 99, t0 + 4000), quality: 'invalid'}];
  assert.deepEqual([...bucketize(rows)], [[t0, 30]]);
});

test('thiếu 1 ô thì nội suy, thiếu 2 ô liền nhau thì đứt đoạn', () => {
  const now = Date.UTC(2026, 0, 1, 12, 0);
  const mot = lastWindow(bucketize(chuoi(72, now, () => 29, new Set([30]))), 72);
  assert.equal(mot.soONoiSuy, 1);
  assert.equal(lastWindow(bucketize(chuoi(72, now, () => 29, new Set([30, 31]))), 72), null);
});

test('đủ 6 giờ dữ liệu liên tục thì trạng thái ready, có 3 mốc dự báo', () => {
  const now = Date.UTC(2026, 0, 1, 12, 0);
  const r = forecastTemperature(model, chuoi(80, now), now + 60000);
  assert.equal(r.status, 'ready');
  assert.deepEqual(r.forecasts.map(f => f.minutes), [15, 30, 60]);
  assert.equal(+r.forecasts[2].targetAt, now - (now % BUOC) + 3600000);
  r.forecasts.forEach(f => assert.ok(Number.isFinite(f.value) && Math.abs(f.value - 29) < 2));
});

test('chưa đủ 6 giờ thì báo thiếu lịch sử nhưng vẫn có dự phòng xu hướng', () => {
  const now = Date.UTC(2026, 0, 1, 12, 0);
  const r = forecastTemperature(model, chuoi(30, now), now);
  assert.equal(r.status, 'insufficient_history');
  assert.equal(r.forecasts.length, 0);
  assert.equal(r.fallback.forecasts.length, 3);
  assert.match(r.message, /còn thiếu khoảng 210 phút/);
});

test('dữ liệu cũ hơn 10 phút hoặc không có dữ liệu thì không dự báo', () => {
  const now = Date.UTC(2026, 0, 1, 12, 0);
  assert.equal(forecastTemperature(model, chuoi(80, now), now + 11 * 60000).status, 'stale');
  assert.equal(forecastTemperature(model, [], now).status, 'no_data');
  assert.equal(forecastTemperature(null, chuoi(80, now), now).status, 'no_model');
});
