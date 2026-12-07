// Chế độ phát lại: chạy LSTM trên đoạn dữ liệu THẬT thuộc tập test để trình diễn.
// Chỉ đọc file models/replay-nhiet-do.json, không ghi MongoDB, không gọi ThingsBoard, không gửi lệnh.
import {readFileSync, existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {predictWindow} from './lstm.js';

const DUONG_DAN = fileURLToPath(new URL('../models/replay-nhiet-do.json', import.meta.url));
let boNho = null; // kết quả tính một lần rồi dùng lại

// Với mỗi bước t (sau khi đã có đủ L điểm lịch sử), tính dự báo 15/30/60 phút và giá trị thật tương ứng (nếu đã có).
export function buildReplay(model, duongDan = DUONG_DAN) {
  if (!model) return {status: 'no_model', segments: [], message: 'Chưa có file mô hình LSTM.'};
  if (!existsSync(duongDan)) return {status: 'no_data', segments: [], message: 'Chưa có file models/replay-nhiet-do.json.'};
  const f = JSON.parse(readFileSync(duongDan, 'utf8'));
  const L = model.so_diem_lich_su, buoc = f.buoc_phut, thoiHan = model.thoi_han_phut;
  const segments = f.doan.map(d => {
    const v = d.gia_tri, gio = i => (d.gio_bat_dau + i * buoc / 60) % 24;
    const steps = [];
    for (let t = L - 1; t < v.length; t++) {
      const p = predictWindow(model, v.slice(t - L + 1, t + 1), Array.from({length: L}, (_, k) => gio(t - L + 1 + k)));
      steps.push({t, forecast: p.map((val, j) => {
        const idx = t + thoiHan[j] / buoc;
        return {minutes: thoiHan[j], value: val, actual: idx < v.length ? v[idx] : null};
      })});
    }
    return {id: d.ma, startLocal: d.bat_dau_gio_dia_phuong, stepMinutes: buoc, values: v, firstStep: L - 1, steps};
  });
  return {status: 'ready', source: f.nguon, note: f.ghi_chu, historyPoints: L, horizons: thoiHan, segments};
}

export function getReplay(model) { return boNho ??= buildReplay(model); }
