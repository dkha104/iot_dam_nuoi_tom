// Dự báo nhiệt độ nước bằng LSTM (bản 2) – chạy bằng JavaScript thuần, không cần thư viện học máy.
// Mô hình được huấn luyện bằng PyTorch ngoài web (bộ dữ liệu Aquaponic Fish Pond), rồi xuất trọng số ra
// models/lstm-nhiet-do-v2.json. File này chỉ đọc trọng số và tính toán, KHÔNG gửi lệnh tới phần cứng.
//
// Quy trình xử lý dữ liệu phải giống hệt lúc huấn luyện:
//   1. Gộp dữ liệu về ô 5 phút (mốc = đầu ô), giá trị ô = trung vị các điểm trong ô.
//   2. Cần đủ 72 ô liên tiếp (6 giờ). Thiếu đúng 1 ô xen giữa thì nội suy tuyến tính;
//      thiếu từ 2 ô liền nhau trở lên (>= 10 phút) thì coi là đứt đoạn → "chưa đủ lịch sử".
//   3. Đầu vào mỗi bước: (x_i − x_cuối)/thang, sin(giờ), cos(giờ) với giờ trong ngày theo giờ Việt Nam.
//   4. Đầu ra: chênh lệch tương lai × thang, cộng với giá trị gần nhất → nhiệt độ sau 15/30/60 phút.
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';

const DUONG_DAN_MAC_DINH = fileURLToPath(new URL('../models/lstm-nhiet-do-v2.json', import.meta.url));
const SO_O_XU_HUONG = 12;              // dự phòng: đường thẳng qua 1 giờ gần nhất (12 ô)
const TUOI_TOI_DA_MS = 10 * 60000;     // ô mới nhất không được cũ hơn 10 phút so với hiện tại

// Đọc mô hình từ file JSON; trả về null nếu không có file (web vẫn chạy bình thường).
export function loadModel(path = DUONG_DAN_MAC_DINH) {
  try {
    const m = JSON.parse(readFileSync(path, 'utf8'));
    const w = m.trong_so, H = m.so_nut_an;
    if (w.W_ih.length !== 4 * H || w.W_hh.length !== 4 * H || w.W_ra.length !== m.thoi_han_phut.length) throw new Error('Kích thước trọng số không khớp.');
    return m;
  } catch (e) {
    if (e.code === 'ENOENT') return null;
    throw new Error(`Không đọc được mô hình LSTM: ${e.message}`);
  }
}

const sigmoid = x => 1 / (1 + Math.exp(-x));

// Chạy LSTM trên một chuỗi đặc trưng (mảng các bước, mỗi bước là mảng số), trả về đầu ra lớp tuyến tính.
function chayLSTM(model, dacTrung) {
  const {W_ih, W_hh, b_ih, b_hh, W_ra, b_ra} = model.trong_so, H = model.so_nut_an;
  let h = new Array(H).fill(0), c = new Array(H).fill(0);
  for (const x of dacTrung) {
    // z = W_ih·x + b_ih + W_hh·h + b_hh, gồm 4 cổng i, f, g, o (mỗi cổng H phần tử)
    const z = new Array(4 * H);
    for (let r = 0; r < 4 * H; r++) {
      let s = b_ih[r] + b_hh[r];
      const wi = W_ih[r], wh = W_hh[r];
      for (let k = 0; k < x.length; k++) s += wi[k] * x[k];
      for (let k = 0; k < H; k++) s += wh[k] * h[k];
      z[r] = s;
    }
    const hMoi = new Array(H), cMoi = new Array(H);
    for (let j = 0; j < H; j++) {
      const i = sigmoid(z[j]), f = sigmoid(z[H + j]), g = Math.tanh(z[2 * H + j]), o = sigmoid(z[3 * H + j]);
      cMoi[j] = f * c[j] + i * g;
      hMoi[j] = o * Math.tanh(cMoi[j]);
    }
    h = hMoi; c = cMoi;
  }
  return W_ra.map((hang, r) => hang.reduce((s, w, k) => s + w * h[k], b_ra[r]));
}

// Dự báo từ L giá trị (°C) và giờ trong ngày tương ứng (0–24). Trả về mảng nhiệt độ tại các thời hạn.
export function predictWindow(model, giaTri, gio) {
  const L = model.so_diem_lich_su, T = model.thang_chenh_lech;
  if (giaTri.length !== L || gio.length !== L) throw new Error(`Cần đúng ${L} điểm lịch sử.`);
  const cuoi = giaTri[L - 1];
  const dacTrung = giaTri.map((v, i) => {
    const goc = 2 * Math.PI * gio[i] / 24;
    return [(v - cuoi) / T, Math.sin(goc), Math.cos(goc)];
  });
  return chayLSTM(model, dacTrung).map(d => cuoi + d * T);
}

// Giờ trong ngày (0–24) theo giờ Việt Nam (UTC+7, không có giờ mùa hè) của một mốc thời gian (ms).
export function hourOfDay(ms, lechGio = 7) {
  const gio = (ms / 3600000 + lechGio) % 24;
  return gio < 0 ? gio + 24 : gio;
}

function trungVi(a) {
  const s = [...a].sort((x, y) => x - y), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// Gộp các bản ghi đo {observedAt, value, quality} thành ô 5 phút: Map<mốc đầu ô (ms), trung vị>.
export function bucketize(rows, buocPhut = 5) {
  const buoc = buocPhut * 60000, nhom = new Map();
  for (const r of rows) {
    if (r.quality !== 'valid' || !Number.isFinite(r.value)) continue;
    const moc = Math.floor(new Date(r.observedAt).getTime() / buoc) * buoc;
    if (!nhom.has(moc)) nhom.set(moc, []);
    nhom.get(moc).push(r.value);
  }
  return new Map([...nhom].sort((a, b) => a[0] - b[0]).map(([k, v]) => [k, trungVi(v)]));
}

// Lấy n ô liên tiếp kết thúc ở ô mới nhất. Cho phép thiếu đúng 1 ô xen giữa (nội suy), không cho thiếu ở hai đầu.
// Trả về {giaTri, moc, soONoiSuy} hoặc null nếu đứt đoạn.
export function lastWindow(oNhom, n, buocPhut = 5) {
  if (!oNhom.size) return null;
  const buoc = buocPhut * 60000, cuoi = [...oNhom.keys()].at(-1), dau = cuoi - (n - 1) * buoc;
  const moc = Array.from({length: n}, (_, i) => dau + i * buoc);
  const giaTri = moc.map(t => oNhom.has(t) ? oNhom.get(t) : null);
  if (giaTri[0] === null) return null;
  let soONoiSuy = 0;
  for (let i = 1; i < n - 1; i++) {
    if (giaTri[i] !== null) continue;
    if (giaTri[i - 1] === null || giaTri[i + 1] === null) return null;   // thiếu từ 2 ô liền nhau
    giaTri[i] = (giaTri[i - 1] + giaTri[i + 1]) / 2;
    soONoiSuy++;
  }
  return {giaTri, moc, soONoiSuy};
}

// Đường thẳng bình phương tối thiểu qua các giá trị, kéo dài thêm `buocToi` ô.
function xuHuong(giaTri, buocToi) {
  const n = giaTri.length, xTb = (n - 1) / 2, yTb = giaTri.reduce((a, b) => a + b, 0) / n;
  let tu = 0, mau = 0;
  giaTri.forEach((y, x) => { tu += (x - xTb) * (y - yTb); mau += (x - xTb) ** 2; });
  const heSo = mau ? tu / mau : 0;
  return buocToi.map(h => yTb + heSo * (n - 1 + h - xTb));
}

// Hàm chính cho web: nhận lịch sử đo nhiệt độ, trả về trạng thái + dự báo.
// status: 'ready' | 'insufficient_history' | 'stale' | 'no_model' | 'no_data'
export function forecastTemperature(model, rows, now = Date.now()) {
  const thongTinMoHinh = model ? {name: model.ten, version: model.phien_ban, source: model.nguon_huan_luyen,
    testMAE: model.danh_gia_test.MAE_lstm_15_30_60, trendTestMAE: model.danh_gia_test.MAE_xu_huong_15_30_60,
    naiveTestMAE: model.danh_gia_test.MAE_giu_nguyen_15_30_60, testSamples: model.danh_gia_test.so_mau,
    limitation: model.gioi_han, historyPoints: model.so_diem_lich_su, stepMinutes: model.buoc_phut} : null;
  const buocPhut = model?.buoc_phut || 5, buoc = buocPhut * 60000;
  const thoiHan = model?.thoi_han_phut || [15, 30, 60];
  const ket = {metric: 'temp', algorithm: 'lstm-v2', status: 'no_data', model: thongTinMoHinh, issuedAt: new Date(now),
    basedOn: null, forecasts: [], fallback: null, interpolatedPoints: 0, message: ''};
  const oNhom = bucketize(rows, buocPhut);
  if (!oNhom.size) { ket.message = 'Chưa có dữ liệu nhiệt độ hợp lệ.'; return ket; }
  const mocCuoi = [...oNhom.keys()].at(-1);
  ket.basedOn = new Date(mocCuoi);
  if (now - mocCuoi > TUOI_TOI_DA_MS) {
    ket.status = 'stale';
    ket.message = 'Dữ liệu nhiệt độ mới nhất đã cũ hơn 10 phút. Không dự báo từ dữ liệu cũ.';
    return ket;
  }
  const muc = h => new Date(mocCuoi + h * 60000);
  // Dự phòng: xu hướng tuyến tính 1 giờ, dùng khi chưa đủ 6 giờ cho LSTM.
  const cuaSoNgan = lastWindow(oNhom, SO_O_XU_HUONG, buocPhut);
  if (cuaSoNgan) ket.fallback = {algorithm: 'linear-trend-1h',
    forecasts: xuHuong(cuaSoNgan.giaTri, thoiHan.map(p => p / buocPhut)).map((v, i) => ({minutes: thoiHan[i], targetAt: muc(thoiHan[i]), value: v}))};
  if (!model) {
    ket.status = 'no_model';
    ket.message = 'Chưa có file mô hình models/lstm-nhiet-do-v2.json.';
    return ket;
  }
  const cuaSo = lastWindow(oNhom, model.so_diem_lich_su, buocPhut);
  if (!cuaSo) {
    // Đếm số ô liên tục hiện có để báo còn thiếu bao lâu.
    let soO = 0;
    for (let t = mocCuoi; oNhom.has(t) || (oNhom.has(t - buoc) && oNhom.has(t + buoc)); t -= buoc) soO++;
    const conThieu = Math.max(0, model.so_diem_lich_su - soO) * buocPhut;
    ket.status = 'insufficient_history';
    ket.message = `Chưa đủ ${model.so_diem_lich_su * buocPhut / 60} giờ dữ liệu liên tục (còn thiếu khoảng ${conThieu} phút).`;
    return ket;
  }
  const gio = cuaSo.moc.map(t => hourOfDay(t, model.mui_gio_lech_utc_gio));
  ket.forecasts = predictWindow(model, cuaSo.giaTri, gio).map((v, i) => ({minutes: thoiHan[i], targetAt: muc(thoiHan[i]), value: v}));
  ket.interpolatedPoints = cuaSo.soONoiSuy;
  ket.status = 'ready';
  ket.message = 'Dự báo thử nghiệm. Không dùng để tự động bật/tắt bơm, quạt.';
  return ket;
}
