// Trang phát lại: chỉ đọc /api/replay/temp (dữ liệu test thật + dự báo tính sẵn bởi LSTM), không gửi lệnh nào.
const $ = id => document.getElementById(id);
const fmt = (v, n = 2) => Number.isFinite(v) ? v.toFixed(n).replace('.', ',') : '–';
let D = null, seg = null, pos = 0, timer = null, chay = true;
const CAO = 320, RONG = 900, TRAI = 46, PHAI = 20, TREN = 14, DUOI = 30;

// Giờ hiển thị của ô thứ i trong đoạn (giờ địa phương không múi giờ, đúng như dữ liệu gốc).
function nhanGio(i) {
  const [ngay, gio] = seg.startLocal.split(' '), [h, m] = gio.split(':').map(Number);
  const tong = h * 60 + m + i * seg.stepMinutes, hh = Math.floor(tong / 60) % 24, mm = tong % 60;
  const d = Number(ngay.slice(8, 10)) + Math.floor(tong / 1440);
  return `${String(d).padStart(2, '0')}/${ngay.slice(5, 7)} ${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`;
}

function veBieuDo() {
  const st = seg.steps[pos], t = st.t, v = seg.values, buoc = seg.stepMinutes;
  const dau = Math.max(0, t - D.historyPoints + 1), cuoi = t + 60 / buoc;     // 6 giờ quá khứ + 60 phút tương lai
  const x = i => TRAI + (i - dau) / (cuoi - dau) * (RONG - TRAI - PHAI);
  const quaKhu = v.slice(dau, t + 1), tuongLai = v.slice(t, Math.min(v.length, cuoi + 1));
  const tatCa = [...quaKhu, ...tuongLai, ...st.forecast.map(f => f.value)];
  let a = Math.min(...tatCa), b = Math.max(...tatCa); const pad = Math.max((b - a) * .25, .15); a -= pad; b += pad;
  const y = val => TREN + (1 - (val - a) / (b - a)) * (CAO - TREN - DUOI);
  const duong = (arr, bd) => arr.map((val, k) => `${k ? 'L' : 'M'}${x(bd + k).toFixed(1)} ${y(val).toFixed(1)}`).join('');
  let s = '';
  for (let k = 0; k <= 4; k++) { const val = a + (b - a) * k / 4, yy = y(val); s += `<line class="ax" x1="${TRAI}" x2="${RONG - PHAI}" y1="${yy}" y2="${yy}"/><text class="tx" x="4" y="${yy + 4}">${fmt(val, 2)}</text>`; }
  s += `<line class="ax" x1="${x(t)}" x2="${x(t)}" y1="${TREN}" y2="${CAO - DUOI}" stroke-dasharray="3 3"/><text class="tx" x="${x(t) - 90}" y="${CAO - 10}">Bây giờ ${nhanGio(t).slice(6)}</text>`;
  s += `<text class="tx" x="${TRAI}" y="${CAO - 10}">${nhanGio(dau).slice(6)}</text><text class="tx" x="${RONG - PHAI - 70}" y="${CAO - 10}">+60 phút</text>`;
  s += `<path class="real" d="${duong(quaKhu, dau)}"/>`;
  if (tuongLai.length > 1) s += `<path class="fut" d="${duong(tuongLai, t)}"/>`;
  const mocDuBao = st.forecast.map((f, j) => [x(t + f.minutes / buoc), y(f.value)]);
  s += `<path class="pred" d="M${x(t)} ${y(v[t])}${mocDuBao.map(([px, py]) => `L${px.toFixed(1)} ${py.toFixed(1)}`).join('')}"/>`;
  st.forecast.forEach((f, j) => { s += `<circle class="pd" cx="${mocDuBao[j][0]}" cy="${mocDuBao[j][1]}" r="5"/>`; if (f.actual !== null) s += `<circle class="ad" cx="${mocDuBao[j][0]}" cy="${y(f.actual)}" r="4.5"/>`; });
  $('bd').innerHTML = s;
}

function veSo() {
  const st = seg.steps[pos], now = seg.values[st.t];
  $('so').innerHTML = `<div class="box"><small>Đang đo lúc ${nhanGio(st.t)}</small><strong>${fmt(now)} °C</strong><span>Nhiệt độ thật hiện tại</span></div>` +
    st.forecast.map(f => {
      // Giá trị thật của mốc dự báo chỉ hiện sau khi thời gian phát lại đến mốc đó.
      const sai = f.actual === null ? null : Math.abs(f.value - f.actual);
      return `<div class="box"><small>Dự báo sau ${f.minutes} phút (${nhanGio(st.t + f.minutes / seg.stepMinutes)})</small><strong>${fmt(f.value)} °C</strong>` +
        `<span>${sai === null ? 'Chưa đến giờ đó, chưa biết đúng hay sai' : `Thật: ${fmt(f.actual)} °C · sai ${fmt(sai, 3)} °C`}</span></div>`;
    }).join('');
  // Sai số trung bình tích luỹ từ đầu đoạn đến vị trí hiện tại, so với "giữ nguyên giá trị hiện tại".
  const mae = D.horizons.map((_, j) => { let n = 0, sl = 0, sg = 0; for (let k = 0; k <= pos; k++) { const f = seg.steps[k].forecast[j]; if (f.actual === null) continue; n++; sl += Math.abs(f.value - f.actual); sg += Math.abs(seg.values[seg.steps[k].t] - f.actual); } return {n, lstm: n ? sl / n : NaN, giu: n ? sg / n : NaN}; });
  $('mae').innerHTML = mae.map((m, j) => `<div class="box"><small>Sai số trung bình ${D.horizons[j]} phút (${m.n} lần đã kiểm chứng)</small><strong class="${m.lstm <= m.giu ? 'ok' : 'bad'}">${fmt(m.lstm, 3)} °C</strong><span>Nếu chỉ giữ nguyên giá trị hiện tại: ${fmt(m.giu, 3)} °C</span></div>`).join('');
}

function ve() { $('thanh').value = pos; veBieuDo(); veSo(); }
function dung() { clearInterval(timer); timer = null; }
function batDau() {
  dung(); if (!chay) return;
  timer = setInterval(() => { if (pos >= seg.steps.length - 1) { chay = false; dung(); $('phat').textContent = '▶ Phát tiếp'; return; } pos++; ve(); }, Number($('toc').value));
}
function chonDoan(i) { seg = D.segments[i]; pos = 0; $('thanh').max = seg.steps.length - 1; ve(); batDau(); }

async function khoiTao() {
  try {
    const r = await fetch('/api/replay/temp'); D = await r.json();
    if (!r.ok) throw new Error(D.error || `HTTP ${r.status}`);
    if (D.status !== 'ready') { $('nguon').textContent = D.message || 'Không có dữ liệu phát lại.'; return; }
  } catch (e) { $('nguon').textContent = `Không tải được dữ liệu phát lại (${e.message}). Nếu bật mã PIN, hãy đăng nhập ở trang chính trước.`; return; }
  $('nguon').textContent = `Dữ liệu thật: ${D.source}. ${D.note}`;
  $('doan').innerHTML = D.segments.map((s, i) => `<option value="${i}">Đoạn ${i + 1} · từ ${s.startLocal} · ${(s.values.length * s.stepMinutes / 60).toFixed(1)} giờ</option>`).join('');
  $('doan').onchange = () => { chay = true; $('phat').textContent = '⏸ Tạm dừng'; chonDoan(Number($('doan').value)); };
  $('phat').onclick = () => { chay = !chay; $('phat').textContent = chay ? '⏸ Tạm dừng' : '▶ Phát tiếp'; if (chay && pos >= seg.steps.length - 1) pos = 0; batDau(); };
  $('lai').onclick = () => { chay = true; $('phat').textContent = '⏸ Tạm dừng'; pos = 0; ve(); batDau(); };
  $('toc').onchange = batDau;
  $('thanh').oninput = e => { pos = Number(e.target.value); ve(); };
  chonDoan(0);
}
khoiTao();
