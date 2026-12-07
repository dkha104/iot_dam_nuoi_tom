# LSTM nhiệt độ – BẢN 2
# Chạy: python3 -I huan_luyen_v2.py <thư mục kết quả của chuan_bi.py>
#
# Khác bản 1:
#   (a) Đầu vào là CHÊNH LỆCH của mỗi điểm quá khứ so với điểm gần nhất (x_i - x_cuối),
#       nên mô hình KHÔNG phụ thuộc mức nhiệt tuyệt đối (24 °C hay 30 °C cho cùng kết quả).
#   (b) Tuỳ biến thể: thêm giờ trong ngày dạng sin/cos cho mỗi bước thời gian, để mô hình
#       biết lúc nào nhiệt độ thường đổi chiều (sáng sớm, chiều).
#   Đầu ra giữ như bản 1: chênh lệch tương lai so với giá trị gần nhất tại 15/30/60 phút.
# Chọn biến thể + độ dài lịch sử CHỈ bằng validation, sau đó mới đánh giá trên test.
import sys
import os
import json
import copy
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THU_MUC = sys.argv[1]
THOI_HAN_BUOC = [3, 6, 12]
THOI_HAN_TEN = ["15 phút", "30 phút", "60 phút"]
CAC_LICH_SU = {"1 giờ": 12, "3 giờ": 36, "6 giờ": 72}
CAC_BIEN_THE = {"chenh_lech": False, "chenh_lech_va_gio": True}
CAC_SEED = [1, 2]
AN = 32
DOI_NHIET = 5.0          # thử dời toàn bộ tập test lên +5 °C (≈ vùng 28–32 °C của ao tôm càng xanh)
torch.set_num_threads(2)

bang = pd.read_csv(os.path.join(THU_MUC, "chuoi_nhiet_5phut.csv"), parse_dates=["thoi_gian"])
with open(os.path.join(THU_MUC, "tom_tat_chuan_bi.json"), encoding="utf-8") as f:
    tom_tat = json.load(f)
TB = tom_tat["chuan_hoa_tu_train"]["trung_binh"]
DLC = tom_tat["chuan_hoa_tu_train"]["do_lech_chuan"]


def tao_cua_so(tap, L):
    """X: L giá trị nhiệt độ quá khứ, G: giờ trong ngày (0–24) của từng điểm, Y: 3 giá trị tương lai."""
    X, G, Y, T = [], [], [], []
    h_max = max(THOI_HAN_BUOC)
    for _, doan in bang[bang["tap"] == tap].groupby("ma_doan"):
        v = doan["nhiet_do"].to_numpy()
        tg = doan["thoi_gian"]
        gio = (tg.dt.hour + tg.dt.minute / 60).to_numpy()
        t = tg.to_numpy()
        for i in range(L - 1, len(v) - h_max):
            X.append(v[i - L + 1:i + 1])
            G.append(gio[i - L + 1:i + 1])
            Y.append([v[i + h] for h in THOI_HAN_BUOC])
            T.append(t[i])
    return (np.array(X, dtype=np.float64), np.array(G, dtype=np.float64),
            np.array(Y, dtype=np.float64), np.array(T))


# Thang chia cho chênh lệch đầu vào: học từ TRAIN (độ lệch chuẩn của x_i - x_cuối, lịch sử 6 giờ)
_Xtr72, _, _, _ = tao_cua_so("train", 72)
THANG = float((_Xtr72 - _Xtr72[:, -1:]).std())


def dac_trung(X, G, co_gio):
    """Ghép đặc trưng cho từng bước: [chênh lệch đã chia THANG] (+ [sin giờ, cos giờ])."""
    cot = [((X - X[:, -1:]) / THANG)[..., None]]
    if co_gio:
        goc = 2 * np.pi * G / 24.0
        cot += [np.sin(goc)[..., None], np.cos(goc)[..., None]]
    return torch.tensor(np.concatenate(cot, axis=2), dtype=torch.float32)


class LSTMNhietDoV2(nn.Module):
    def __init__(self, so_dac_trung, an=AN):
        super().__init__()
        self.lstm = nn.LSTM(input_size=so_dac_trung, hidden_size=an, batch_first=True)
        self.ra = nn.Linear(an, len(THOI_HAN_BUOC))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.ra(h[-1])


def huan_luyen(Xtr, Gtr, Ytr, Xva, Gva, Yva, co_gio, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = LSTMNhietDoV2(3 if co_gio else 1)
    toi_uu = torch.optim.Adam(m.parameters(), lr=1e-3)
    lich = torch.optim.lr_scheduler.ReduceLROnPlateau(toi_uu, factor=0.5, patience=10)
    ham_mat = nn.MSELoss()
    xtr, xva = dac_trung(Xtr, Gtr, co_gio), dac_trung(Xva, Gva, co_gio)
    ytr = torch.tensor((Ytr - Xtr[:, -1:]) / THANG, dtype=torch.float32)
    yva = torch.tensor((Yva - Xva[:, -1:]) / THANG, dtype=torch.float32)
    tot, tt_tot, kien_nhan, vong_tot = 1e9, None, 0, 0
    for vong in range(400):
        m.train()
        thu_tu = torch.randperm(len(xtr))
        for a in range(0, len(xtr), 128):
            cs = thu_tu[a:a + 128]
            toi_uu.zero_grad()
            ham_mat(m(xtr[cs]), ytr[cs]).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            toi_uu.step()
        m.eval()
        with torch.no_grad():
            mv = ham_mat(m(xva), yva).item()
        lich.step(mv)
        if mv < tot - 1e-6:
            tot, tt_tot, kien_nhan, vong_tot = mv, copy.deepcopy(m.state_dict()), 0, vong + 1
        else:
            kien_nhan += 1
            if kien_nhan >= 40:
                break
    m.load_state_dict(tt_tot)
    return m, vong_tot


def du_bao_v2(m, X, G, co_gio):
    m.eval()
    with torch.no_grad():
        return X[:, -1:] + m(dac_trung(X, G, co_gio)).numpy().astype(np.float64) * THANG


def du_bao_giu_nguyen(X):
    return np.repeat(X[:, -1:], len(THOI_HAN_BUOC), axis=1)


def du_bao_xu_huong(X, k=12):
    x = np.arange(k, dtype=np.float64)
    y = X[:, -k:]
    x_tb = x.mean()
    he_so = ((x - x_tb) * (y - y.mean(axis=1, keepdims=True))).sum(axis=1) / ((x - x_tb) ** 2).sum()
    chan = y.mean(axis=1) - he_so * x_tb
    return np.stack([chan + he_so * (k - 1 + h) for h in THOI_HAN_BUOC], axis=1)


# LSTM bản 1 (đầu vào giá trị tuyệt đối) để so sánh – nạp lại mô hình đã lưu
class LSTMNhietDoV1(nn.Module):
    def __init__(self, an=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=an, batch_first=True)
        self.ra = nn.Linear(an, len(THOI_HAN_BUOC))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.ra(h[-1])


v1 = LSTMNhietDoV1()
v1.load_state_dict(torch.load(os.path.join(THU_MUC, "lstm_nhiet_do.pt")))
v1.eval()


def du_bao_v1(X):
    with torch.no_grad():
        d = v1(torch.tensor(((X - TB) / DLC)[..., None], dtype=torch.float32)).numpy().astype(np.float64)
    return X[:, -1:] + d * DLC


def mae(Y, P):
    return np.abs(P - Y).mean(axis=0)


# ---------- Chọn cấu hình trên validation ----------
bang_chon, tot = [], None
for (ten_bt, co_gio), (ten_ls, L) in itertools.product(CAC_BIEN_THE.items(), CAC_LICH_SU.items()):
    Xtr, Gtr, Ytr, _ = tao_cua_so("train", L)
    Xva, Gva, Yva, _ = tao_cua_so("val", L)
    cac = []
    for s in CAC_SEED:
        m, vong = huan_luyen(Xtr, Gtr, Ytr, Xva, Gva, Yva, co_gio, s)
        cac.append((float(mae(Yva, du_bao_v2(m, Xva, Gva, co_gio)).mean()), s, vong, m))
    tb = float(np.mean([c[0] for c in cac]))
    dong = {"bien_the": ten_bt, "lich_su": ten_ls, "MAE_val_TB": round(tb, 4),
            "MAE_val_xu_huong_cung_mau": round(float(mae(Yva, du_bao_xu_huong(Xva)).mean()), 4),
            "theo_seed": {str(c[1]): round(c[0], 4) for c in cac}, "so_vong": {str(c[1]): c[2] for c in cac}}
    bang_chon.append(dong)
    print(json.dumps(dong, ensure_ascii=False), flush=True)
    if tot is None or tb < tot["tb"]:
        c = min(cac, key=lambda z: z[0])
        tot = {"tb": tb, "bien_the": ten_bt, "co_gio": co_gio, "lich_su": ten_ls, "L": L, "seed": c[1], "m": c[3]}

# ---------- Đánh giá trên TEST (cùng mẫu cho mọi mô hình) ----------
L, m, co_gio = tot["L"], tot["m"], tot["co_gio"]
L_so_sanh = max(L, 12)  # LSTM v1 cần 12 điểm, xu hướng cần 12 điểm
Xte, Gte, Yte, Tte = tao_cua_so("test", L_so_sanh)
Xv2, Gv2 = Xte[:, -L:], Gte[:, -L:]
P = {"giu_nguyen": du_bao_giu_nguyen(Xte), "xu_huong": du_bao_xu_huong(Xte),
     "lstm_v1": du_bao_v1(Xte[:, -12:]), "lstm_v2": du_bao_v2(m, Xv2, Gv2, co_gio)}
ket_test = {}
for ten, p in P.items():
    e = p - Yte
    ket_test[ten] = {th: {"MAE": round(float(np.abs(e[:, j]).mean()), 4),
                          "RMSE": round(float(np.sqrt((e[:, j] ** 2).mean())), 4)}
                     for j, th in enumerate(THOI_HAN_TEN)}

# Điểm đổi chiều: độ dốc 1 giờ qua và 1 giờ tới trái dấu (đúng lúc mô hình đường thẳng hay sai)
doc_qua = Xte[:, -1] - Xte[:, -12]
doc_toi = Yte[:, 2] - Xte[:, -1]
doi_chieu = (doc_qua * doc_toi < 0) & (np.abs(doc_toi) >= 0.06)
ket_doi_chieu = {"so_mau": int(doi_chieu.sum()),
                 **{ten: round(float(np.abs(P[ten][doi_chieu, 2] - Yte[doi_chieu, 2]).mean()), 4) for ten in P}}

# Thử dời toàn bộ test lên +5 °C: mô hình không phụ thuộc mức nhiệt phải cho sai số y hệt
Xs, Ys = Xte + DOI_NHIET, Yte + DOI_NHIET
P_doi = {"giu_nguyen": du_bao_giu_nguyen(Xs), "xu_huong": du_bao_xu_huong(Xs),
         "lstm_v1": du_bao_v1(Xs[:, -12:]), "lstm_v2": du_bao_v2(m, Xs[:, -L:], Gv2, co_gio)}
ket_doi = {ten: [round(float(x), 4) for x in mae(Ys, p)] for ten, p in P_doi.items()}

ket_qua = {"thang_chenh_lech": THANG, "chon_tren_validation": bang_chon,
           "duoc_chon": {k: tot[k] for k in ["bien_the", "lich_su", "L", "seed"]} | {"MAE_val_TB": round(tot["tb"], 4)},
           "test": {"so_mau": int(len(Xte)), "lich_su_mau": L_so_sanh, **ket_test},
           "diem_doi_chieu_60p": ket_doi_chieu,
           "test_doi_len_5_do_MAE_15_30_60": ket_doi}
with open(os.path.join(THU_MUC, "ket_qua_v2.json"), "w", encoding="utf-8") as f:
    json.dump(ket_qua, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in ket_qua.items() if k != "chon_tren_validation"}, ensure_ascii=False, indent=2))

# Lưu mô hình v2 được chọn + cấu hình để tích hợp
torch.save(m.state_dict(), os.path.join(THU_MUC, "lstm_nhiet_do_v2.pt"))
with open(os.path.join(THU_MUC, "cau_hinh_mo_hinh_v2.json"), "w", encoding="utf-8") as f:
    json.dump({"bien": "nhiet_do_nuoc", "don_vi": "°C", "buoc_phut": 5, "so_diem_lich_su": L,
               "lich_su": tot["lich_su"], "dau_vao_gio_trong_ngay": co_gio, "thang_chenh_lech": THANG,
               "thoi_han_phut": [h * 5 for h in THOI_HAN_BUOC], "so_nut_an": AN, "seed": tot["seed"],
               "dau_vao": "chênh lệch (x_i − x_cuối)/thang" + (" + sin/cos giờ trong ngày" if co_gio else ""),
               "dau_ra": "chênh lệch tương lai so với giá trị gần nhất, nhân thang",
               "nguon_huan_luyen": tom_tat["nguon"]}, f, ensure_ascii=False, indent=2)

# Biểu đồ: đoạn test dài nhất, dự báo trước 60 phút
doan = bang[bang["tap"] == "test"].groupby("ma_doan").size().idxmax()
d = bang[bang["ma_doan"] == doan]
v, tg = d["nhiet_do"].to_numpy(), d["thoi_gian"]
gio = (tg.dt.hour + tg.dt.minute / 60).to_numpy()
t = tg.to_numpy()
idx = np.arange(L_so_sanh - 1, len(v) - 12)
Xd = np.stack([v[i - L_so_sanh + 1:i + 1] for i in idx])
Gd = np.stack([gio[i - L_so_sanh + 1:i + 1] for i in idx])
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(t, v, color="#222", lw=1.4, label="Thực tế")
ax.plot(t[idx + 12], du_bao_v2(m, Xd[:, -L:], Gd[:, -L:], co_gio)[:, 2], color="#1a9e6a", lw=1.2, label="LSTM bản 2")
ax.plot(t[idx + 12], du_bao_v1(Xd[:, -12:])[:, 2], color="#7a5cc4", lw=0.9, alpha=0.8, label="LSTM bản 1")
ax.plot(t[idx + 12], du_bao_xu_huong(Xd)[:, 2], color="#d9822b", lw=0.9, ls="--", label="Xu hướng tuyến tính")
ax.set_ylabel("°C")
ax.set_title(f"Dự báo trước 60 phút – đoạn test dài nhất (LSTM bản 2: {tot['bien_the']}, lịch sử {tot['lich_su']})")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(THU_MUC, "du_bao_60p_v2.png"), dpi=110)
