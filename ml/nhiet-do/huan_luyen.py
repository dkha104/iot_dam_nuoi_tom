# Bước 5–6: Mô hình đối chứng + LSTM dự báo nhiệt độ nước, đánh giá trên tập test
# Chạy: python3 -I huan_luyen.py <thư mục kết quả của chuan_bi.py>
#
# Bài toán: từ L điểm nhiệt độ gần nhất (5 phút/điểm) dự báo nhiệt độ sau 15, 30, 60 phút.
# Mô hình so sánh trên CÙNG các thời điểm dự báo:
#   - "giu_nguyen": nhiệt độ tương lai = nhiệt độ gần nhất
#   - "xu_huong":   đường thẳng bình phương tối thiểu qua k điểm gần nhất, kéo dài ra tương lai
#   - "lstm":       1 lớp LSTM nhỏ + 1 lớp tuyến tính; học phần CHÊNH LỆCH so với giá trị gần nhất
import sys
import os
import json
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

THU_MUC = sys.argv[1]
THOI_HAN_BUOC = [3, 6, 12]            # 15, 30, 60 phút (mỗi bước 5 phút)
THOI_HAN_TEN = ["15 phút", "30 phút", "60 phút"]
CAC_LICH_SU = {"1 giờ": 12, "3 giờ": 36, "6 giờ": 72}
CAC_K_XU_HUONG = [6, 12, 24, 36]       # số điểm dùng để kẻ đường xu hướng (30 phút .. 3 giờ)
CAC_SEED = [1, 2, 3]
AN = 32                                # số nút ẩn LSTM
torch.set_num_threads(2)

bang = pd.read_csv(os.path.join(THU_MUC, "chuoi_nhiet_5phut.csv"), parse_dates=["thoi_gian"])
with open(os.path.join(THU_MUC, "tom_tat_chuan_bi.json"), encoding="utf-8") as f:
    tom_tat = json.load(f)
TB = tom_tat["chuan_hoa_tu_train"]["trung_binh"]
DLC = tom_tat["chuan_hoa_tu_train"]["do_lech_chuan"]


def tao_cua_so(tap, L):
    """Tạo mẫu (X: L điểm quá khứ, Y: 3 giá trị tương lai) trong từng đoạn, không vượt ranh giới đoạn/tập."""
    X, Y, T = [], [], []
    h_max = max(THOI_HAN_BUOC)
    for _, doan in bang[bang["tap"] == tap].groupby("ma_doan"):
        v = doan["nhiet_do"].to_numpy()
        t = doan["thoi_gian"].to_numpy()
        for i in range(L - 1, len(v) - h_max):
            X.append(v[i - L + 1:i + 1])
            Y.append([v[i + h] for h in THOI_HAN_BUOC])
            T.append(t[i])
    return np.array(X, dtype=np.float64), np.array(Y, dtype=np.float64), np.array(T)


def du_bao_giu_nguyen(X):
    return np.repeat(X[:, -1:], len(THOI_HAN_BUOC), axis=1)


def du_bao_xu_huong(X, k):
    # Kẻ đường thẳng qua k điểm cuối (trục x = 0..k-1), kéo dài tới k-1+h
    x = np.arange(k, dtype=np.float64)
    y = X[:, -k:]
    x_tb = x.mean()
    he_so = ((x - x_tb) * (y - y.mean(axis=1, keepdims=True))).sum(axis=1) / ((x - x_tb) ** 2).sum()
    chan = y.mean(axis=1) - he_so * x_tb
    return np.stack([chan + he_so * (k - 1 + h) for h in THOI_HAN_BUOC], axis=1)


def sai_so(Y, P):
    e = P - Y
    return {"MAE": np.abs(e).mean(axis=0), "RMSE": np.sqrt((e ** 2).mean(axis=0))}


class LSTMNhietDo(nn.Module):
    def __init__(self, an=AN):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=an, batch_first=True)
        self.ra = nn.Linear(an, len(THOI_HAN_BUOC))

    def forward(self, x):                 # x: (lô, L, 1) đã chuẩn hoá
        _, (h, _) = self.lstm(x)
        return self.ra(h[-1])             # chênh lệch so với giá trị gần nhất (đã chia DLC)


def sang_tensor(X):
    return torch.tensor(((X - TB) / DLC)[..., None], dtype=torch.float32)


def huan_luyen_lstm(Xtr, Ytr, Xva, Yva, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mo_hinh = LSTMNhietDo()
    toi_uu = torch.optim.Adam(mo_hinh.parameters(), lr=1e-3)
    ham_mat = nn.MSELoss()
    xtr, xva = sang_tensor(Xtr), sang_tensor(Xva)
    ytr = torch.tensor((Ytr - Xtr[:, -1:]) / DLC, dtype=torch.float32)
    yva = torch.tensor((Yva - Xva[:, -1:]) / DLC, dtype=torch.float32)
    tot_nhat, trang_thai_tot, kien_nhan, so_vong = 1e9, None, 0, 0
    for vong in range(300):
        mo_hinh.train()
        thu_tu = torch.randperm(len(xtr))
        for a in range(0, len(xtr), 128):
            chi_so = thu_tu[a:a + 128]
            toi_uu.zero_grad()
            mat = ham_mat(mo_hinh(xtr[chi_so]), ytr[chi_so])
            mat.backward()
            toi_uu.step()
        mo_hinh.eval()
        with torch.no_grad():
            mat_va = ham_mat(mo_hinh(xva), yva).item()
        if mat_va < tot_nhat - 1e-6:
            tot_nhat, trang_thai_tot, kien_nhan, so_vong = mat_va, copy.deepcopy(mo_hinh.state_dict()), 0, vong + 1
        else:
            kien_nhan += 1
            if kien_nhan >= 25:            # dừng sớm nếu 25 vòng không cải thiện
                break
    mo_hinh.load_state_dict(trang_thai_tot)
    return mo_hinh, so_vong


def du_bao_lstm(mo_hinh, X):
    mo_hinh.eval()
    with torch.no_grad():
        d = mo_hinh(sang_tensor(X)).numpy().astype(np.float64)
    return X[:, -1:] + d * DLC


ket_qua = {"chon_tren_validation": {}, "test": {}}
mo_hinh_cuoi = {}
for ten_ls, L in CAC_LICH_SU.items():
    Xtr, Ytr, _ = tao_cua_so("train", L)
    Xva, Yva, _ = tao_cua_so("val", L)
    # Chọn k của đường xu hướng trên validation (k không được vượt L)
    k_tot = min([k for k in CAC_K_XU_HUONG if k <= L],
                key=lambda k: sai_so(Yva, du_bao_xu_huong(Xva, k))["MAE"].mean())
    # Huấn luyện LSTM với 3 seed, lấy trung bình MAE validation để báo cáo độ ổn định
    cac_mo_hinh = []
    for s in CAC_SEED:
        m, vong = huan_luyen_lstm(Xtr, Ytr, Xva, Yva, s)
        cac_mo_hinh.append((sai_so(Yva, du_bao_lstm(m, Xva))["MAE"].mean(), s, vong, m))
    cac_mo_hinh.sort(key=lambda z: z[0])
    ket_qua["chon_tren_validation"][ten_ls] = {
        "so_mau_train": int(len(Xtr)), "so_mau_val": int(len(Xva)),
        "k_xu_huong": k_tot,
        "MAE_val_giu_nguyen": round(float(sai_so(Yva, du_bao_giu_nguyen(Xva))["MAE"].mean()), 4),
        "MAE_val_xu_huong": round(float(sai_so(Yva, du_bao_xu_huong(Xva, k_tot))["MAE"].mean()), 4),
        "MAE_val_lstm_theo_seed": {str(s): round(float(v), 4) for v, s, _, _ in cac_mo_hinh},
        "so_vong_theo_seed": {str(s): vong for _, s, vong, _ in cac_mo_hinh},
    }
    mo_hinh_cuoi[ten_ls] = (cac_mo_hinh[0][3], cac_mo_hinh[0][1], k_tot, L)
    print(ten_ls, json.dumps(ket_qua["chon_tren_validation"][ten_ls], ensure_ascii=False))

# Chọn độ dài lịch sử tốt nhất bằng MAE validation trung bình 3 seed (không nhìn test)
ls_tot = min(CAC_LICH_SU, key=lambda t: np.mean(list(ket_qua["chon_tren_validation"][t]["MAE_val_lstm_theo_seed"].values())))
ket_qua["lich_su_duoc_chon"] = ls_tot

# ---- Đánh giá trên TEST: mỗi độ dài lịch sử, 3 mô hình trên cùng thời điểm ----
for ten_ls, (m, seed, k, L) in mo_hinh_cuoi.items():
    Xte, Yte, Tte = tao_cua_so("test", L)
    P = {"giu_nguyen": du_bao_giu_nguyen(Xte), "xu_huong": du_bao_xu_huong(Xte, k), "lstm": du_bao_lstm(m, Xte)}
    muc = {"so_mau_test": int(len(Xte)), "seed_lstm": seed}
    for ten_mh, p in P.items():
        ss = sai_so(Yte, p)
        muc[ten_mh] = {th: {"MAE": round(float(ss["MAE"][j]), 4), "RMSE": round(float(ss["RMSE"][j]), 4)}
                       for j, th in enumerate(THOI_HAN_TEN)}
    # Phân nhóm theo mức biến động thực tế trong 60 phút tới (chia 3 nhóm bằng nhau theo phân vị)
    bien = np.abs(Yte[:, 2] - Xte[:, -1])
    q1, q2 = np.quantile(bien, [1 / 3, 2 / 3])
    nhom = {"on_dinh": bien <= q1, "trung_binh": (bien > q1) & (bien <= q2), "bien_dong": bien > q2}
    muc["theo_muc_bien_dong_60p"] = {
        "nguong_°C": [round(float(q1), 3), round(float(q2), 3)],
        **{ten_nhom: {ten_mh: round(float(np.abs(P[ten_mh][mask, 2] - Yte[mask, 2]).mean()), 4) for ten_mh in P}
           for ten_nhom, mask in nhom.items()},
    }
    # Gần ngưỡng cảnh báo dưới 26 °C của firmware (±0,5 °C)
    gan = np.abs(Xte[:, -1] - 26.0) <= 0.5
    muc["gan_26_do"] = {"so_mau": int(gan.sum()),
                        **({ten_mh: round(float(np.abs(P[ten_mh][gan, 2] - Yte[gan, 2]).mean()), 4) for ten_mh in P}
                           if gan.sum() else {})}
    ket_qua["test"][ten_ls] = muc

with open(os.path.join(THU_MUC, "ket_qua_danh_gia.json"), "w", encoding="utf-8") as f:
    json.dump(ket_qua, f, ensure_ascii=False, indent=2)
print(json.dumps(ket_qua["test"], ensure_ascii=False, indent=2))
print("Lịch sử được chọn:", ls_tot)

# ---- Lưu mô hình được chọn ----
m, seed, k, L = mo_hinh_cuoi[ls_tot]
torch.save(m.state_dict(), os.path.join(THU_MUC, "lstm_nhiet_do.pt"))
cau_hinh = {
    "bien": "nhiet_do_nuoc", "don_vi": "°C", "buoc_phut": 5, "so_diem_lich_su": L, "lich_su": ls_tot,
    "thoi_han_phut": [h * 5 for h in THOI_HAN_BUOC], "so_nut_an": AN, "seed": seed,
    "chuan_hoa": {"trung_binh": TB, "do_lech_chuan": DLC},
    "dau_ra": "chênh lệch so với giá trị gần nhất, chia do_lech_chuan",
    "nguon_huan_luyen": tom_tat["nguon"],
    "khoang_nhiet_train_°C": [tom_tat["theo_tap"]["train"]["nhiet_min"], tom_tat["theo_tap"]["train"]["nhiet_max"]],
}
with open(os.path.join(THU_MUC, "cau_hinh_mo_hinh.json"), "w", encoding="utf-8") as f:
    json.dump(cau_hinh, f, ensure_ascii=False, indent=2)

# ---- Biểu đồ minh hoạ dự báo 60 phút trên đoạn test dài nhất ----
doan_test = bang[bang["tap"] == "test"].groupby("ma_doan").size().idxmax()
d = bang[bang["ma_doan"] == doan_test]
v, t = d["nhiet_do"].to_numpy(), d["thoi_gian"].to_numpy()
idx = np.arange(L - 1, len(v) - 12)
Xd = np.stack([v[i - L + 1:i + 1] for i in idx])
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(t, v, color="#222", lw=1.4, label="Thực tế")
ax.plot(t[idx + 12], du_bao_lstm(m, Xd)[:, 2], color="#1a9e6a", lw=1.1, label="LSTM (dự báo trước 60 phút)")
ax.plot(t[idx + 12], du_bao_xu_huong(Xd, k)[:, 2], color="#d9822b", lw=0.9, ls="--", label=f"Xu hướng tuyến tính (k={k})")
ax.plot(t[idx + 12], du_bao_giu_nguyen(Xd)[:, 2], color="#888", lw=0.9, ls=":", label="Giữ nguyên giá trị gần nhất")
ax.set_ylabel("°C")
ax.set_title(f"Dự báo nhiệt độ trước 60 phút – đoạn test dài nhất (lịch sử {ls_tot})")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(THU_MUC, "du_bao_60p_doan_test.png"), dpi=110)
