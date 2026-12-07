# Bước 5 (tiếp): tinh chỉnh LSTM nhiệt độ – CHỈ dùng tập validation để chọn cấu hình
# Chạy: python3 -I tinh_chinh.py <thư mục kết quả của chuan_bi.py>
# Thay đổi so với lượt đầu: kiên nhẫn dừng sớm 40 vòng, giảm tốc độ học khi validation chững lại,
# giới hạn độ lớn gradient (ổn định hơn), thử số nút ẩn 16 / 32 / 64.
import sys
import os
import json
import copy
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

THU_MUC = sys.argv[1]
THOI_HAN_BUOC = [3, 6, 12]
CAC_LICH_SU = {"1 giờ": 12, "3 giờ": 36, "6 giờ": 72}
CAC_AN = [16, 32, 64]
CAC_SEED = [1, 2]
torch.set_num_threads(2)

bang = pd.read_csv(os.path.join(THU_MUC, "chuoi_nhiet_5phut.csv"), parse_dates=["thoi_gian"])
with open(os.path.join(THU_MUC, "tom_tat_chuan_bi.json"), encoding="utf-8") as f:
    tom_tat = json.load(f)
TB = tom_tat["chuan_hoa_tu_train"]["trung_binh"]
DLC = tom_tat["chuan_hoa_tu_train"]["do_lech_chuan"]


def tao_cua_so(tap, L):
    X, Y = [], []
    h_max = max(THOI_HAN_BUOC)
    for _, doan in bang[bang["tap"] == tap].groupby("ma_doan"):
        v = doan["nhiet_do"].to_numpy()
        for i in range(L - 1, len(v) - h_max):
            X.append(v[i - L + 1:i + 1])
            Y.append([v[i + h] for h in THOI_HAN_BUOC])
    return np.array(X, dtype=np.float64), np.array(Y, dtype=np.float64)


class LSTMNhietDo(nn.Module):
    def __init__(self, an):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=an, batch_first=True)
        self.ra = nn.Linear(an, len(THOI_HAN_BUOC))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.ra(h[-1])


def sang_tensor(X):
    return torch.tensor(((X - TB) / DLC)[..., None], dtype=torch.float32)


def huan_luyen(Xtr, Ytr, Xva, Yva, an, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = LSTMNhietDo(an)
    toi_uu = torch.optim.Adam(m.parameters(), lr=1e-3)
    lich = torch.optim.lr_scheduler.ReduceLROnPlateau(toi_uu, factor=0.5, patience=10)
    ham_mat = nn.MSELoss()
    xtr, xva = sang_tensor(Xtr), sang_tensor(Xva)
    ytr = torch.tensor((Ytr - Xtr[:, -1:]) / DLC, dtype=torch.float32)
    yva = torch.tensor((Yva - Xva[:, -1:]) / DLC, dtype=torch.float32)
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
    m.eval()
    with torch.no_grad():
        P = Xva[:, -1:] + m(xva).numpy().astype(np.float64) * DLC
    return m, float(np.abs(P - Yva).mean()), vong_tot


ket_qua = []
tot_nhat = None
for (ten_ls, L), an in itertools.product(CAC_LICH_SU.items(), CAC_AN):
    Xtr, Ytr = tao_cua_so("train", L)
    Xva, Yva = tao_cua_so("val", L)
    cac = [huan_luyen(Xtr, Ytr, Xva, Yva, an, s) + (s,) for s in CAC_SEED]
    mae_tb = float(np.mean([c[1] for c in cac]))
    dong = {"lich_su": ten_ls, "so_nut_an": an, "MAE_val_trung_binh": round(mae_tb, 4),
            "MAE_val_theo_seed": {str(c[3]): round(c[1], 4) for c in cac},
            "so_vong": {str(c[3]): c[2] for c in cac}}
    ket_qua.append(dong)
    print(json.dumps(dong, ensure_ascii=False), flush=True)
    if tot_nhat is None or mae_tb < tot_nhat[0]:
        tot_nhat_seed = min(cac, key=lambda c: c[1])
        tot_nhat = (mae_tb, ten_ls, L, an, tot_nhat_seed[3], tot_nhat_seed[0])

mae_tb, ten_ls, L, an, seed, m = tot_nhat
torch.save(m.state_dict(), os.path.join(THU_MUC, "lstm_tinh_chinh.pt"))
with open(os.path.join(THU_MUC, "ket_qua_tinh_chinh.json"), "w", encoding="utf-8") as f:
    json.dump({"cac_cau_hinh": ket_qua,
               "chon": {"lich_su": ten_ls, "so_diem_lich_su": L, "so_nut_an": an, "seed": seed,
                        "MAE_val_trung_binh": round(mae_tb, 4)}}, f, ensure_ascii=False, indent=2)
print("CHỌN:", ten_ls, "an =", an, "seed =", seed, "MAE val TB =", round(mae_tb, 4))
