# Xuất LSTM nhiệt độ bản 2 ra JSON để web (Node.js thuần) tự chạy, không cần thư viện học máy.
# Chạy: python3 -I xuat_json.py <thư mục ket_qua> <file JSON đầu ra>
# File JSON gồm: cấu hình, trọng số, kết quả đánh giá, và 6 ca mẫu kèm kết quả PyTorch
# để bài kiểm thử JavaScript so khớp (sai lệch phải < 1e-4 °C).
import sys
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

THU_MUC, DAU_RA = sys.argv[1], sys.argv[2]
cau_hinh = json.load(open(os.path.join(THU_MUC, "cau_hinh_mo_hinh_v2.json"), encoding="utf-8"))
ket_qua = json.load(open(os.path.join(THU_MUC, "ket_qua_v2.json"), encoding="utf-8"))
AN, L, THANG = cau_hinh["so_nut_an"], cau_hinh["so_diem_lich_su"], cau_hinh["thang_chenh_lech"]


class LSTMNhietDoV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=AN, batch_first=True)
        self.ra = nn.Linear(AN, 3)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.ra(h[-1])


m = LSTMNhietDoV2()
m.load_state_dict(torch.load(os.path.join(THU_MUC, "lstm_nhiet_do_v2.pt")))
m.eval()
sd = {k: v.double().numpy().tolist() for k, v in m.state_dict().items()}


def du_bao(gia_tri, gio):
    w, g = np.asarray(gia_tri, dtype=np.float64), np.asarray(gio, dtype=np.float64)
    goc = 2 * np.pi * g / 24
    x = torch.tensor(np.stack([(w - w[-1]) / THANG, np.sin(goc), np.cos(goc)], 1)[None], dtype=torch.float32)
    with torch.no_grad():
        return (w[-1] + m(x).numpy()[0].astype(np.float64) * THANG).tolist()


# 6 ca mẫu lấy đều từ tập test (dữ liệu thật) + 1 ca dời +5 °C để kiểm tra không phụ thuộc mức nhiệt
bang = pd.read_csv(os.path.join(THU_MUC, "chuoi_nhiet_5phut.csv"), parse_dates=["thoi_gian"])
cac_ca = []
for _, d in bang[bang["tap"] == "test"].groupby("ma_doan"):
    if len(d) >= L:
        v = d["nhiet_do"].to_numpy()[:L]
        gio = (d["thoi_gian"].dt.hour + d["thoi_gian"].dt.minute / 60).to_numpy()[:L]
        cac_ca.append({"gia_tri": [round(float(x), 4) for x in v], "gio": [float(x) for x in gio]})
cac_ca = cac_ca[:5]
cac_ca.append({"gia_tri": [round(x + 5, 4) for x in cac_ca[0]["gia_tri"]], "gio": cac_ca[0]["gio"]})
for ca in cac_ca:
    ca["ky_vong"] = du_bao(ca["gia_tri"], ca["gio"])

test = ket_qua["test"]
dau_ra = {
    "ten": "lstm-nhiet-do-v2",
    "phien_ban": 2,
    "mo_ta": "LSTM 1 lớp dự báo nhiệt độ nước sau 15/30/60 phút. Đầu vào mỗi bước: (x_i − x_cuối)/thang, sin và cos giờ trong ngày (giờ Việt Nam).",
    "nguon_huan_luyen": cau_hinh["nguon_huan_luyen"],
    "buoc_phut": cau_hinh["buoc_phut"],
    "so_diem_lich_su": L,
    "thoi_han_phut": cau_hinh["thoi_han_phut"],
    "thang_chenh_lech": THANG,
    "mui_gio_lech_utc_gio": 7,
    "so_nut_an": AN,
    "thu_tu_cong": "i, f, g, o (theo PyTorch)",
    "trong_so": {
        "W_ih": sd["lstm.weight_ih_l0"], "W_hh": sd["lstm.weight_hh_l0"],
        "b_ih": sd["lstm.bias_ih_l0"], "b_hh": sd["lstm.bias_hh_l0"],
        "W_ra": sd["ra.weight"], "b_ra": sd["ra.bias"],
    },
    "danh_gia_test": {
        "so_mau": test["so_mau"],
        "khoang_thoi_gian": "10/03–22/03/2023 (dữ liệu nguồn)",
        "MAE_lstm_15_30_60": [test["lstm_v2"][k]["MAE"] for k in ["15 phút", "30 phút", "60 phút"]],
        "MAE_xu_huong_15_30_60": [test["xu_huong"][k]["MAE"] for k in ["15 phút", "30 phút", "60 phút"]],
        "MAE_giu_nguyen_15_30_60": [test["giu_nguyen"][k]["MAE"] for k in ["15 phút", "30 phút", "60 phút"]],
    },
    "gioi_han": "Học từ ao cá aquaponic ở Indonesia (21,6–27,2 °C). Chưa kiểm chứng trên ao tôm thật. Không dùng để tự động điều khiển.",
    "ca_kiem_tra": cac_ca,
}
with open(DAU_RA, "w", encoding="utf-8") as f:
    json.dump(dau_ra, f, ensure_ascii=False)
print("Đã ghi", DAU_RA, os.path.getsize(DAU_RA), "byte;", len(cac_ca), "ca kiểm tra")
print([[round(x, 4) for x in c["ky_vong"]] for c in cac_ca])
