# Bước 1–2: kiểm kê và đánh giá chất lượng dữ liệu nhiệt độ (Aquaponic Fish Pond)
# Chạy: python3 -I kiem_ke.py <thư mục chứa 2 file CSV> <thư mục kết quả>
import sys
import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

thu_muc_du_lieu, thu_muc_ket_qua = sys.argv[1], sys.argv[2]
os.makedirs(thu_muc_ket_qua, exist_ok=True)
bao_cao = {}


def doc_file(ten):
    # encoding utf-8-sig để bỏ ký tự BOM ở đầu file thô
    df = pd.read_csv(os.path.join(thu_muc_du_lieu, ten), encoding="utf-8-sig")
    df["thoi_gian"] = pd.to_datetime(df["created_date"], format="%m/%d/%Y %H:%M")
    return df


for ten in ["pond_iot_2023_raw.csv", "pond_iot_2023.csv"]:
    df = doc_file(ten)
    t = df["water_temp"]
    so_khong_hop_le = int(pd.to_numeric(t, errors="coerce").isna().sum())
    thoi_gian = df["thoi_gian"].sort_values()
    khoang = thoi_gian.drop_duplicates().diff().dt.total_seconds().div(60).dropna()
    bao_cao[ten] = {
        "so_dong": len(df),
        "cot": list(df.columns[:5]),
        "bat_dau": str(thoi_gian.iloc[0]),
        "ket_thuc": str(thoi_gian.iloc[-1]),
        "so_phut_khac_nhau": int(thoi_gian.nunique()),
        "so_dong_trung_id": int(df["id"].duplicated().sum()),
        "so_dong_trung_hoan_toan": int(df.duplicated(subset=["created_date", "water_pH", "TDS", "water_temp"]).sum()),
        "nhiet_khong_hop_le": so_khong_hop_le,
        "nhiet_min": float(t.min()), "nhiet_max": float(t.max()),
        "nhiet_trung_binh": round(float(t.mean()), 3),
        "nhiet_phan_vi": {str(q): float(t.quantile(q)) for q in [0.001, 0.01, 0.5, 0.99, 0.999]},
        "so_dong_ngoai_15_40": int(((t < 15) | (t > 40)).sum()),
        "so_dong_ngoai_24_27": int(((t < 24) | (t > 27)).sum()),
        "trung_vi_so_dong_moi_phut": float(df.groupby("thoi_gian").size().median()),
        "khoang_cach_giua_cac_phut_co_du_lieu": {
            "trung_vi_phut": float(khoang.median()),
            "so_khoang_tren_10_phut": int((khoang > 10).sum()),
            "so_khoang_tren_60_phut": int((khoang > 60).sum()),
            "so_khoang_tren_6_gio": int((khoang > 360).sum()),
            "5_khoang_lon_nhat_gio": [round(x / 60, 1) for x in khoang.nlargest(5)],
        },
    }

# ---- Phân tích chi tiết trên bản THÔ ----
raw = doc_file("pond_iot_2023_raw.csv")
raw = raw[(raw["water_temp"] > 0) & (raw["water_temp"] < 50)]  # bỏ giá trị vô lý về vật lý (nếu có)

# Tổng hợp về 5 phút/điểm bằng trung vị (bền với nhiễu hơn trung bình)
chuoi = raw.set_index("thoi_gian")["water_temp"].resample("5min").median()
co_du_lieu = chuoi.notna()

# Tìm các đoạn liên tục (không có ô 5 phút nào trống quá 1 ô liên tiếp)
doan, bat_dau, so_o_trong = [], None, 0
for i, (ts, ok) in enumerate(co_du_lieu.items()):
    if ok:
        if bat_dau is None:
            bat_dau = ts
        cuoi = ts
        so_o_trong = 0
    else:
        so_o_trong += 1
        if bat_dau is not None and so_o_trong > 1:  # trống từ 10 phút trở lên thì cắt đoạn
            doan.append((bat_dau, cuoi))
            bat_dau = None
if bat_dau is not None:
    doan.append((bat_dau, cuoi))
doan_df = pd.DataFrame(doan, columns=["bat_dau", "ket_thuc"])
doan_df["so_gio"] = (doan_df["ket_thuc"] - doan_df["bat_dau"]).dt.total_seconds() / 3600 + 5 / 60
doan_df = doan_df.sort_values("so_gio", ascending=False)
doan_df.to_csv(os.path.join(thu_muc_ket_qua, "cac_doan_lien_tuc_5phut.csv"), index=False)

# Đoạn số đứng yên: cùng một giá trị nhiệt độ liên tiếp >= 2 giờ (24 ô 5 phút)
gt = chuoi.dropna()
nhom = (gt != gt.shift()).cumsum()
dung_yen = gt.groupby(nhom).agg(["size", "first"])
so_doan_dung_yen = int((dung_yen["size"] >= 24).sum())

# Biến động đột ngột: chênh lệch > 1 °C giữa 2 ô 5 phút liền nhau
chenh = chuoi.diff().abs()
bao_cao["tho_5_phut"] = {
    "tong_so_o_5_phut": int(len(chuoi)),
    "so_o_co_du_lieu": int(co_du_lieu.sum()),
    "ti_le_phu_%": round(100 * co_du_lieu.mean(), 1),
    "so_doan_lien_tuc": int(len(doan_df)),
    "so_doan_tu_6_gio": int((doan_df["so_gio"] >= 6).sum()),
    "so_doan_tu_24_gio": int((doan_df["so_gio"] >= 24).sum()),
    "tong_gio_trong_doan_tu_6_gio": round(float(doan_df.loc[doan_df["so_gio"] >= 6, "so_gio"].sum()), 1),
    "5_doan_dai_nhat": [
        {"bat_dau": str(r.bat_dau), "ket_thuc": str(r.ket_thuc), "so_gio": round(r.so_gio, 1)}
        for r in doan_df.head(5).itertuples()
    ],
    "so_doan_dung_yen_tu_2_gio": so_doan_dung_yen,
    "so_buoc_nhay_tren_1_do": int((chenh > 1).sum()),
    "buoc_nhay_lon_nhat": round(float(chenh.max()), 2),
}

# Số dòng mỗi ngày (để thấy ngày nào thiếu)
theo_ngay = raw.groupby(raw["thoi_gian"].dt.date).size()
bao_cao["tho_so_ngay_co_du_lieu"] = int(len(theo_ngay))
bao_cao["tho_so_ngay_lich"] = int((raw["thoi_gian"].max().normalize() - raw["thoi_gian"].min().normalize()).days + 1)

with open(os.path.join(thu_muc_ket_qua, "bao_cao_kiem_ke.json"), "w", encoding="utf-8") as f:
    json.dump(bao_cao, f, ensure_ascii=False, indent=2)
print(json.dumps(bao_cao, ensure_ascii=False, indent=2))

# ---- Biểu đồ ----
loc = doc_file("pond_iot_2023.csv")
loc_5 = loc.set_index("thoi_gian")["water_temp"].resample("5min").median()
fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].plot(chuoi.index, chuoi.values, lw=0.6, color="#2a7")
ax[0].set_title("Nhiệt độ nước – bản THÔ (trung vị 5 phút)")
ax[0].set_ylabel("°C")
ax[1].plot(loc_5.index, loc_5.values, lw=0.6, color="#27a")
ax[1].set_title("Nhiệt độ nước – bản ĐÃ LỌC (trung vị 5 phút)")
ax[1].set_ylabel("°C")
for a in ax:
    a.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(thu_muc_ket_qua, "nhiet_do_theo_thoi_gian.png"), dpi=110)
