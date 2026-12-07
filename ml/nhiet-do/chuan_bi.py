# Bước 3–4: Chuẩn bị chuỗi thời gian nhiệt độ và chia tập theo thời gian
# Chạy: python3 -I chuan_bi.py <file pond_iot_2023_raw.csv> <thư mục kết quả>
#
# Quy trình (tái lập được, không sửa file gốc):
#   1. Đọc bản THÔ, bỏ giá trị vô lý về vật lý (<= 0 hoặc >= 50 °C).
#   2. Gộp về 5 phút/điểm bằng trung vị.
#   3. Cắt thành các đoạn liên tục: trống từ 2 ô 5 phút trở lên (>= 10 phút) thì cắt.
#      Trống đúng 1 ô (5 phút) bên trong đoạn thì nội suy tuyến tính 1 ô đó.
#   4. Chia train/validation/test 70/15/15 theo thứ tự thời gian (tính trên số điểm có dữ liệu).
#      Đoạn nào nằm vắt qua ranh giới thì bị cắt đôi tại ranh giới, để nhãn không vượt sang tập khác.
#   5. Lưu chuỗi đã xử lý ra CSV (cột: thoi_gian, nhiet_do, ma_doan, tap).
import sys
import os
import json
import pandas as pd
import numpy as np

BUOC_PHUT = 5            # khoảng lấy mẫu của mô hình
TI_LE = (0.70, 0.15, 0.15)


def doc_va_gop(duong_dan):
    df = pd.read_csv(duong_dan, encoding="utf-8-sig")
    df["thoi_gian"] = pd.to_datetime(df["created_date"], format="%m/%d/%Y %H:%M")
    df = df[(df["water_temp"] > 0) & (df["water_temp"] < 50)]
    return df.set_index("thoi_gian")["water_temp"].sort_index().resample(f"{BUOC_PHUT}min").median()


def tach_doan(chuoi):
    """Trả về danh sách các Series liên tục (đã nội suy các lỗ đúng 1 ô)."""
    co = chuoi.notna().to_numpy()
    cac_doan, bat_dau, i, n = [], None, 0, len(chuoi)
    while i < n:
        if co[i]:
            if bat_dau is None:
                bat_dau = i
            i += 1
            continue
        # đếm độ dài lỗ trống bắt đầu tại i
        j = i
        while j < n and not co[j]:
            j += 1
        do_dai_lo = j - i
        if bat_dau is not None and (do_dai_lo >= 2 or j == n):
            cac_doan.append((bat_dau, i - 1))
            bat_dau = None
        i = j
    if bat_dau is not None:
        cac_doan.append((bat_dau, n - 1))
    ket_qua, so_o_noi_suy = [], 0
    for a, b in cac_doan:
        s = chuoi.iloc[a:b + 1]
        so_o_noi_suy += int(s.isna().sum())
        ket_qua.append(s.interpolate(method="linear"))
    return ket_qua, so_o_noi_suy


def main():
    duong_dan, thu_muc = sys.argv[1], sys.argv[2]
    os.makedirs(thu_muc, exist_ok=True)
    chuoi = doc_va_gop(duong_dan)
    cac_doan, so_o_noi_suy = tach_doan(chuoi)

    # Ghép lại thành bảng dài, đánh mã đoạn
    bang = pd.concat(
        [pd.DataFrame({"thoi_gian": s.index, "nhiet_do": s.values, "ma_doan": k}) for k, s in enumerate(cac_doan)],
        ignore_index=True,
    )

    # Ranh giới thời gian theo tỉ lệ số điểm
    n = len(bang)
    moc_train = bang["thoi_gian"].iloc[int(n * TI_LE[0])]
    moc_val = bang["thoi_gian"].iloc[int(n * (TI_LE[0] + TI_LE[1]))]
    bang["tap"] = np.where(bang["thoi_gian"] < moc_train, "train",
                           np.where(bang["thoi_gian"] < moc_val, "val", "test"))
    # Cắt đoạn tại ranh giới tập: mã đoạn mới = (mã cũ, tập)
    bang["ma_doan"] = bang.groupby(["ma_doan", "tap"], sort=False).ngroup()

    bang.to_csv(os.path.join(thu_muc, "chuoi_nhiet_5phut.csv"), index=False)

    # Tham số chuẩn hoá – CHỈ học từ tập train
    train = bang.loc[bang["tap"] == "train", "nhiet_do"]
    chuan_hoa = {"trung_binh": float(train.mean()), "do_lech_chuan": float(train.std())}

    tom_tat = {
        "nguon": "Aquaponic Fish Pond v2, pond_iot_2023_raw.csv (Mendeley Data, DOI 10.17632/yd36bx6f8f.2, CC BY 4.0)",
        "buoc_phut": BUOC_PHUT,
        "so_diem": n,
        "so_o_noi_suy_1_o": so_o_noi_suy,
        "moc_bat_dau_val": str(moc_train),
        "moc_bat_dau_test": str(moc_val),
        "chuan_hoa_tu_train": chuan_hoa,
        "theo_tap": {},
    }
    for tap in ["train", "val", "test"]:
        con = bang[bang["tap"] == tap]
        dai = con.groupby("ma_doan").size()
        tom_tat["theo_tap"][tap] = {
            "so_diem": int(len(con)),
            "tu": str(con["thoi_gian"].min()), "den": str(con["thoi_gian"].max()),
            "so_doan": int(len(dai)),
            "nhiet_min": round(float(con["nhiet_do"].min()), 2),
            "nhiet_max": round(float(con["nhiet_do"].max()), 2),
        }
    with open(os.path.join(thu_muc, "tom_tat_chuan_bi.json"), "w", encoding="utf-8") as f:
        json.dump(tom_tat, f, ensure_ascii=False, indent=2)
    print(json.dumps(tom_tat, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
