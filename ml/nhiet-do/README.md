# Dự báo nhiệt độ nước bằng LSTM

Thư mục này chứa toàn bộ script để **huấn luyện lại** mô hình. Web không cần chạy các script này. Web chỉ đọc file đã xuất sẵn `models/lstm-nhiet-do-v2.json`, và bộ chạy JavaScript nằm ở `src/lstm.js`.

## Dữ liệu
- **Nguồn:** Aquaponic Fish Pond, phiên bản 2. Mendeley Data, DOI 10.17632/yd36bx6f8f.2, giấy phép CC BY 4.0 (Boby Siswanto và cộng sự, Bina Nusantara University).
- **Tải về:** vào https://data.mendeley.com/datasets/yd36bx6f8f/2, bấm **Download All**, rồi giải nén.
- **File dùng:** `pond_iot_2023_raw.csv` (bản thô). Bản đã lọc đã mất hết các giá trị dưới 24 °C nên không dùng.
- File CSV **không** được đưa lên GitHub. Ai muốn chạy lại thì tự tải về.

## Thứ tự chạy
Mở PowerShell trong thư mục `ml\nhiet-do`, rồi chạy lần lượt các lệnh dưới đây. Mỗi lần mở cửa sổ mới thì cài thư viện một lần trước: `pip install -r requirements.txt`.

```powershell
# 1–2. Kiểm kê, đánh giá chất lượng (kết quả vào thư mục ket_qua_kiem_ke)
python kiem_ke.py "<thư mục chứa 2 file CSV>" ket_qua_kiem_ke
# 3–4. Gộp 5 phút, cắt đoạn, chia train/val/test 70/15/15 theo thời gian
python chuan_bi.py "<thư mục CSV>\pond_iot_2023_raw.csv" ket_qua
# 5–6. Bản 1: đối chứng + LSTM đầu vào giá trị tuyệt đối (cần cho bước so sánh ở bản 2)
python huan_luyen.py ket_qua
python tinh_chinh.py ket_qua
# Bản 2 (mô hình đang dùng): chênh lệch + giờ trong ngày, chọn cấu hình trên validation
python huan_luyen_v2.py ket_qua
# Xuất trọng số ra JSON cho web
python xuat_json.py ket_qua ..\..\models\lstm-nhiet-do-v2.json
```

Sau khi xuất JSON, chạy `npm test` ở thư mục gốc `Web`. Bài `tests/lstm.test.js` sẽ kiểm tra kết quả của JavaScript có khớp PyTorch không.

## Kết quả (tập test 10/03–22/03/2023, 457 mẫu)
Sai số tuyệt đối trung bình (MAE), đơn vị °C:

| Mô hình | 15 phút | 30 phút | 60 phút |
|---|---|---|---|
| Giữ nguyên giá trị gần nhất | 0,029 | 0,059 | 0,120 |
| Xu hướng tuyến tính (1 giờ) | 0,024 | 0,031 | 0,059 |
| LSTM bản 1 (giá trị tuyệt đối) | 0,029 | 0,028 | 0,056 |
| **LSTM bản 2 (chênh lệch + giờ)** | **0,020** | **0,023** | **0,036** |

**Thử dời toàn bộ tập test lên +5 °C:** sai số của bản 2 không đổi, còn bản 1 sai tới 1,57 °C ở mốc 60 phút. Kết quả này cho thấy bản 2 không phụ thuộc mức nhiệt tuyệt đối.

## Giới hạn
- Dữ liệu học lấy từ ao cá aquaponic ở Indonesia (21,6–27,2 °C), chưa kiểm chứng trên ao tôm càng xanh thật.
- Mô hình cần đủ 6 giờ dữ liệu liên tục (5 phút/điểm). Khi chưa đủ, web dùng xu hướng tuyến tính 1 giờ làm dự phòng.
- Kết quả huấn luyện có thể lệch rất nhỏ giữa các máy do khác phiên bản thư viện.
- Dự báo chỉ để tham khảo, **không** dùng để tự động bật/tắt bơm, quạt.
