# Dự báo pH bằng LSTM

Trong **Phân tích & dự báo**, thẻ **Dự báo pH bằng LSTM · thử nghiệm** chạy checkpoint đã huấn luyện; không cần bấm Huấn luyện baseline. Hồi quy tuyến tính vẫn có sẵn để so sánh. Luồng dự báo nhiệt độ được giữ nguyên.

`GET /api/forecast/ph` chỉ đọc lịch sử pH và chạy CPU tại máy chủ; áp dụng cùng kiểm tra host/PIN như các API khác. Không ghi dự báo vào DB, không phát cảnh báo và không gửi RPC. Chạy theo yêu cầu, cache theo ô cuối và toàn bộ đầu vào; dữ liệu đến muộn làm thay đổi đầu vào sẽ tính lại.

Đầu vào: 36 ô 5 phút hoàn tất trong 180 phút gần nhất. Mỗi ô là trung vị của các trung vị theo phút, cần ít nhất 4 phút có dữ liệu hợp lệ; không nội suy. Loại dữ liệu ngoài 0–14, chất lượng lỗi và nhiễu trong phút quá lớn. Thiếu ô, dữ liệu cũ hoặc truy vấn chạm giới hạn trả 409; lỗi Python/checkpoint trả 503. Mốc dự báo +15/+30/+60 phút tính từ cuối ô hoàn tất, không từ lúc nhấn nút. Kết quả ghi rõ thời gian và nguồn mô phỏng/thật.

Mô hình: `ml/ph_lstm/weights.pt`, sao chép nguyên vẹn từ `results_v2/models/ph_real_L180_seed17`. Lịch sử 180 phút được chọn trong thí nghiệm gốc; seed 17 có validation MAE thấp nhất trong ba seed của cấu hình đó (0.1501757281). Không chọn theo test, không huấn luyện lại. Checksum và scaler chỉ fit trên train được lưu tại `ml/ph_lstm/model.json`. Kiến trúc LSTM(1,32) → Linear(32,3), cộng giá trị chuẩn hóa cuối, sau đó giải chuẩn hóa. Bộ lọc cách ly hồi cứu của thí nghiệm không thể áp dụng nguyên xi khi chạy thời gian thực; kết quả vẫn là thử nghiệm, chưa được kiểm chứng tại ao thật.

Python dùng `FORECAST_PYTHON` hoặc cùng môi trường dự phòng với mô hình nhiệt độ; cần NumPy và PyTorch. Không tự cài môi trường.

Demo mặc định chỉ có một mẫu mỗi 5 phút nên sẽ báo thiếu độ phủ. Kiểm thử thành công dùng fixture đo theo phút, không nới điều kiện dữ liệu thật.

Kiểm chứng: `node --test tests/ph-forecast.test.js`; Python môi trường có PyTorch chạy `-B tests/test_ph_lstm.py`; `node scripts/ph-ui-check.cjs` (Playwright, có thể cung cấp `NODE_PATH` trỏ tới gói bundled). Để chạy toàn bộ Node suite và giữ ảnh camera: `node --require ./scripts/retain-test-artifacts.cjs --test --test-concurrency=1 tests/*.test.js`. Các ảnh và ảnh chụp màn hình được giữ lại.
