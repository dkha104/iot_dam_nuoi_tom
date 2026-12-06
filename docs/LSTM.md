# LSTM nhiệt độ V5

Trang Phân tích có nút **Chạy dự báo LSTM** độc lập với baseline. API GET `/api/forecast/temp` áp dụng kiểm tra đăng nhập/host hiện có; chỉ đọc lịch sử nhiệt độ và chạy mô hình tại máy. Không ghi cảnh báo, không gửi RPC hoặc sửa cấu hình thiết bị.

Chọn V5 seed 17: seed đầu trong danh sách định trước đạt strict validation, không chọn theo test. V6–V8 chưa cải thiện cảnh báo ổn định nên không đưa các đầu cảnh báo đó vào vận hành. Chỉ cung cấp dự báo nhiệt độ thử nghiệm; không khẳng định đây là mô hình đã kiểm chứng ngoài ao thật. pH, độ đục và độ ẩm vẫn dùng chức năng hiện có.

Runtime: Python có torch và numpy. Có thể chỉ định `FORECAST_PYTHON` khi khởi động Node; trên máy hiện tại tự tìm môi trường miniconda `ddos_detection`. Không cần thư mục thí nghiệm lúc chạy: `ml/temperature_v5` chứa TorchScript, metadata SHA256 và bộ tính đặc trưng riêng.

Đầu vào: 61 trung vị phút đã hoàn tất liên tục đến đầu phút hiện tại. Không nội suy; từ chối phút thiếu, số đo ngoài [-10,80] hoặc chênh lệch trong phút >=0.5°C như tiền xử lý lúc train. Điều kiện cuối có thể từ chối biến cố thật; UI phải thể hiện không đủ điều kiện, không diễn giải thành an toàn. Dữ liệu 5 giây được gom thành trung vị phút. Dự báo +15/+30/+60 phút tính từ thời điểm đóng phút cuối.

Kết quả cache theo cửa sổ dữ liệu; chỉ một tiến trình inference tại một thời điểm, timeout20 giây. Tệp model được kiểm tra hash trước khi nạp. Không tự huấn luyện, không tự cài thư viện, không tự bật dịch vụ ngoài hệ thống.

Chạy lại `npm start` sau khi cập nhật để nạp route mới. Chế độ demo phải có dữ liệu phút đủ liên tục; không tạo giả dữ liệu còn thiếu chỉ để chạy mô hình. Kiểm thử chỉ dùng fixture/demo. Lỗi Python trả503; dữ liệu không đủ trả409.
