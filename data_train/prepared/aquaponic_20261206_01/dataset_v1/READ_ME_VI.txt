KẾT QUẢ CHUẨN BỊ AQUAPONIC — GIAI ĐOẠN 1, 2, 3

Phạm vi: kiểm kê nguồn, đánh dấu chất lượng pH, chuẩn bị dữ liệu thật và chia tập.
Chưa sinh dữ liệu nhiệt độ, chưa huấn luyện, chưa tạo bộ phân loại sự kiện.

NGUỒN
C:\Users\Lenovo\Downloads\AoTom\aotomnexus\data_train\pond_iot_2023_raw.csv
C:\Users\Lenovo\Downloads\AoTom\aotomnexus\data_train\pond_iot_2023.csv
SHA-256 nguồn được ghi trong source_manifest.json và kiểm tra lại sau khi xuất.
Bản thô: 505,730 dòng; bản đã lọc: 118,286 dòng.
Khoảng thời gian gốc: 2023-01-26 10:38:00 đến 2023-03-22 17:53:00. CSV chỉ lưu đến phút, không rõ múi giờ.
TDS là tổng chất rắn hòa tan, không phải độ đục; không tạo cột độ đục từ TDS.

XỬ LÝ
Trung vị theo phút, rồi trung vị trong từng khung 5 phút. Nhãn timestamp là cuối khung [bin_start, timestamp).
Yêu cầu ít nhất 4/5 phút có quan sát. Không nội suy, không điền khoảng mất, không ép giá trị về khoảng tối ưu.
pH <6 hoặc >10: cách ly để xem xét ngữ cảnh, KHÔNG kết luận cảm biến hỏng hoặc pH nguy hiểm.
Đây là lựa chọn thận trọng cho thí nghiệm đầu tiên; các đoạn pH ngoài vùng này có thể là thật và có thể được duyệt lại ở phiên bản sau.
Giữ cả pH 6–6.5 và 8.5–10 nếu các kiểm tra khác đạt, không dùng bản lọc 6.5–8.5 làm nguồn train.
pH có mẫu ngoài 0–14, trung vị độ dao động trong phút >2, hoặc thay đổi tuyệt đối >=1/15 phút được cách ly.
Mức thay đổi >=0.5/15 phút là cờ thông tin, tự nó không loại dữ liệu.
Khoảng cách ly gồm 15 phút trước và 30 phút sau cờ nghi vấn. Đây là đánh dấu chất lượng hồi cứu, không phải đặc trưng dự báo thời gian thực.
Nhiệt độ: cách ly khung có chênh lệch trong cùng phút >=0.5°C; chỉ là nghi vấn, chưa khẳng định lỗi.
Các điểm và khoảng bị cách ly được giữ nguyên trong series_5min_with_quality.csv và các bảng review.
Tất cả nhãn nguyên nhân ở bảng review là unknown. accepted_candidate không đồng nghĩa đã xác minh ngoài thực địa.

KẾT QUẢ CHỌN MẪU
Nhiệt độ: {"accepted_candidate": 8936, "insufficient_coverage": 6991, "review_required": 1}
pH: {"insufficient_coverage": 6991, "accepted_candidate": 6283, "review_required": 2654}
Khoảng pH cần rà soát: 132; khoảng nhiệt độ cần rà soát: 2.
Mức pH cao/thấp và sự kiện nghi vấn bị cách ly làm tập test thiên về các đoạn được chấp nhận. Phải báo cáo phạm vi này khi đánh giá.

CHIA TẬP VÀ CỬA SỔ
70/15/15 theo lưới thời gian toàn nguồn; không chia ngẫu nhiên theo dòng.
{"train_last_bin_end": "2023-03-06 03:40:00", "validation_first_bin_end": "2023-03-06 03:45:00", "validation_last_bin_end": "2023-03-14 10:45:00", "test_first_bin_end": "2023-03-14 10:50:00"}
Lịch sử 60/180/360 phút; đầu ra ở +15/+30/+60 phút.
Toàn bộ đầu vào, các điểm trung gian đến đích xa nhất và các nhãn phải đủ dữ liệu, được chấp nhận và cùng phân vùng.
Không có dữ liệu nguyên gốc dùng chung giữa train/validation/test. Cửa sổ trong CÙNG tập được phép chồng lấn, không phải mẫu độc lập.
Scaler mean/std chỉ học từ các điểm được chấp nhận trong train của từng biến. Không cắt giá trị ngoài miền train.

     metric      split  lookback_minutes  windows
temperature      train                60     5145
temperature      train               180     4364
temperature      train               360     3375
temperature validation                60      613
temperature validation               180      488
temperature validation               360      409
temperature       test                60      414
temperature       test               180      264
temperature       test               360      146
         ph      train                60     3880
         ph      train               180     3049
         ph      train               360     2173
         ph validation                60      220
         ph validation               180      148
         ph validation               360       71
         ph       test                60      160
         ph       test               180      106
         ph       test               360       68

CÁCH DÙNG
window_inventory.csv liệt kê 18 tập NPZ. X có dạng [samples, lookback_points, 1]; y_raw và y_scaled có 3 cột theo thứ tự +15,+30,+60 phút.
NPZ có input_times/origin_times/target_times (chuỗi thời gian gốc không gán múi giờ), có thể đọc bằng numpy.load(..., allow_pickle=False).
Các file accepted_*.csv giữ session_id; không được nối qua session hoặc khoảng mất chỉ vì các dòng nằm cạnh nhau.
Không cần huấn luyện lại scaler trên validation/test. Hãy giữ test đóng khi tinh chỉnh mô hình.
Khi sinh dữ liệu nhiệt độ ở giai đoạn sau: chỉ lấy đoạn nền từ train, giữ các bản sinh có chung đoạn nền trong train; không ghi đè bộ dữ liệu thật này.

GIỚI HẠN PHÂN LOẠI BỐN TÌNH HUỐNG
Aquaponic không có độ đục, nhãn hóa chất, nhãn lỗi cảm biến hay nhãn biến thiên tự nhiên được xác nhận.
Không thể huấn luyện/kiểm chứng bộ phân loại 4 nguyên nhân chỉ bằng bộ này. Dữ liệu tự sinh hỗ trợ demo giả thuyết, không tạo bằng chứng thực địa.
Chuỗi 5 phút dùng cho dự báo không giữ được dạng xung 5–60 giây. Cần một nhánh nhận dạng khác dùng tín hiệu đồng bộ pH, độ đục và nhiệt độ gốc của nhóm (khoảng 5 giây/lần).
Với nhịp 5 giây không thể phân biệt chắc chắn bước nhảy dưới 1 giây, và timestamp Aquaponic chỉ đến phút không thể dùng làm bằng chứng thời gian dưới phút.
Độ đục hiện có thể dùng biến động tương đối theo thiết bị; không gọi % là NTU khi chưa có hiệu chuẩn.
Phải có nhãn 'không đủ bằng chứng/không rõ nguyên nhân'; không buộc mọi tín hiệu vào một trong bốn nguyên nhân.
Không tự gán pH=7 là lỗi; pH+độ đục cùng đổi không tự xác nhận đổ hóa chất; đuôi giảm không phải dấu hiệu độc quyền của hóa chất lỏng.
Nhiệt độ không nhất thiết giữ nguyên khi có hóa chất: một số quá trình hòa tan/phản ứng tỏa nhiệt. Không dùng các mốc thời gian trong ảnh như định luật chung.

Nguồn tham chiếu:
https://data.mendeley.com/datasets/yd36bx6f8f/2
https://www.kaggle.com/datasets/bobsis/small-aquaculture-fishpond
https://www.usgs.gov/water-science-school/science/turbidity-and-water
https://www.dfrobot.com/product-1782.html (ví dụ độ trễ cảm biến; không xác nhận đây là đầu dò của nhóm)
https://www.cdc.gov/niosh/npg/npgd0565.html (NaOH có thể tỏa nhiệt khi tiếp xúc nước)
