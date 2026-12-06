"""Read-only recomputation of saved predictions; write new review artifacts."""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'fresh_validation_v3_20261206'
p=pd.read_csv(OUT/'predictions.csv')
m=pd.read_csv(OUT/'metrics_per_seed.csv')
cases=pd.read_csv(OUT/'cases.csv')
data=np.load(OUT/'fresh_cases.npz')
assert len(cases)==4000 and cases.case_id.is_unique
checks=0
for row in m.itertuples():
    q=p[(p.version==row.version)&(p.seed==row.seed)&(p.family==row.family)]
    first=q[q.horizon==15]
    assert len(first)==400
    truth=first.true_event.to_numpy(bool)
    alarm=first.predicted.to_numpy()-first.observed_origin.to_numpy()>=.5
    assert np.array_equal(alarm,first.forecast_event.to_numpy(bool))
    counts=[int((truth&alarm).sum()),int((truth&~alarm).sum()),int((~truth&alarm).sum()),int((~truth&~alarm).sum())]
    assert counts==[row.tp,row.fn,row.fp,row.tn]
    assert abs(np.abs(q.predicted-q.actual).mean()-row.mae)<2e-6
    for j,h in enumerate([15,30,60]):
        z=q[q.horizon==h]
        assert abs(np.abs(z.predicted-z.actual).mean()-getattr(row,f'mae_{h}'))<2e-6
        indices=cases.set_index('case_id').loc[z.case_id].index
        ix=cases.index[cases.family==row.family]
        np.testing.assert_allclose(z.actual.to_numpy(),data['y_raw'][ix,j],rtol=0,atol=2e-6)
    checks+=1
lock=json.loads((OUT/'LOCK_BEFORE_EVALUATION.json').read_text())
for file,h in lock['sha256'].items(): assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h
for seed in [17,29,43]:
    for version in ['guarded_v2','guarded_v3']:
        saved=OUT/f'{version}_{seed}.pt'
        source=ROOT/version/'models'/f'gate15_seed{seed}'/'strict.pt'
        assert hashlib.sha256(saved.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest()

labels={'natural_diurnal':'Dao động ngày đêm','natural_gate_crossing':'Tăng tự nhiên vượt cổng',
        'sensor_spike':'Xung nhiễu cảm biến','sensor_drift':'Trôi cảm biến','sensor_stuck':'Cảm biến đứng giá trị',
        'sigmoid_heating':'Tăng dạng chữ S','two_stage_heating':'Tăng hai giai đoạn',
        'oscillating_heating':'Tăng kèm dao động','early_onset':'Mới tăng 1–5 phút',
        'unobservable_future_onset':'Tăng bắt đầu sau thời điểm dự báo'}
mean=m.groupby(['family','version']).mean(numeric_only=True)
lines=['KIỂM CHỨNG MỚI CHO V3 ĐÃ KHÓA — 06/12/2026',
       'Kết luận: V3 chưa đạt mục tiêu tổng quát trên bộ mô phỏng mới. Không train lại, không đổi gate/checkpoint, không tích hợp.',
       'Khóa trước đánh giá: gate 0.15°C/15 phút đã quan sát; sự kiện tăng thật >=0.5°C trong 15 phút tiếp theo; ba seed 17/29/43; dùng strict.pt. Hash nguồn và bản sao checkpoint được kiểm tra sau đánh giá.',
       'Bộ mới: 4.000 trường hợp, 10 họ x 400, RNG 782196431. Nền nhiệt mô phỏng độc lập 22–32°C với dao động ngày đêm và nhiễu đo; không dùng cửa sổ train/validation/test cũ. Đây là stress test tổng hợp mới, KHÔNG phải dữ liệu ao thật mới hoặc phân bố thực địa đã hiệu chuẩn.',
       'Tiêu chí đã khóa: recall >=80%, FPR <=10%, MAE bình thường không cao hơn teacher. Chấm từng họ và từng seed; không gộp thành một con số phụ thuộc tỷ lệ họ tự chọn.',
       'Nhãn sự kiện lấy từ nhiệt độ tiềm ẩn thật của mô phỏng. Cảnh báo lấy từ dự báo trừ giá trị đo hiện tại, đúng đầu ra mô hình. MAE tính so với nhiệt độ thật, không coi trôi cảm biến là biến cố nhiệt thật.',
       'Bảng: số ca dương/âm mỗi seed; recall/FPR/MAE là trung bình 3 seed. Dấu — nghĩa là không có mẫu để tính, không phải 0%.',
       'Kịch bản | dương/âm | recall V3 | FPR V3 | MAE V3 / teacher (°C)']
def pct(v): return '—' if pd.isna(v) else f'{v*100:.2f}%'
for family,label in labels.items():
    a=mean.loc[(family,'guarded_v3')]; b=mean.loc[(family,'teacher')]
    lines.append(f'{label} | {int(a.tp+a.fn)}/{int(a.fp+a.tn)} | {pct(a.recall)} | {pct(a.fpr)} | {a.mae:.5f} / {b.mae:.5f}')
lines += ['','NHẬN ĐỊNH',
          '1. Dao động ngày đêm: cổng tắt toàn bộ, dự báo V3 khớp teacher. Tăng tự nhiên vượt cổng: FPR 0%, MAE V3 thấp hơn teacher trên họ đã tạo; chưa chứng minh bảo đảm chung.',
          '2. Trôi cảm biến: báo sai giảm so với V2, nhưng sai số nhiệt độ thật vẫn tăng so với teacher. Giảm số cảnh báo không đồng nghĩa dự báo nhiệt chính xác hơn. Mô hình hiện tại chưa có cơ chế xác định lỗi cảm biến.',
          '3. Các dạng tăng chữ S, hai giai đoạn, tăng kèm dao động chưa đạt recall 80%. FPR ở các ca âm cao; riêng hai giai đoạn chỉ có 9 ca âm/seed, dao động chỉ 13, nên tỷ lệ có độ bất định lớn. Ba seed dùng cùng 400 ca, không phải 1.200 trường hợp độc lập.',
          '4. Mới tăng 1–5 phút: recall thấp, cho thấy mô hình phụ thuộc dấu hiệu tăng đã kéo dài. Trường hợp bắt đầu tăng sau thời điểm dự báo là kiểm tra giới hạn thông tin, không nên yêu cầu mô hình một biến đoán được tác động chưa có dấu hiệu.',
          '5. Các đường tăng tuyến tính kéo dài có thể làm nhiệt tăng nhiều trong giờ tới; đây là stress giả định, không khẳng định xác suất hay tính phổ biến trong ao. Không dùng các số liệu này để đặt ngưỡng vận hành.',
          '6. Không chọn lại seed hoặc policy theo kết quả mới. Nếu dùng bộ này để cải tiến tiếp, nó trở thành bộ phát triển và cần một bộ kiểm chứng khác.',
          '',f'KIỂM CHỨNG: tính lại {checks} nhóm chỉ số từ file dự báo; đối chiếu nhãn/đích lưu; hash nguồn/checkpoint không đổi; bộ sinh tái lập chính xác; dự báo cổng tắt trùng teacher. Xem verification.json và review_verification.json.',
          'Không sửa/xóa dữ liệu hay kết quả cũ. Bản kiểm chứng dùng script mới và thư mục mới. Không có dữ liệu thực địa mới; chưa tích hợp.']
with (OUT/'BAO_CAO_KIEM_CHUNG_V3.txt').open('x',encoding='utf-8') as f: f.write('\n\n'.join(lines))
with (OUT/'review_verification.json').open('x') as f: json.dump({'metric_groups_recomputed':checks,'hashes_unchanged':True,'checkpoint_copies_verified':True},f,indent=2)
manifest={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in OUT.iterdir() if q.is_file()}
with (OUT/'manifest.json').open('x') as f: json.dump(manifest,f,indent=2)
print('\n'.join(lines[7:18]))
print('Verified',checks,'metric groups; report saved.')
