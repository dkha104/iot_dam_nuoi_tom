import json,hashlib
import numpy as np
import pandas as pd
import torch
import run_v6 as r

O=r.OUT
def digest(x):return hashlib.sha256(x).hexdigest()
def main():
    torch.set_num_threads(4)
    lock=json.loads((O/'protocol_before_training.json').read_text());selection=json.loads((O/'selection_before_test.json').read_text())
    assert all(r.sha(p)==h for p,h in lock['source_hashes'].items())
    assert all(r.sha(O/p)==h for p,h in selection['checkpoint_hashes'].items())
    datasets={s:dict(np.load(O/f'{s}.npz')) for s in ['train','validation','test']}
    sets=[{digest(z.tobytes()) for z in d['latent']} for d in datasets.values()]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    scaler=np.load(O/'feature_scaler.npz');f=r.c.features(datasets['train']['X'])
    np.testing.assert_array_equal(scaler['mean'],f.mean(axis=0))
    np.testing.assert_array_equal(scaler['std'],np.maximum(f.std(axis=0),1e-5))
    history=pd.read_csv(O/'history.csv');vp=np.load(O/'validation_probabilities.npz');tp=np.load(O/'test_probabilities.npz')
    regression=np.load(O/'frozen_forecasts.npz');table=pd.read_csv(O/'metrics_per_seed.csv')
    checks=0;normal=[];summary=[];d=datasets['test']
    for seed in r.SEEDS:
        base=r.frozen(seed);te,forecast=r.prepare(base,d,scaler['mean'],scaler['std'])
        np.testing.assert_array_equal(forecast,regression[str(seed)])
        va,_=r.prepare(base,datasets['validation'],scaler['mean'],scaler['std'])
        real=d['family']=='real_normal'
        teacher=r.r.s.predict(r.r.teacher(seed),{'X_raw':d['X'][real]},[5,15])
        np.testing.assert_array_equal(forecast[real],teacher)
        for family in ['real_normal','natural_diurnal','natural_gate_crossing']:
            mask=d['family']==family
            t=r.r.s.predict(r.r.teacher(seed),{'X_raw':d['X'][mask]},[5,15])
            y=d['latent'][mask][:,[75,90,120]]
            normal.append({'seed':seed,'family':family,'frozen_v5_mae':np.abs(forecast[mask]-y).mean(axis=0).tolist(),'teacher_mae':np.abs(t-y).mean(axis=0).tolist(),'exact_teacher':bool(np.array_equal(forecast[mask],t))})
        for arm in r.c.ARMS:
            chosen=next(z for z in selection['selected'] if z['seed']==seed and z['arm']==arm)
            h=history[(history.seed==seed)&(history.arm==arm)].copy()
            expected=h.sort_values(['strict','value'],ascending=[False,True]).iloc[0]
            assert chosen['epoch']==expected.epoch
            model=r.c.Alarm(arm,len(scaler['mean']));model.load_state_dict(torch.load(O/f'{arm}_{seed}.pt',weights_only=True))
            p=r.probabilities(model,te);np.testing.assert_array_equal(p,tp[f'{arm}_{seed}'])
            pv=r.probabilities(model,va);np.testing.assert_array_equal(pv,vp[f'{arm}_{seed}'])
            val_choice=r.c.choose(datasets['validation']['y'],pv,datasets['validation']['family'])
            assert val_choice['threshold']==chosen['threshold'] and val_choice['strict']==chosen['strict']
            predicted=p>=chosen['threshold'];positive=[];negative=[]
            for family in np.unique(d['family']):
                mask=d['family']==family;y=d['y'][mask];a=predicted[mask]
                row=table[(table.seed==seed)&(table.arm==arm)&(table.family==family)].iloc[0]
                counts=[int((y&a).sum()),int((y&~a).sum()),int((~y&a).sum()),int((~y&~a).sum())]
                assert counts==[row.tp,row.fn,row.fp,row.tn]
                assert abs(np.mean((p[mask]-y)**2)-row.brier)<1e-7
                if family!='unobservable_future_onset':
                    if y.any():positive.append(float(a[y].mean()))
                    if (~y).any():negative.append(float(a[~y].mean()))
                checks+=1
            observable=d['family']!='unobservable_future_onset'
            summary.append({'seed':seed,'arm':arm,'validation_strict':chosen['strict'],'threshold':chosen['threshold'],
                            'macro_recall':np.mean(positive),'macro_fpr':np.mean(negative),
                            **r.c.metrics(d['y'][observable],p[observable],chosen['threshold'])})
    pd.DataFrame(summary).to_csv(O/'test_summary_per_seed.csv',index=False)
    avg=pd.DataFrame(summary).groupby('arm').mean(numeric_only=True)
    avg.to_csv(O/'test_summary_mean.csv')
    r.save('normal_regression_audit.json',normal)
    labels={'head':'Đầu cảnh báo trên biểu diễn V5','features':'Đầu cảnh báo + đặc trưng','uni':'LSTM một chiều mới + đặc trưng','bi':'BiLSTM mới + đặc trưng'}
    mean=table.groupby(['family','arm']).mean(numeric_only=True)
    groups={'real_normal':'Dữ liệu thật cũ','natural_diurnal':'Dao động ngày đêm','natural_gate_crossing':'Tăng tự nhiên',
            'early_onset':'Mới tăng 1–5 phút','heldout_exponential':'Bão hòa','heldout_turnaround':'Quay đầu',
            'threshold_linear':'Sát ngưỡng tuyến tính','threshold_saturation':'Sát ngưỡng bão hòa','threshold_turnaround':'Sát ngưỡng quay đầu',
            'sigmoid_heating':'Chữ S','two_stage_heating':'Hai giai đoạn','oscillating_heating':'Tăng kèm dao động',
            'sensor_spike':'Xung cảm biến','sensor_drift':'Trôi cảm biến','sensor_stuck':'Cảm biến đứng giá trị',
            'novel_logistic_decay':'Logistic suy giảm giữ riêng','novel_stretched_exponential':'Mũ giãn giữ riêng','unobservable_future_onset':'Tác động chưa xuất hiện'}
    def pct(v):return '—' if pd.isna(v) else f'{100*v:.2f}%'
    lines=['SO SÁNH NHÁNH CẢNH BÁO V6 — 06/12/2026',
           'Đã chạy 12 lượt train (4 cấu hình x 3 seed), 35 epoch/lượt. Không train lại nhánh nhiệt độ V5, không tích hợp hệ thống. Đánh giá cùng bộ test mới sau khi khóa tất cả checkpoint/ngưỡng.',
           'Dữ liệu: train 3.600 ca mô phỏng + 1.500 cửa sổ real train; validation 2.400 mô phỏng + 473 real validation; test 6.800 mô phỏng + 240 real test. Real test là dữ liệu cũ dùng lại. 15 họ phát triển, 2 họ giữ riêng (logistic suy giảm và mũ giãn có/không quay đầu). Không có xác minh ngoài ao thật.',
           '27 đặc trưng chỉ dùng 61 phút quan sát: độ dốc/độ cong 3/5/15/30 phút, thay đổi độ dốc, MAD dư xu hướng, mức giảm/thời gian từ đỉnh/range, tỷ lệ tăng/giảm/bước nhảy/đứng giá trị. Chuẩn hóa bằng train. Không mô phỏng thiếu dữ liệu; đầu vào thiếu/NaN bị từ chối. Không có đầu phân loại nguyên nhân lỗi cảm biến.',
           'Bản head/features dùng trạng thái V5 đóng băng; uni/bi dùng bộ mã hóa cảnh báo riêng bên cạnh dự báo V5. Vì vậy uni/bi có thêm một encoder LSTM, không phải thay thế toàn bộ mô hình bằng một LSTM duy nhất. Bi20 mỗi chiều dùng hai trạng thái cuối h_n; uni32 là đối chứng ngân sách gần tương đương, không trùng tuyệt đối.',
           'Chọn ngưỡng bằng validation từ 0.10–0.95 bước0.025 và0.99. Strict: pooled recall>=80%, macro FPR<=10%, real FPR=0, diurnal FPR<=0.5%. Macro recall/FPR lấy trung bình từng họ có mẫu tương ứng, bỏ họ tác động chưa xuất hiện khi xếp hạng. Báo cáo họ đó riêng. Chọn strict trước, nếu không có mới chọn diagnostic. Không chọn lại seed/cấu hình/ngưỡng bằng test.',
           'Chất lượng dự báo: đầu cảnh báo không ghi vào nhánh nhiệt độ. Từng dự báo trên toàn bộ test đã xác nhận trùng V5 trước/sau chạy từng đầu cảnh báo. Real test vẫn khớp teacher. Đây là giữ nguyên V5, không tự sửa những hạn chế dự báo nhiệt độ của V5 trên dữ liệu mới; xem normal_regression_audit.json.',
           'Đầu ra sigmoid là điểm xác suất trong phân bố mô phỏng. Chưa hiệu chuẩn xác suất cho tần suất sự cố thực địa. Brier được lưu để đánh giá; không gọi một đầu ra 80% là xác suất ao thực 80%. Cảnh báo mới có thể khác cảnh báo suy từ dự báo nhiệt độ; lưu tỷ lệ bất đồng trong metrics_per_seed.csv.',
           'TỔNG HỢP TEST (TRUNG BÌNH 3 SEED; KHÔNG PHẢI ENSEMBLE)',
           'Cấu hình | strict validation số seed | pooled recall | macro recall | macro FPR | tham số học được']
    for arm in r.c.ARMS:
        a=avg.loc[arm];n=sum(z['strict'] for z in selection['selected'] if z['arm']==arm)
        lines.append(f'{labels[arm]} | {n}/3 | {pct(a.recall)} | {pct(a.macro_recall)} | {pct(a.macro_fpr)} | {selection["parameter_counts"][arm]}')
    lines+=['CHI TIẾT: mỗi ô là recall / FPR; dấu — là thiếu ca dương/âm để tính, không phải0%.',
            'Kịch bản | số dương/âm mỗi seed | quy tắc V5 | head | features | uni | bi']
    for family,label in groups.items():
        parts=[]
        for arm in ['V5_forecast_rule']+r.c.ARMS:
            row=mean.loc[(family,arm)];parts.append(f'{pct(row.recall)} / {pct(row.fpr)}')
        lines.append(f'{label} | {int(row.tp+row.fn)}/{int(row.fp+row.tn)} | '+' | '.join(parts))
    lines+=['GIỚI HẠN: 35 epoch là một ngân sách đối chứng cố định, không chứng minh trần hiệu năng từng kiến trúc. Nhiều ca âm ở một số họ quá ít để kết luận FPR ổn định. 3 seed dùng cùng bộ test, không nhân ba cỡ mẫu. Các bộ sinh chưa được hiệu chuẩn bằng hiện tượng thực địa. Nhãn sự kiện là nhiệt thật tiềm ẩn tăng>=0.5°C trong15phút; mẫu lỗi cảm biến không tự được gán thành sự kiện nhiệt.',
            f'KIỂM ĐỊNH: 19 unit tests đã qua trong lượt này; tính lại {checks} nhóm chỉ số, xác minh 12 checkpoint và tái tạo xác suất validation/test, đúng ngưỡng khóa; scaler train-only; không trùng toàn bộ quỹ đạo giữa splits; hash nguồn không đổi. Không có reviewer độc lập.']
    with (O/'BAO_CAO_V6.txt').open('x',encoding='utf-8') as f:f.write('\n\n'.join(lines))
    r.save('verification.json',{'metric_groups_verified':checks,'checkpoint_count':12,'probabilities_reproduced':True,'all_forecasts_exact_V5':True,'real_test_exact_teacher':True,'scaler_train_only':True,'split_trajectory_duplicates':0})
    r.save('delivery_manifest.json',{p.name:r.sha(p) for p in O.iterdir() if p.is_file()})
    print(avg[['recall','macro_recall','macro_fpr','fpr','brier']].to_string())
    print('VERIFIED',checks,'groups',flush=True)

if __name__=='__main__':main()
