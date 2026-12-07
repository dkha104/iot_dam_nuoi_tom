import json,hashlib
import numpy as np
import pandas as pd
import torch
import run_v8 as r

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
            model=r.c.Alarm(arm,len(scaler['mean']))
            expected_mask=model.seq_mask.clone();expected_extra=model.extra_mask.clone()
            model.load_state_dict(torch.load(O/f'{arm}_{seed}.pt',weights_only=True))
            torch.testing.assert_close(model.seq_mask,expected_mask,rtol=0,atol=0)
            torch.testing.assert_close(model.extra_mask,expected_extra,rtol=0,atol=0)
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
    choice=json.loads((O/'group_choice_before_test.json').read_text())
    assert choice['selected']==min(choice['all_arms'],key=lambda z:(-z['strict_seeds'],z['mean_value']))
    assert len(set(selection['parameter_counts'].values()))==1
    pairs=[]
    frame=pd.DataFrame(summary)
    for group in r.c.LAG_SETS:
        for seed in r.SEEDS:
            z=frame[frame.seed==seed].set_index('arm');plain=z.loc[group+'_plain'];combo=z.loc[group+'_combo']
            pairs.append({'lag_set':group,'seed':seed,'combo_recall_change':combo.recall-plain.recall,
                          'combo_macro_fpr_change':combo.macro_fpr-plain.macro_fpr,
                          'plain_vs_full_recall':plain.recall-z.loc['full_plain'].recall,
                          'plain_vs_full_macro_fpr':plain.macro_fpr-z.loc['full_plain'].macro_fpr,
                          'combo_vs_full_recall':combo.recall-z.loc['full_combo'].recall,
                          'combo_vs_full_macro_fpr':combo.macro_fpr-z.loc['full_combo'].macro_fpr})
    pd.DataFrame(pairs).to_csv(O/'paired_lag_comparisons.csv',index=False)
    paired=pd.DataFrame(pairs).groupby('lag_set').mean(numeric_only=True)
    paired.to_csv(O/'paired_lag_means.csv')
    def name(arm):
        group,mode=arm.rsplit('_',1)
        return '/'.join(str(x) for x in r.c.LAG_SETS[group])+' phút'+(' + độ cong/nhiễu' if mode=='combo' else ' không bổ sung')
    def pct(v):return '—' if pd.isna(v) else f'{100*v:.2f}%'
    means=table.groupby(['family','arm']).mean(numeric_only=True)
    winner=choice['selected']['arm']
    baseline_rows=[]
    observed=d['family']!='unobservable_future_onset'
    for seed in r.SEEDS:
        alarm=regression[str(seed)][:,0]-d['X'][:,-1]>=.5
        fprs=[]
        for family in np.unique(d['family'][observed]):
            neg=(d['family']==family)&~d['y']
            if neg.any():fprs.append(float(alarm[neg].mean()))
        baseline_rows.append({'seed':seed,'recall':float(alarm[observed&d['y']].mean()),'macro_fpr':float(np.mean(fprs))})
    pd.DataFrame(baseline_rows).to_csv(O/'v5_rule_reference.csv',index=False)
    baseline=pd.DataFrame(baseline_rows).mean(numeric_only=True)
    lines=['V8 — RÚT GỌN KÊNH CHÊNH LỆCH KẾT HỢP ĐỘ CONG VÀ NHIỄU, 06/12/2026',
           'Đã thực hiện 30 lượt train: 5 bộ khoảng thời gian x 2 chế độ đặc trưng x 3 seed; 35 epoch/seed, Adam 0.001, BCE, batch 128. Không tích hợp hệ thống. Giữ mọi phiên bản cũ.',
           'PHẠM VI: train lại LSTM32 cho nhánh cảnh báo. V5 dự báo nhiệt độ đóng băng hoàn toàn. Bộ cảnh báo KHÔNG nhận biểu diễn LSTM V5 vì biểu diễn đó đã chứa đầy đủ lag; nó chỉ đọc chuỗi đã mask và9đặc trưng tùy chọn. Không kết luận từ đây về việc giảm đầu vào nhánh dự báo nhiệt độ.',
           'Năm bộ chênh lệch bậc nhất: 1/2/3/5/15/30; 3/15/30; 1/5/15/30; 5/15/30; 3/15. Mọi bộ vẫn giữ nhiệt độ tương đối, chênh lệch 45/60 phút và sai phân bậc hai 5/15 phút. Bản combo thêm độ cong 3/5/15/30, thay đổi độ dốc 5 phút, MAD phần dư xu hướng 3/5/15/30. Do đó bộ 3/15 không có nghĩa chỉ còn thông tin ở hai khoảng đó.',
           'Mọi mô hình có cùng kích thước11->LSTM32->Linear41->32->1 và số tham số. Các kênh bỏ được nhân0;9vị trí đặc trưng của bản plain bằng0. Nhờ vậy tách hiệu ứng bớt đầu vào khỏi hiệu ứng giảm kích thước mô hình. Không tuyên bố tăng tốc xử lý hay giảm bộ nhớ; dữ liệu, khởi tạo và thứ tự minibatch khớp mỗi seed.',
           'Train: 3.600 ca mô phỏng + 1.500 cửa sổ thật; validation: 2.400 + 473; test: 7.600 ca mô phỏng mới + 240 cửa sổ thật cũ. Seed 810271/810272/810273. Có thêm xung nhiệt Gaussian giữ riêng bên cạnh các họ logistic, mũ giãn và cosine. Test chỉ sinh sau khi khóa checkpoint, ngưỡng và chọn cấu hình. Chưa có dữ liệu sự cố ao thật mới.',
           'Strict validation: recall gộp ở các nhóm có thể quan sát >=80%, macro FPR <=10%, FPR dữ liệu thật =0, FPR ngày đêm <=0.5%. Trong miền đạt ưu tiên giảm macro FPR rồi tăng recall. Không đạt thì lưu bản diagnostic có phạt thiếu recall. Chọn cấu hình bằng số seed đạt strict rồi điểm trung bình, không chọn lại bằng test.',
           'Cấu hình được chọn từvalidation: '+name(winner)+f"; đạt strict {choice['selected']['strict_seeds']}/3seed. Đó là lựa chọn thăm dò nếu chưa đủ3seed.",
           'Dự báo nhiệt độ giữ nguyên từng giá trị V5 trên toàn bộ 7.840 cửa sổ test. Dữ liệu thật cũ vẫn khớp teacher. Điều này không có nghĩa cải thiện các hạn chế nhiệt độ V5; xem normal_regression_audit.json. Cảnh báo bình thường được chấm riêng.',
           'TỔNG HỢP TEST: trung bình 3 seed độc lập, không ensemble. Macro FPR là trung bình từng họ có mẫu âm, không phải FPR gộp. Recall gộp không tính họ tác động chưa xuất hiện; họ đó vẫn lưu riêng. Một số họ ít ca âm nên tỷ lệ bất định cao.',
           'Bộlag | không thêm:recall/macroFPR | thêm độcong+nhiễu:recall/macroFPR']
    for group in r.c.LAG_SETS:
        a=avg.loc[group+'_plain'];b=avg.loc[group+'_combo']
        lines.append('/'.join(map(str,r.c.LAG_SETS[group]))+f' | {pct(a.recall)} / {pct(a.macro_fpr)} | {pct(b.recall)} / {pct(b.macro_fpr)}')
    lines.append(f'Đối chiếu quy tắc cảnh báo suy từ nhiệt độ V5 trên cùng test: recall {pct(baseline.recall)}, macro FPR {pct(baseline.macro_fpr)}. Đây là tham chiếu hệ thống cũ, không phải đối chứng cùng cách train encoder như các nhánh V8.')
    lines+=['CẢNH BÁO BÌNH THƯỜNG: cấu hình | FPRreal | FPRngàyđêm | FPRtăngtựnhiên']
    for arm in r.c.ARMS:
        lines.append(name(arm)+' | '+' | '.join(pct(means.loc[(family,arm),'fpr']) for family in ['real_normal','natural_diurnal','natural_gate_crossing']))
    lines+=['DAO ĐỘNG GIỮA SEED: cấu hình | recall min–max | macro FPR min–max. Đây không phải khoảng tin cậy thống kê.']
    for arm in r.c.ARMS:
        samples=frame[frame.arm==arm]
        lines.append(f'{name(arm)} | {pct(samples.recall.min())} – {pct(samples.recall.max())} | {pct(samples.macro_fpr.min())} – {pct(samples.macro_fpr.max())}')
    lines+=['CHI TIẾT CẤU HÌNH ĐÃ CHỌN: kịchbản | dương/âm | full_plain | full_combo | cấu hìnhchọn. Mỗi ô=recall/FPR; — là thiếu mẫu tương ứng.']
    for family in np.unique(d['family']):
        parts=[]
        for arm in ['full_plain','full_combo',winner]:
            a=means.loc[(family,arm)];parts.append(f'{pct(a.recall)} / {pct(a.fpr)}')
        lines.append(f'{family} | {int(a.tp+a.fn)}/{int(a.fp+a.tn)} | '+' | '.join(parts))
    lines+=['GIỚI HẠN: 35 epoch là ngân sách đối chứng, không tối ưu hết mọi mô hình. Đặc trưng thủ công vẫn mang thông tin đa thời gian; dữ liệu mô phỏng chưa hiệu chuẩn vật lý. Điểm sigmoid chưa phải xác suất sự cố thực địa đã hiệu chuẩn. Không có dữ liệu thiếu NaN hoặc đầu phân loại nguyên nhân. Không điều chỉnh sau test; nếu dùng kết quả để phát triển tiếp cần test khác.',
            f'KIỂM ĐỊNH: 25 bài kiểm thử trong lượt này; xác minh {checks} nhóm chỉ số, 30 checkpoint và tái tạo xác suất validation/test. Chuẩn hóa chỉ bằng train; không trùng quỹ đạo giữa các split; hash nguồn không đổi; mask đúng và nhánh cảnh báo không đọc biểu diễn đầy đủ của V5. Không có reviewer độc lập.']
    with (O/'BAO_CAO_V8.txt').open('x',encoding='utf-8') as f:f.write('\n\n'.join(lines))
    r.save('verification.json',{'metric_groups_verified':checks,'checkpoint_count':30,'probabilities_reproduced':True,'all_forecasts_exact_V5':True,'real_test_exact_teacher':True,'global_selection_verified':True,'scaler_train_only':True,'split_trajectory_duplicates':0})
    r.save('delivery_manifest.json',{p.name:r.sha(p) for p in O.iterdir() if p.is_file()})
    print('VALIDATION WINNER:',winner,'strict seeds',choice['selected']['strict_seeds'])
    print(avg[['recall','macro_recall','macro_fpr','fpr']].to_string())
    print('VERIFIED',checks,'groups',flush=True)

if __name__=='__main__':main()
