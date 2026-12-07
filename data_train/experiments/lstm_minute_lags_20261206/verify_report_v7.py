import json,hashlib
import numpy as np
import pandas as pd
import torch
import run_v7 as r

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
    choice=json.loads((O/'group_choice_before_test.json').read_text())
    assert choice['selected']==min(choice['all_arms'],key=lambda z:(-z['strict_seeds'],z['mean_value']))
    assert len(set(selection['parameter_counts'].values()))==1
    contributions=[]
    for group in r.c.GROUPS:
        for seed in r.SEEDS:
            frame=pd.DataFrame(summary);s=frame[frame.seed==seed].set_index('arm')
            base=s.loc['none'];allrow=s.loc['all'];add=s.loc['add_'+group];drop=s.loc['drop_'+group]
            contributions.append({'group':group,'seed':seed,
              'add_recall_change':add.recall-base.recall,'add_macro_fpr_reduction':base.macro_fpr-add.macro_fpr,
              'remove_recall_change':drop.recall-allrow.recall,'remove_macro_fpr_change':drop.macro_fpr-allrow.macro_fpr})
    pd.DataFrame(contributions).to_csv(O/'paired_contributions.csv',index=False)
    contribution=pd.DataFrame(contributions).groupby('group').mean(numeric_only=True)
    contribution.to_csv(O/'contribution_mean.csv')
    labels={'slope':'Độ dốc','curvature':'Độ cong và thay đổi tốc độ','residual_noise':'Nhiễu quanh xu hướng',
            'peak_turn':'Đỉnh và quay đầu','persistence':'Liên tục tăng/giảm','sensor_quality':'Bước nhảy và đứng giá trị'}
    def name(arm):
        if arm=='none':return 'Không thêm đặc trưng'
        if arm=='all':return 'Toàn bộ 27 đặc trưng'
        return ('Chỉ thêm ' if arm.startswith('add_') else 'Bỏ ')+labels[arm.split('_',1)[1]]
    def pct(v):return '—' if pd.isna(v) else f'{100*v:.2f}%'
    means=table.groupby(['family','arm']).mean(numeric_only=True)
    winner=choice['selected']['arm']
    lines=['V7 — THÊM/BỎ TỪNG NHÓM ĐẶC TRƯNG CẢNH BÁO, 06/12/2026',
           'Đã thực hiện 42 lượt train: 14 cấu hình x3 seed,35epoch,Adam0.001,BCE,batch128. Không tích hợp hệ thống. Giữ nguyên mọi kết quả cũ.',
           'Cùng dữ liệu, cùng khởi tạo và thứ tự minibatch cho mỗi seed; mọi đầu cảnh báo có 2.977 tham số với 27 vị trí đặc trưng cố định. Nhóm tắt được nhân0 sau chuẩn hóa train-only. Số tham số danh nghĩa bằng nhau, số đầu vào hoạt động khác nhau là chủ đích của phép loại bỏ.',
           'Sáu nhóm rời nhau: độ dốc4, độ cong/thay đổi tốc độ5, nhiễu quanh xu hướng4, đỉnh/quay đầu6, liên tục tăng/giảm4, dấu hiệu cảm biến4. Nhánh cảnh báo dùng biểu diễn V5 đóng băng, không học lại LSTM.',
           'Train:3.600 mô phỏng+1.500 real train; validation:2.400 mô phỏng+473 real validation; test:7.200 mô phỏng mới+240 real test cũ. Các seed sinh mới710271/710272/710273. Thêm họ cosine tăng/bão hòa/hạ nhiệt giữ riêng; các họ logistic suy giảm và mũ giãn cũng không vào train hiện tại. Đây không phải dữ liệu ao thật mới.',
           'Mỗi epoch chọn ngưỡng trên validation. Strict yêu cầu pooled recall>=80%, macro FPR<=10%, FPR real0, diurnal<=0.5%. Trong miền đạt ưu tiên macroFPR thấp rồi recall cao. Nếu không đạt lưu diagnostic có phạt thiếu recall. Nhóm thắng được khóa bằng validation trước khi sinh test: ưu tiên số seed strict nhiều nhất, rồi điểm validation trung bình thấp nhất.',
           'Lựa chọn đã khóa: '+name(winner)+f"; đạt strict {choice['selected']['strict_seeds']}/3 seed. Không chọn lại nhóm theo test.",
           'Dự báo nhiệt độ giữ nguyên từng giá trị V5 ở tất cả test. Real test khớp teacher; các hạn chế nhiệt độ V5 trên dữ liệu mới vẫn có thể tồn tại. Cảnh báo bình thường được chấm riêng, không đồng nhất bảo toàn nhiệt độ với không báo sai.',
           'BẢNG ĐỐI CHIẾU — trung bình3seed, không phải ensemble; dấu—là thiếu mẫu tương ứng. Recall gộp bỏ nhóm tác động chưa xuất hiện; macro FPR là trung bình từng họ có ca âm, có thể bị nhiễu khi một họ ít ca âm.',
           'Cấu hình | strict validation | recall test | macro FPR test | FPR ngày đêm | FPR real']
    for arm in r.c.ARMS:
        a=avg.loc[arm];n=sum(z['strict'] for z in selection['selected'] if z['arm']==arm)
        lines.append(f"{name(arm)} | {n}/3 | {pct(a.recall)} | {pct(a.macro_fpr)} | {pct(means.loc[('natural_diurnal',arm),'fpr'])} | {pct(means.loc[('real_normal',arm),'fpr'])}")
    lines+=['ĐÓNG GÓP TỪNG NHÓM TRÊN TEST (điểm phần trăm; không dùng để chọn lại nhóm)',
            'Nhóm | thêm riêng: thay đổi recall / giảm macroFPR so với none | bỏ khỏi all: thay đổi recall / thay đổi macroFPR']
    for group,row in contribution.iterrows():
        lines.append(f"{labels[group]} | {100*row.add_recall_change:+.2f} / {100*row.add_macro_fpr_reduction:+.2f} | {100*row.remove_recall_change:+.2f} / {100*row.remove_macro_fpr_change:+.2f}")
    lines+=['Giảm macroFPR khi thêm nhóm là dấu hiệu hữu ích nếu recall không bị đánh đổi quá nhiều. Bỏ nhóm mà FPR tăng cho thấy nhóm có ích trong tổ hợp; hai phép thử không nhất thiết đồng ý vì đặc trưng tương tác. Ba seed chưa đủ khẳng định ý nghĩa thống kê hay tính phổ quát.',
            'CHI TIẾT NHÓM ĐÃ CHỌN — recall/FPR, so với none và all trên cùng test',
            'Kịch bản | dương/âm mỗi seed | none | all | nhóm chọn']
    for family in np.unique(d['family']):
        parts=[]
        for arm in ['none','all',winner]:
            a=means.loc[(family,arm)];parts.append(f'{pct(a.recall)} / {pct(a.fpr)}')
        lines.append(f'{family} | {int(a.tp+a.fn)}/{int(a.fp+a.tn)} | '+' | '.join(parts))
    lines+=['Không gọi điểm sigmoid là xác suất sự cố thực địa đã hiệu chuẩn. Không có dữ liệu hỏng/mất mẫu NaN, không có đầu phân loại nguyên nhân. Không dùng test để chỉnh ngưỡng hay train tiếp.',
            f'KIỂM ĐỊNH:22 unit tests trong lượt này; xác minh {checks} nhóm chỉ số,42 checkpoint và xác suất validation/test; scaler train-only; không trùng toàn bộ quỹ đạo giữa các split; nguồn và nhánh nhiệt độ không đổi. Không có reviewer độc lập.']
    with (O/'BAO_CAO_V7.txt').open('x',encoding='utf-8') as f:f.write('\n\n'.join(lines))
    r.save('verification.json',{'metric_groups_verified':checks,'checkpoint_count':42,'probabilities_reproduced':True,'all_forecasts_exact_V5':True,'real_test_exact_teacher':True,'global_selection_verified':True,'scaler_train_only':True,'split_trajectory_duplicates':0})
    r.save('delivery_manifest.json',{p.name:r.sha(p) for p in O.iterdir() if p.is_file()})
    print('VALIDATION WINNER:',winner,'strict seeds',choice['selected']['strict_seeds'])
    print(avg[['recall','macro_recall','macro_fpr','fpr']].to_string())
    print('VERIFIED',checks,'groups',flush=True)

if __name__=='__main__':main()
