"""Create charts and a Vietnamese report after verification has passed."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_sweep as s
e=s.e
OUT=s.ROOT/'results_v1'

def main():
    verified=json.loads((OUT/'verification.json').read_text());assert verified['all_checks_passed']
    av=pd.read_csv(OUT/'metrics_mean.csv');sd=pd.read_csv(OUT/'metrics_seed_std.csv')
    per=pd.read_csv(OUT/'metrics_per_seed.csv')
    lock=json.loads((OUT/'selection_locked_before_test.json').read_text())['selection']
    refs=json.loads((OUT/'validation_reference.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def get(split,domain,policy,frame=av):
        return frame[(frame.split==split)&(frame.domain==domain)&(frame.policy==policy)].sort_values('ratio').set_index('ratio')
    def save(fig,name):
        with (OUT/name).open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
        plt.close(fig)
    colors={'normal':'#2879ae','balanced':'#b46531'}
    names={'normal':'Chọn checkpoint theo MAE bình thường','balanced':'Chọn checkpoint cân bằng hai tập'}
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for ax,domain,col,title in zip(axs.ravel(),['real','synthetic','synthetic','synthetic'],['mae','mae','recall','fpr'],['Sai số trên validation thật','Sai số trên validation mô phỏng','Tỷ lệ bắt được tăng nhanh (recall)','Báo sai trên cửa sổ mô phỏng âm tính']):
        for policy in s.POLICIES:
            a=get('validation',domain,policy);d=get('validation',domain,policy,sd);factor=100 if col in ['recall','fpr'] else 1
            ax.errorbar(a.index,a[col]*factor,yerr=d[col]*factor,marker='o',capsize=3,color=colors[policy],label=names[policy])
        ax.set_title(title);ax.set_ylabel('%' if col in ['recall','fpr'] else 'MAE trung bình 15/30/60 phút (°C)');ax.set_xlabel('Số mẫu mô phỏng / số mẫu thật (%)');ax.set_xticks(s.RATIOS);ax.grid(alpha=.2)
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.suptitle('Quét tỷ lệ mô phỏng — validation; thanh sai số = SD giữa 3 seed',fontsize=14)
    fig.tight_layout(rect=(0,.06,1,.95));save(fig,'validation_ratio_curves.png')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,policy in zip(axs,s.POLICIES):
        a=get('validation','real',policy);b=get('validation','synthetic',policy);k=lock[policy]['knee'];front=k['pareto_ratios']
        ax.scatter(a.mae,b.mae,c=colors[policy],s=40)
        for ratio in a.index:ax.annotate(f'{ratio}%',(a.loc[ratio,'mae'],b.loc[ratio,'mae']),xytext=(4,4),textcoords='offset points',fontsize=9)
        ax.plot(a.loc[front,'mae'],b.loc[front,'mae'],color=colors[policy],alpha=.5)
        if k['knee_ratio'] is not None:
            r=k['knee_ratio'];ax.scatter([a.loc[r,'mae']],[b.loc[r,'mae']],s=180,facecolors='none',edgecolors='black',linewidths=2)
        ax.set_title(('Bình thường' if policy=='normal' else 'Cân bằng')+': '+(f'điểm khuỷu tay {k["knee_ratio"]}%' if k['knee_ratio'] is not None else 'chưa có khuỷu tay rõ'))
        ax.set_xlabel('MAE validation thật (°C)');ax.set_ylabel('MAE validation mô phỏng (°C)');ax.grid(alpha=.2)
    fig.suptitle('Đường Pareto — góc dưới bên trái tốt hơn; chọn bằng validation',fontsize=13);fig.tight_layout(rect=(0,0,1,.94));save(fig,'pareto_knee.png')
    fig,axs=plt.subplots(1,3,figsize=(14,4.5))
    for ax,domain,col,title in zip(axs,['real','synthetic','synthetic'],['mae','mae','recall'],['Test thật đã dùng trước','Test mô phỏng trên nền test cũ','Recall tăng nhanh trên test mô phỏng']):
        for policy in s.POLICIES:
            a=get('test_reused',domain,policy);d=get('test_reused',domain,policy,sd);factor=100 if col=='recall' else 1
            ax.errorbar(a.index,a[col]*factor,yerr=d[col]*factor,marker='o',capsize=3,color=colors[policy],label=names[policy])
        ax.set_title(title);ax.set_xlabel('Tỷ lệ mô phỏng (%)');ax.set_ylabel('%' if col=='recall' else 'MAE trung bình (°C)');ax.grid(alpha=.2)
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False);fig.suptitle('Đánh giá thăm dò trên test cũ — không dùng để chọn tỷ lệ',fontsize=13);fig.tight_layout(rect=(0,.12,1,.94));save(fig,'reused_test_curves.png')
    tables=[]
    for split in ['validation','test_reused']:
        for policy in s.POLICIES:
            a=get(split,'real',policy);b=get(split,'synthetic',policy)
            for ratio in a.index:
                tables.append({'split':split,'policy':policy,'ratio':int(ratio),'normal_mae':a.loc[ratio,'mae'],'synthetic_mae':b.loc[ratio,'mae'],'recall':b.loc[ratio,'recall'],'synthetic_fpr':b.loc[ratio,'fpr'],'normal_fpr':a.loc[ratio,'fpr'],'normal_mae_change_pct':100*(a.loc[ratio,'mae']/a.loc[0,'mae']-1),'synthetic_mae_change_pct':100*(b.loc[ratio,'mae']/b.loc[0,'mae']-1)})
    e.save_csv(OUT/'comparison_table.csv',tables)
    def table(split,policy):
        lines=['Tỷ lệ | MAE thật (°C) | MAE mô phỏng (°C) | Recall (%) | FPR mô phỏng (%) | FPR thật (%)']
        for r in tables:
            if r['split']==split and r['policy']==policy:
                lines.append(f"{r['ratio']:2d}% | {r['normal_mae']:.5f} | {r['synthetic_mae']:.5f} | {r['recall']*100:.2f} | {r['synthetic_fpr']*100:.2f} | {r['normal_fpr']*100:.2f}")
        return '\n'.join(lines)
    cross=[]
    for split in ['validation','test_reused']:
        base=get(split,'real','normal').loc[0]
        for policy in s.POLICIES:
            a=get(split,'real',policy)
            for ratio in a.index:
                cross.append({'split':split,'policy':policy,'ratio':int(ratio),'no_degradation_vs_normal_0':s.m.normal_feasible(a.loc[ratio,['mae_15','mae_30','mae_60']].to_numpy(float),base[['mae_15','mae_30','mae_60']].to_numpy(float),a.loc[ratio,'fpr'],base['fpr']),
                              'within_5pct_vs_normal_0':s.m.normal_feasible(a.loc[ratio,['mae_15','mae_30','mae_60']].to_numpy(float),base[['mae_15','mae_30','mae_60']].to_numpy(float),a.loc[ratio,'fpr'],base['fpr'],.05)})
    e.save_csv(OUT/'normal_quality_crosscheck.csv',cross)
    result={'selection_by_validation':lock,'crosscheck_against_normal_policy_zero_ratio':cross,
            'strict_feasible_balanced_ratios_validation':[r['ratio'] for r in cross if r['split']=='validation' and r['policy']=='balanced' and r['no_degradation_vs_normal_0']],
            'test_not_used_to_reselect':True,'not_integrated':True}
    e.save_json(OUT/'findings.json',result)
    report=make_report(lock,table,cross,per,verified)
    with (OUT/'BAO_CAO_QUET_TY_LE.txt').open('x',encoding='utf-8') as f:f.write(report)
    e.save_json(OUT/'delivery_manifest.json',{str(p.relative_to(OUT)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps({'selection':lock,'strict_feasible_balanced_ratios_validation':result['strict_feasible_balanced_ratios_validation']},indent=2))

def make_report(lock,table,cross,per,verified):
    parts=['BÁO CÁO QUÉT TỶ LỆ DỮ LIỆU NHIỆT ĐỘ MÔ PHỎNG — 06/12/2026 (Asia/Bangkok)',
      'Đã chạy 0%, 15%, 20%, 25%, 30%, 35%, 40%, 45%, 50%; mỗi mức 3 seed, tổng 27 lượt, mỗi lượt 60 epoch. Lưu hai checkpoint cho mỗi lượt, tổng 54. Chỉ nghiên cứu offline, chưa tích hợp hệ thống. pH không thay đổi.',
      'Tỷ lệ = số mẫu mô phỏng / số mẫu thật. Ví dụ thêm 50% nghĩa là mô phỏng chiếm khoảng 1/3 pool kết hợp. Train có 3375 cửa sổ thật; số mô phỏng lần lượt 0, 506, 675, 844, 1012, 1181, 1350, 1519, 1688. Pool lồng nhau: mức cao chứa nguyên phần mô phỏng của mức thấp. Mỗi epoch lấy 3375 mẫu từ pool đã trộn, cùng 27 bước optimizer/epoch. Số mẫu gặp thực tế mỗi epoch biến động ngẫu nhiên.',
      'PHƯƠNG PHÁP\nMột LSTM riêng cho nhiệt độ, 1 tầng 32 nút ẩn, đầu ra cộng giá trị cuối; lịch sử 360 phút, chu kỳ 5 phút, dự báo +15/+30/+60 phút. MSE chuẩn hóa, Adam lr .001, weight decay .0001, clip 1, batch 128. Seed 17/29/43; cùng scaler fit chỉ trên train. Không đổi đặc trưng, kiến trúc hay thêm trọng số cho sự kiện để tránh trộn lẫn ảnh hưởng với tỷ lệ dữ liệu.',
      'Khác thí nghiệm cũ: chạy đủ 60 epoch ở mọi mức để quan sát việc học sự kiện; không dừng sớm. Cùng một quá trình học giữ checkpoint tốt nhất theo (A) MAE validation thật, (B) 0.5 × [MAE thật / MAE giữ giá trị cuối trên thật + MAE mô phỏng / MAE giữ giá trị cuối trên mô phỏng]. B là lựa chọn cân bằng chính, A là đối chứng cách chọn checkpoint. Không so trực tiếp hiệu quả tỷ lệ mới với các checkpoint cũ đã dừng sớm.',
      'Validation: 409 cửa sổ thật và 409 cửa sổ mô phỏng lấy nền chỉ từ validation. Sau lọc, các cửa sổ thật chỉ phủ khoảng 07–09/03/2023. Test: 146 cửa sổ mỗi loại, lấy nền chỉ từ test. Test này ĐÃ ĐƯỢC XEM trong thí nghiệm trước; kết quả lần này là thăm dò, không phải kiểm chứng độc lập mới. Chốt tỷ lệ/khuỷu tay bằng validation trước khi tải test trong runner. Không chọn lại tỷ lệ sau khi xem test.',
      'Dữ liệu mô phỏng gồm tăng rồi giữ, tăng gia tốc rồi giữ, tăng rồi hồi phục; dấu hiệu đã có 10–30 phút trước dự báo. Cùng bộ sinh đã mô tả ở thí nghiệm trước, không tự xác nhận tính đúng vật lý. Validation/test dùng tham số tốc độ và thời gian tăng khác train, nhưng vẫn cùng họ đường cong. Các cửa sổ nền chồng lấn nên số cửa sổ không phải số sự kiện độc lập. Không có thêm dữ liệu sự kiện thực địa.',
      'CÁCH TÌM ĐIỂM KHUỶU TAY\nTính MAE trung bình ba seed và ba thời hạn cho mỗi tỷ lệ trên validation thật và mô phỏng. Loại điểm bị trội hoàn toàn ở cả hai sai số (Pareto). Chuẩn hóa từng trục theo khoảng giá trị của đường Pareto; chọn điểm bên trong cách xa nhất về phía tốt hơn so với đoạn nối hai đầu. Chỉ gọi là khuỷu tay khi có >=3 điểm Pareto và khoảng cách chuẩn hóa >=0.05. Đây là quy ước hình học được khóa trước khi chạy, không phải bằng chứng có tối ưu duy nhất. Chỉ kết luận trong lưới đã thử; không suy ra tốt nhất ngoài 15–50%.',
      'Khuỷu tay không tự bảo đảm chất lượng bình thường. Kiểm tra riêng MAE từng thời hạn và FPR trên thật so với 0% cùng chính sách; báo thêm đối chiếu với 0% chính sách bình thường. Ngưỡng tăng 5% chỉ là phân tích độ nhạy, không phải người dùng đồng ý suy giảm chất lượng. Điểm chọn theo điểm số cân bằng có thể khác điểm khuỷu tay.',
    ]
    for policy,label in [('balanced','CHECKPOINT CÂN BẰNG'),('normal','CHECKPOINT CHỈ THEO BÌNH THƯỜNG')]:
        a=lock[policy];k=a['knee']
        parts.extend([label,f"Khuỷu tay: {k['knee_ratio']}%; Pareto: {k['pareto_ratios']}; khoảng cách: {k['max_normalized_chord_distance']:.6f}; lý do: {k['reason']}. None nghĩa là không có khuỷu tay rõ.",
          f"Tỷ lệ có điểm số cân bằng thấp nhất: {a['best_balanced_ratio']}%. Khuỷu tay riêng từng seed: {[(x['seed'],x['knee_ratio']) for x in a['seed_knees']]}. Nếu khác nhau đáng kể, chưa coi vị trí khuỷu tay ổn định.",
          f"Các tỷ lệ không tăng MAE ở bất kỳ thời hạn nào và không tăng FPR thật, so với 0% cùng chính sách: {a['normal_feasible_ratios']['0.0']}. Cho phép MAE tăng tối đa 5%/thời hạn trong phân tích độ nhạy: {a['normal_feasible_ratios']['0.05']}.",
          'VALIDATION (dùng chọn mô hình/tỷ lệ)\n'+table('validation',policy),
          'TEST CŨ (tham khảo, không chọn lại)\n'+table('test_reused',policy)])
    feasible=[r['ratio'] for r in cross if r['split']=='validation' and r['policy']=='balanced' and r['no_degradation_vs_normal_0']]
    parts.extend([f'ĐỐI CHIẾU CHẶT VỚI 0% TỐT NHẤT CHO BÌNH THƯỜNG\nCác tỷ lệ checkpoint cân bằng không tăng bất kỳ MAE thời hạn nào/FPR thật trên validation: {feasible}. Xem normal_quality_crosscheck.csv để phân biệt điều kiện trên validation với kết quả thăm dò trên test. Không đạt điều kiện này thì không khuyến nghị thay mô hình bình thường, dù có khuỷu tay đẹp.',
      'ĐỌC CÁC CHỈ SỐ\nMAE/RMSE theo °C, càng thấp càng tốt. Recall đo phần cửa sổ có tăng thật >=0.5 °C ở +15 phút được dự báo vượt ngưỡng. FPR mô phỏng dùng các cửa sổ có mức tăng tương lai dưới ngưỡng (có thể đang tăng nhưng sắp dừng), không phải báo động giả trên tất cả dữ liệu thường. FPR thật được báo riêng. Precision trống/NaN khi mô hình không đưa ra dự báo dương tính; không gán thành 100%. Không có tăng nhanh thật trong tập đã lọc nên recall thật không xác định. Không dùng accuracy chung để che việc bỏ sót.',
      'Thanh sai số trên biểu đồ là SD giữa ba seed, không phải khoảng tin cậy. Các chỉ số bảng là trung bình của từng mô hình, không phải dự báo ensemble. Các tỷ lệ/seed dùng chung nền mô phỏng để so sánh cặp; không cung cấp ước lượng biến thiên giữa nhiều bộ sinh độc lập. Một điểm khuỷu tay riêng trong mỗi seed chưa bảo đảm độ ổn định thống kê.',
      'GIỚI HẠN\nNguồn Aquaponic được lọc chất lượng hồi cứu; kết quả chỉ đúng có điều kiện trên những đoạn được giữ. Mô phỏng chưa được xác nhận bởi sự kiện thật. Tập nhỏ, nền chồng lấn và lựa chọn lịch sử từ thí nghiệm trước hạn chế suy rộng. Không có phép thử này nào chứng minh dự đoán được tác động bên ngoài hoàn toàn chưa có dấu hiệu. Chưa thể bảo đảm vừa tăng recall vừa giữ nguyên sai số trên mọi môi trường. Không huấn luyện phân loại hóa chất/cảm biến và không bổ sung độ đục ở đây.',
      f"KIỂM ĐỊNH\n7 bài kiểm tra helper đã qua. Tính lại {verified['score_rows_recomputed']} dòng chỉ số, nạp lại checkpoint để tái tạo {verified['checkpoint_domain_predictions_reproduced']} lượt dự báo theo tập; kiểm tra 54 hash trọng số, dữ liệu nguồn bất biến, nhãn/đầu vào mô phỏng cùng quỹ đạo, nền train/validation/test không chồng lấn theo thời gian. Kiểm tra toàn bộ 60 epoch/lượt và bước tối ưu bằng nhau; tính lại lựa chọn khuỷu tay từ validation.",
      'TÁI LẬP\nDùng Python của môi trường hiện có C:/Users/Lenovo/miniconda3/envs/ddos_detection/python.exe, PyTorch CPU 2.8.0. Chạy run_sweep.py --output <thư_mục_mới>. Không dùng lại đường dẫn kết quả đã tồn tại vì mọi đầu ra ghi exclusive. Không cài thêm thư viện, không sửa hay xóa thí nghiệm cũ.',
      'FILE\nprotocol_locked_before_training.json; selection_locked_before_test.json; models/*/{normal.pt,balanced.pt,history.csv,info.json}; training_runs.json; synthetic_*.npz và lineage CSV; metrics_per_seed.csv; metrics_mean.csv; metrics_seed_std.csv; comparison_table.csv; normal_quality_crosscheck.csv; predictions.csv; findings.json; verification.json; ba PNG biểu đồ; delivery_manifest.json.',
      'Rà soát độc lập: lần gọi agent trước đó bị automatic approval review chặn vì workspace hết credit; không thử gọi lại hay thay đường gọi. Đây là kiểm định tại máy do tác giả thực hiện, chưa có reviewer độc lập.'])
    return '\n\n'.join(parts)+'\n'

if __name__=='__main__':main()
