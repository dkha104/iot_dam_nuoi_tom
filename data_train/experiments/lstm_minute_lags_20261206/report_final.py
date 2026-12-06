"""Consolidated delivery: lag comparison and guarded single-LSTM extension."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_minute as s
e=s.e;ROOT=s.ROOT;MAIN=ROOT/'results_v1';GUARD=ROOT/'guarded_v2';OUT=ROOT/'delivery_v1'

def main():
    OUT.mkdir(parents=True,exist_ok=False)
    for folder in [MAIN,ROOT/'guarded_v1',GUARD]:assert json.loads((folder/'verification.json').read_text())['all_checks_passed']
    lock=json.loads((GUARD/'selection_locked_before_test.json').read_text())
    chosen=lock['strict_selected'] or lock['diagnostic_selected'];threshold=chosen['gate'];policy=chosen['policy']
    old=pd.read_csv(MAIN/'comparison.csv');av=pd.read_csv(GUARD/'metrics_mean.csv');per=pd.read_csv(GUARD/'metrics_per_seed.csv')
    preserve=pd.read_csv(GUARD/'inactive_preservation.csv')
    records=[]
    for split in ['validation','test']:
        for arm in ['real_only','ordinary_5_15','lags_5_15','lags_1_2_3_30']:
            rr=old[(old.split==split)&(old.arm==arm)&(old.policy==('normal' if arm=='real_only' else 'diagnostic'))].iloc[0]
            records.append({'split':split,'model':arm,**{k:float(rr[k]) for k in ['normal_mae','core_recall','core_fpr','hard_fpr','mae_15','mae_30','mae_60']}})
        d=av[(av.split==split)&(av.gate==threshold)&(av.policy==policy)].set_index('domain')
        records.append({'split':split,'model':'guarded_selected','normal_mae':float(d.loc['real','mae']),'core_recall':float(d.loc['core','recall']),
          'core_fpr':float(d.loc['core','fpr']),'hard_fpr':float(d.loc['hard','fpr']),
          **{f'mae_{h}':float(d.loc['real',f'mae_{h}']) for h in [15,30,60]}})
    e.save_csv(OUT/'final_comparison.csv',records)
    labels={'real_only':'Chỉ dữ liệu thật','ordinary_5_15':'Đối chứng 5–15, mô phỏng thường',
      'lags_5_15':'5–15, thêm ca dễ nhầm và phạt','lags_1_2_3_30':'1–2–3–30, chưa bảo vệ','guarded_selected':'Một LSTM có bảo vệ'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,3,figsize=(14,5))
    test=pd.DataFrame([r for r in records if r['split']=='test']).set_index('model')
    for ax,col,title,factor in zip(axs,['normal_mae','core_recall','core_fpr'],['MAE bình thường (°C)','Recall tăng nhanh mô phỏng (%)','Báo sai nhóm tăng nhiệt (%)'],[1,100,100]):
        ax.bar(np.arange(len(test)),test[col]*factor,color=['#aaa','#6b889c','#6d9a8c','#bc9757','#317c57'])
        ax.set_xticks(np.arange(len(test)),[labels[k] for k in test.index],rotation=28,ha='right',fontsize=8)
        ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        if col=='normal_mae':ax.axhline(test.loc['real_only',col],color='#a34444',ls='--',lw=1)
        if col=='core_recall':ax.axhline(80,color='#a34444',ls='--',lw=1)
        if col=='core_fpr':ax.axhline(10,color='#a34444',ls='--',lw=1)
    fig.suptitle('Test thăm dò trên cùng dữ liệu phút — trung bình 3 seed\nBản bảo vệ giữ nguyên dự báo bình thường; báo sai nhóm tăng vẫn hơi trên 10%',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.88))
    with (OUT/'final_comparison.png').open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    selected_real=preserve[(preserve.gate==threshold)&(preserve.policy==policy)&(preserve.domain=='real')]
    assert (selected_real.inactive==selected_real.total).all() and selected_real.inactive_output_exact.all()
    summary={'selected_gate_observed_past15_C':threshold,'future_event_threshold_C':.5,'policy':policy,
      'one_lstm_per_model':True,'normal_real_outputs_exactly_preserved_on_validation_and_test':True,
      'test_passes_core_fpr_10pct':bool(test.loc['guarded_selected','core_fpr']<=.1),
      'test_passes_recall_80pct':bool(test.loc['guarded_selected','core_recall']>=.8),
      'test_is_exploratory':True,'no_integration':True,
      'model_files':{str(seed):str(GUARD/'models'/f'gate{round(threshold*100):02d}_seed{seed}'/f'{policy}.pt') for seed in s.SEEDS}}
    e.save_json(OUT/'selected_model.json',summary)
    parts=['KẾT QUẢ CẢI TIẾN: ĐẶC TRƯNG PHÚT, GIẢM BÁO SAI VÀ BẢO VỆ DỰ BÁO BÌNH THƯỜNG',
      '06/12/2026 (Asia/Bangkok). Chưa tích hợp hệ thống. Không thay phần cứng, không sửa dữ liệu/mô hình cũ. Hoàn tất 30 lượt so sánh lag/dữ liệu/loss, 9 lượt thử cơ chế bảo vệ, và 6 lượt học tiếp từ checkpoint bảo vệ đã lưu.',
      'KẾT LUẬN\nNhóm 1–2–3–30 phút tốt nhất theo điểm chẩn đoán validation trong so sánh lag, nhưng đổi lag đơn thuần chưa giữ được chất lượng bình thường. Bản bảo vệ bổ sung trong cùng một LSTM đạt đủ tiêu chí trên validation: recall >=80%, mỗi loại báo sai <=10%, không tăng MAE từng thời hạn so với đối chứng cùng seed. Trên test thăm dò, dự báo bình thường vẫn giữ nguyên và recall cao, nhưng FPR nhóm tăng nhiệt hơi vượt10%; chưa thể tuyên bố đạt toàn bộ giới hạn trên test.',
      'CÁC MỐC THỜI GIAN KHÁC NHAU\nĐặc trưng 1/2/3/30 phút được tính từ trung vị phút thực của nguồn raw, không nội suy chuỗi 5 phút. Lịch sử là 60 phút (61 điểm), dự báo +15/+30/+60. Tỷ lệ mô phỏng vẫn25% so với số mẫu thật. Các mô hình trong báo cáo này dùng cùng4229 train,473 validation,240 test. Không so trực tiếp MAE/recall với thí nghiệm cũ dùng lịch sử6giờ và trung vị5phút.',
      'SO SÁNH RIÊNG CÁC LAG — TEST THĂM DÒ, CÙNG DỮ LIỆU/LOSS/CHỌN CHECKPOINT\nLag | MAE bình thường °C | recall core % | FPR core % | FPR ca dễ nhầm %']
    for arm in ['lags_5_15','lags_1','lags_2','lags_3','lags_30','lags_1_2_3','lags_1_2_3_30']:
        a=old[(old.split=='test')&(old.arm==arm)&(old.policy=='diagnostic')].iloc[0]
        parts.append(f"{arm.replace('lags_','').replace('_','–')} | {a.normal_mae:.5f} | {a.core_recall*100:.2f} | {a.core_fpr*100:.2f} | {a.hard_fpr*100:.2f}")
    parts.append('Kết hợp ngắn và dài giảm MAE bình thường tốt hơn chỉ dùng các khoảng ngắn; giảm lag không tự động giảm báo sai. Kết luận chỉ trong bộ dữ liệu này. Bảng đầy đủ validation, độ biến động giữa seed và đối chứng dữ liệu/loss nằm ở results_v1/BAO_CAO_DAC_TRUNG_PHUT.txt.')
    for split in ['validation','test']:
        parts.append(f'ĐỐI CHIẾU {split.upper()}\nMô hình | MAE thật °C | recall core % | FPR core % | FPR hard %')
        for rr in records:
            if rr['split']==split:parts.append(f"{labels[rr['model']]} | {rr['normal_mae']:.5f} | {rr['core_recall']*100:.2f} | {rr['core_fpr']*100:.2f} | {rr['hard_fpr']*100:.2f}")
    parts.extend([
      'BẢN BẢO VỆ HOẠT ĐỘNG THẾ NÀO\nVẫn chỉ có một LSTM. Giữ nguyên các trọng số dự báo bình thường, các kênh5/15 phút và sai phân bậc hai5phút. Thêm các kênh1/2/3/30 phút và một phép hiệu chỉnh tuyến tính trên trạng thái của chính LSTM đó. Chỉ học trọng số đầu vào mới và phần hiệu chỉnh; không gọi một mô hình LSTM thứ hai khi dự báo.',
      f"Phần hiệu chỉnh và các kênh mới chỉ hoạt động nếu nhiệt độ ĐÃ QUAN SÁT tăng ít nhất {threshold} °C trong15phút vừa qua. Đây là điều kiện kích hoạt theo quá khứ, khác ngưỡng sự kiện TƯƠNG LAI vẫn là tăng>=0.5 °C trong15phút tiếp theo. Không hạ ngưỡng sự kiện để làm recall tăng.",
      'Khi không kích hoạt, các đầu vào mới bằng0, phần hiệu chỉnh bằng0 và trọng số nền được đóng băng; đầu ra khớp mô hình chỉ dữ liệu thật. Kiểm định đã xác nhận tất cả473 cửa sổ validation và240 cửa sổ test bình thường đều không kích hoạt, và từng dự đoán của cả ba seed khớp chính xác đối chứng. MAE test +15/+30/+60 giữ nguyên lần lượt0.026191/0.020858/0.036317 °C, mean0.027789 °C.',
      'Bảo đảm này CÓ ĐIỀU KIỆN: khi điều kiện kích hoạt không thỏa thì giữ nguyên dự báo nền. Ngoài thực địa, một biến động bình thường có thể vượt mức kích hoạt; khi đó dự báo được hiệu chỉnh và chưa có bảo đảm chất lượng không giảm. Mức kích hoạt được chọn từ dữ liệu train/validation, không phải ngưỡng vật lý hay ngưỡng an toàn cho ao.',
      'TẬP DỄ NHẦM\nĐã bổ sung các ca đang giữ nhiệt, đang hồi phục, tăng chậm và xung đo thoáng qua. Trên test cùng nguồn phút, đối chứng chỉ có mô phỏng tăng thông thường báo sai18.89% trong nhóm hard; bản bảo vệ báo sai0% nhóm này. Đây không phải bằng chứng không bao giờ báo sai. Trong nhóm core gồm các ca tăng/giữ/hồi phục, báo sai giảm từ11.93% xuống10.88% và recall từ89.20% lên89.43%.',
      'QUÁ TRÌNH CHỌN\n30 lượt đầu không có strict winner. Cơ chế bảo vệ thử mức kích hoạt0.10/0.15/0.20; sau60epoch recall còn thấp và đường học tiếp tục cải thiện. Từ validation quyết định cho0.15/0.20 học tiếp120epoch từ checkpoint chẩn đoán trước, reset optimizer. Mọi lựa chọn được khóa trước khi đánh giá test của lượt đó. Tuy nhiên đây là nghiên cứu thích nghi nhiều vòng trên cùng nguồn/lịch sử, không phải kiểm chứng ngoài mẫu hoàn toàn mới.',
      'Bản cuối chọn gate0.15 và checkpoint strict bằng validation, không chọn lại theo test. Số liệu là trung bình ba mô hình seed17/29/43 độc lập, không phải ensemble. Không chọn một seed đẹp trên test để đại diện cho hệ thống.'
    ])
    for split in ['validation','test']:
        d=per[(per.split==split)&(per.gate==threshold)&(per.policy==policy)&(per.domain=='core')].sort_values('seed')
        parts.append(f'{split}: recall/FPR core từng seed: '+', '.join(f"{int(x.seed)}={x.recall*100:.2f}%/{x.fpr*100:.2f}%" for x in d.itertuples()))
    parts.extend([
      'GIỚI HẠN\nFPR test10.88% vẫn trên mục tiêu10%; không chỉnh lại threshold/checkpoint để che kết quả này. Cần dữ liệu kiểm chứng mới và hiệu chỉnh trên validation riêng trước khi tính chuyện triển khai. Các cửa sổ chồng lấn, số lượng nhỏ; tỷ lệ sự kiện mô phỏng không phải tần suất thực địa. Recall/precision/FPR mô phỏng chưa xác nhận khả năng dự báo sự cố ao thật. Không có dữ liệu độ đục hoặc phân loại nguyên nhân trong thí nghiệm này.',
      'Độ nhạy ưu tiên +15phút. MAE trên nhóm tăng thật/mô phỏng ở +30/+60 và nhóm hồi phục được lưu đầy đủ; không tuyên bố mọi loại dự báo đều tốt lên. Mô hình không đoán được tác động ngoài hoàn toàn chưa có dấu hiệu. Ngưỡng0.15 đã xem phân bố train/validation (mức tăng bình thường tối đa0.13); hiệu quả trên miền nhiệt độ/cảm biến khác chưa được xác minh.',
      'KIỂM ĐỊNH\n9 bài kiểm tra mới (7 phút,2 bảo vệ) đã qua. Tái dựng4942 cửa sổ từ raw; xác minh dữ liệu đủ liên tục, không nội suy, không qua split. Tính lại342 nhóm dự báo/chỉ số của lượt lag,54 nhóm của guarded_v1,72 nhóm của guarded_v2. Xác minh78 checkpoint (57+9+12), trọng số nền không đổi, đúng một LSTM, ngưỡng sự kiện0.5không đổi và dự báo không kích hoạt khớp từng giá trị. Dữ liệu và kết quả cũ giữ nguyên.',
      'FILE\nBáo cáo này: delivery_v1/BAO_CAO_TONG_HOP.txt. final_comparison.csv/png và selected_model.json cùng thư mục. Báo cáo so sánh từng lag trong results_v1; bản bảo vệ cuối trong guarded_v2; parent được giữ trong guarded_v1. Không tự triển khai vào hệ thống.',
      'Chưa có reviewer độc lập vì lần gọi agent trước bị hệ thống xét duyệt chặn do workspace hết credit. Đã kiểm định tại máy, không thử vượt qua chặn này.'
    ])
    with (OUT/'BAO_CAO_TONG_HOP.txt').open('x',encoding='utf-8') as f:f.write('\n\n'.join(parts)+'\n')
    card='MODEL CARD — offline research candidate\nSingle LSTM with frozen normal core and gated correction.\nInput: 61 consecutive completed native-minute temperature medians (degrees C), no missing/nonfinite values; chronological order. Output: temperatures at +15/+30/+60 minutes.\nUse guarded_core.inputs(raw,0.15), construct Guarded with matching real_only teacher weights, load selected strict.pt. Exactly one recurrent network at inference.\nFeatures: relative level, 1/2/3/5/15/30-minute differences, second difference at5minutes. Feature scale0.5C.\nGate: observed past15-minute rise>=0.15C; event label remains future15-minute rise>=0.5C. Gate-off predictions equal corresponding minute real_only baseline. No global guarantee for all normal conditions.\nSelected model files:\n'+json.dumps(summary['model_files'],indent=2)+'\nThis is not an ensemble. Do not choose a seed based on test. Test is exploratory. No production integration.\n'
    with (OUT/'MODEL_CARD.txt').open('x',encoding='utf-8') as f:f.write(card)
    for folder in [ROOT/'guarded_v1',GUARD]:
        e.save_json(folder/'delivery_manifest.json',{str(p.relative_to(folder)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in folder.rglob('*') if p.is_file()})
    e.save_json(OUT/'delivery_manifest.json',{str(p.relative_to(OUT)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
