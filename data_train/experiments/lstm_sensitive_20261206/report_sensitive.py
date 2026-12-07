"""Vietnamese result report and scientific comparison plots after verification."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_sensitive as s
e=s.e;OUT=s.ROOT/'results_v1'
NAMES={'original_mse':'LSTM cũ, chọn nhạy','relative_mse':'Đặc trưng biến động','relative_event01':'Biến động + phạt 0,1','relative_event03':'Biến động + phạt 0,3'}

def main():
    verification=json.loads((OUT/'verification.json').read_text());assert verification['all_checks_passed']
    lock=json.loads((OUT/'selection_locked_before_test.json').read_text())
    protocol=json.loads((OUT/'protocol_locked_before_training.json').read_text())
    a=pd.read_csv(OUT/'metrics_mean.csv');sd=pd.read_csv(OUT/'metrics_seed_std.csv');per=pd.read_csv(OUT/'metrics_per_seed.csv')
    previous=pd.read_csv(s.PREVIOUS/'metrics_mean.csv')
    strict=lock['strict_selected'];selected=strict or lock['sensitivity_selected']
    def get(frame,split,domain,variant,policy):
        g=frame[(frame.split==split)&(frame.domain==domain)&(frame.variant==variant)&(frame.policy==policy)]
        assert len(g)==1
        return g.iloc[0]
    rows=[]
    for split in ['validation','test_reused']:
        for variant in s.VARIANTS:
            for policy in ['sensitivity','strict']:
                g=per[(per.split==split)&(per.variant==variant)&(per.policy==policy)&(per.domain=='real')]
                if g.seed.nunique()!=3:continue
                real=get(a,split,'real',variant,policy);event=get(a,split,'synthetic',variant,policy)
                rows.append({'split':split,'variant':variant,'policy':policy,'real_mae':real.mae,'synthetic_mae':event.mae,
                  'recall':event.recall,'precision':event.precision,'f2':event.f2,'synthetic_fpr':event.fpr,'real_fpr':real.fpr,
                  **{f'real_mae_{h}':real[f'mae_{h}'] for h in [15,30,60]}})
        for ratio,policy,name in [(0,'normal','old_real_only'),(25,'balanced','old_25_balanced')]:
            g=previous[(previous.split==split)&(previous.ratio==ratio)&(previous.policy==policy)]
            real=g[g.domain=='real'].iloc[0];event=g[g.domain=='synthetic'].iloc[0]
            rows.append({'split':split,'variant':name,'policy':policy,'real_mae':real.mae,'synthetic_mae':event.mae,
              'recall':event.recall,'precision':event.precision,'synthetic_fpr':event.fpr,'real_fpr':real.fpr,
              **{f'real_mae_{h}':real[f'mae_{h}'] for h in [15,30,60]}})
    e.save_csv(OUT/'comparison.csv',rows)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,3,figsize=(15,8))
    for i,split in enumerate(['validation','test_reused']):
        options=[(v,'sensitivity',NAMES[v]) for v in s.VARIANTS]
        if strict:options.append((strict['variant'],'strict','Ứng viên đạt ràng buộc'))
        for j,(domain,col,title,factor) in enumerate([('real','mae','MAE bình thường (°C)',1),('synthetic','recall','Recall tăng nhanh (%)',100),('synthetic','fpr','FPR trên mô phỏng (%)',100)]):
            ax=axs[i,j];x=np.arange(len(options));ys=[];errs=[]
            for v,p,n in options:
                ys.append(get(a,split,domain,v,p)[col]*factor);errs.append(get(sd,split,domain,v,p)[col]*factor)
            colors=['#9b9b9b','#397faa','#4a9b82','#b87b40']+(['#3f7359'] if strict else [])
            ax.bar(x,ys,yerr=errs,capsize=3,color=colors)
            ax.set_xticks(x,[n for v,p,n in options],rotation=25,ha='right',fontsize=8)
            ax.set_title(('Validation' if i==0 else 'Test cũ, thăm dò')+' — '+title)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            if domain=='real':
                ref=next(r['real_mae'] for r in rows if r['split']==split and r['variant']=='old_real_only')
                ax.axhline(ref,color='#9b3838',ls='--',lw=1,label='LSTM cũ chỉ dữ liệu thật');ax.legend(fontsize=8,frameon=False)
    fig.suptitle('Một LSTM: đặc trưng biến động và phạt bỏ sót; ngưỡng vẫn 0,5°C/15 phút\nThanh sai số = SD giữa 3 seed, không phải khoảng tin cậy',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.92))
    with (OUT/'sensitivity_comparison.png').open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    selected_rows=[r for r in rows if r['variant']==selected['variant'] and r['policy']==selected['policy']]
    selection_details=[]
    for r in selected_rows:
        base=next(v for v in rows if v['split']==r['split'] and v['variant']=='old_real_only')
        old25=next(v for v in rows if v['split']==r['split'] and v['variant']=='old_25_balanced')
        selection_details.append({**r,'normal_mae_change_vs_real_only_pct':100*(r['real_mae']/base['real_mae']-1),
          'per_horizon_no_increase_vs_real_only':{str(h):bool(r[f'real_mae_{h}']<=base[f'real_mae_{h}']) for h in [15,30,60]},
          'recall_improvement_vs_old25_percentage_points':100*(r['recall']-old25['recall'])})
    result={'strict_candidate_available':strict is not None,'selected_for_report':selected,'selected_results':selection_details,
      'selection_based_only_on_validation':True,'test_reused_exploratory':True,'no_integration':True}
    e.save_json(OUT/'findings.json',result)
    text=report_text(rows,result,lock,verification,per,protocol)
    with (OUT/'BAO_CAO_CAI_TIEN_DO_NHAY.txt').open('x',encoding='utf-8') as f:f.write(text)
    e.save_json(OUT/'delivery_manifest.json',{str(p.relative_to(OUT)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(result,indent=2))

def report_text(rows,result,lock,verified,per,protocol):
    chosen=result['selected_for_report'];variant=chosen['variant'];policy=chosen['policy']
    parts=['BÁO CÁO CẢI TIẾN ĐỘ NHẠY LSTM NHIỆT ĐỘ — 06/12/2026 (Asia/Bangkok)',
      'Hoàn tất 12 lượt huấn luyện (4 biến thể × 3 seed), mỗi lượt 60 epoch. Ngưỡng tăng nhanh vẫn là +0.5 °C tại +15 phút. Chưa tích hợp vào hệ thống; dữ liệu, mô hình cũ và môi trường được giữ nguyên.',
      f'Ứng viên báo cáo: {variant}, checkpoint {policy}. Có ứng viên đáp ứng toàn bộ ràng buộc nghiêm ngặt trên validation ở cả ba seed: {result["strict_candidate_available"]}. Nếu False, đây chỉ là ứng viên ưu tiên độ nhạy, không tuyên bố bảo toàn chất lượng bình thường/báo sai.',
      'BẢNG SO SÁNH\nMAE là trung bình ba thời hạn 15/30/60 phút; các chỉ số là trung bình ba lần chạy, không phải ensemble. Recall/precision/FPR dựa trực tiếp trên dự báo nhiệt độ, không lấy từ một đầu phân loại riêng.']
    for split in ['validation','test_reused']:
        lines=[split,'Mô hình | checkpoint | MAE thật °C | MAE mô phỏng °C | recall % | precision % | FPR mô phỏng % | FPR thật %']
        for r in rows:
            if r['split']!=split:continue
            precision='không xác định' if pd.isna(r['precision']) else f'{r["precision"]*100:.2f}'
            lines.append(f'{r["variant"]} | {r["policy"]} | {r["real_mae"]:.5f} | {r["synthetic_mae"]:.5f} | {r["recall"]*100:.2f} | {precision} | {r["synthetic_fpr"]*100:.2f} | {r["real_fpr"]*100:.2f}')
        parts.append('\n'.join(lines))
    for r in result['selected_results']:
        parts.append(f"Ứng viên trên {r['split']}: MAE thật thay đổi {r['normal_mae_change_vs_real_only_pct']:+.2f}% so với mô hình cũ chỉ dữ liệu thật. Kiểm tra không tăng MAE riêng từng thời hạn: {r['per_horizon_no_increase_vs_real_only']}. Recall tăng {r['recall_improvement_vs_old25_percentage_points']:+.2f} điểm phần trăm so với checkpoint cân bằng 25% cũ.")
    for split in ['validation','test_reused']:
        g=per[(per.variant==variant)&(per.policy==policy)&(per.split==split)&(per.domain=='synthetic')].sort_values('seed')
        parts.append(f"Recall từng seed trên {split}: "+', '.join(f"{int(r.seed)}: {r.recall*100:.2f}%" for r in g.itertuples()))
    parts.extend([
      'CẢI TIẾN ĐÃ THỰC HIỆN\nGiữ một LSTM 32 nút ẩn. Thay đầu vào mức nhiệt tuyệt đối bằng bốn kênh: nhiệt so với giá trị cuối đã quan sát, chênh lệch 5 phút, chênh lệch 15 phút, và biến thiên của chênh lệch 5 phút. Tất cả chia cho thang cố định 0.5 °C. LSTM dự báo mức tăng/giảm, sau đó cộng nhiệt độ cuối để có dự báo tuyệt đối. Nhờ vậy mô hình có thể tập trung vào hình dạng biến động, bớt phụ thuộc mức nhiệt nền. Không dùng thêm cảm biến hay dữ liệu tương lai.',
      'Bốn biến thể: original_mse là mô hình cũ được huấn luyện lại với cùng quy trình và tiêu chí chọn mới; relative_mse chỉ đổi đặc trưng/biểu diễn đầu ra; relative_event01 và relative_event03 thêm phạt sự kiện trọng số 0.1 và 0.3. Một LSTM và một head dự báo ba giá trị ở mỗi mô hình. Các seed là lượt lặp thí nghiệm, không phải hệ thống nhiều nhánh.',
      'Loss: MSE theo °C chia phương sai scaler train; cộng lambda × BCEWithLogits((delta dự báo +15 phút - 0.5)/0.1, nhãn delta thực >=0.5), trọng số dương tính 2. Phạt sự kiện vừa đẩy dự báo lên khi bỏ sót vừa đẩy xuống khi báo sai. Logit này chỉ phục vụ huấn luyện, không được trình bày như xác suất đã hiệu chỉnh. Không hạ ngưỡng để làm recall tăng.',
      'Cùng 25% dữ liệu mô phỏng của lần quét trước: 3375 cửa sổ thật, 844 mô phỏng từ đúng prefix cũ; mỗi epoch lấy 3375 mẫu sau trộn, 27 bước optimizer. Cùng 360 phút lịch sử, bước 5 phút, seed 17/29/43, Adam lr .001, weight decay .0001, batch 128, clip 1, đủ 60 epoch. Không đổi bộ sinh và không tạo một test mới có lợi hơn.',
      'CHỌN CHECKPOINT\nTham chiếu chất lượng bình thường là MAE validation từng thời hạn của mô hình cũ 0% (chọn theo bình thường), trung bình ba seed: '+str(protocol['normal_reference_mae_per_horizon'])+'. Mỗi checkpoint strict phải không vượt MAE ở bất kỳ thời hạn nào, không vượt FPR thật tham chiếu và FPR trên các cửa sổ mô phỏng âm tính <=10%. Trong các checkpoint đạt, ưu tiên F2 cao nhất, rồi MAE mô phỏng và MAE thật thấp hơn. F2 nhấn mạnh recall nhưng vẫn tính precision.',
      'Checkpoint sensitivity là chẩn đoán đánh đổi: tối thiểu hóa (1-recall)+FPR mô phỏng+0.1×trung bình tỷ số MAE thật từng thời hạn so với tham chiếu. Nó không bảo đảm đạt strict. Lưu thêm checkpoint MAE bình thường thấp nhất. Chọn họ mô hình bằng validation trước khi tải test; ứng viên strict yêu cầu cả ba seed có checkpoint đủ điều kiện, tránh chọn một seed may mắn.',
      'RỦI RO VÀ GIỚI HẠN\nRecall/FPR mô phỏng chỉ nói về tín hiệu giả định, chưa chứng minh dự báo sự cố ao thật. FPR mô phỏng đo các cửa sổ mà mức tăng 15 phút tới dưới 0.5 °C; những cửa sổ đó có thể đang tăng nhưng sắp dừng. FPR thật được báo riêng. Precision phụ thuộc tỷ lệ sự kiện trong dữ liệu, không thể suy ra precision thực địa từ bộ mô phỏng này.',
      'Validation và test đều đã được dùng ở các vòng thí nghiệm trước; đây là nghiên cứu thích nghi trên cùng dữ liệu, không phải xác nhận ngoài mẫu hoàn toàn mới. Test không dùng chọn mô hình trong lượt này nhưng vẫn phải gọi là thăm dò. Cần dữ liệu mới hoặc các khối thời gian đánh giá xác định trước trước khi quyết định vận hành.',
      'Dữ liệu thật đã lọc chất lượng hồi cứu; chỉ có 409 cửa sổ validation và 146 test đáp ứng lịch sử 6 giờ, nhiều cửa sổ chồng lấn. Chất lượng trên những khoảng được giữ không đại diện cho mọi dữ liệu thực địa. Không có ca tăng nhanh thật đã xác minh trong tập này. Không thể cam kết đoán được một tác động ngoài chưa để lại dấu hiệu. SD giữa 3 seed chỉ là biến động khởi tạo, không phải khoảng tin cậy hay biến động giữa các bộ sinh độc lập.',
      f"KIỂM ĐỊNH\n8 bài kiểm tra cải tiến đã qua; nạp lại trọng số để tái tạo {verified['checkpoint_domain_predictions_reproduced']} lượt dự báo theo tập, tính lại toàn bộ chỉ số/nhãn sự kiện từ CSV, kiểm tra hash {verified['checkpoint_hashes_verified']} checkpoint, tái tạo đặc trưng bằng công thức độc lập, xác minh chọn strict ở từng seed/từng thời hạn và ngân sách học bằng nhau. Hash nguồn và mọi kết quả thí nghiệm trước giữ nguyên.",
      'FILE VÀ TÁI LẬP\nprotocol_locked_before_training.json; selection_locked_before_test.json; models/<variant>_seed<seed>/{normal.pt,sensitivity.pt,strict.pt nếu có,history.csv,info.json}; metrics_per_seed.csv; metrics_mean.csv; metrics_seed_std.csv; predictions.csv; comparison.csv; findings.json; verification.json; sensitivity_comparison.png. Chạy run_sensitive.py --output <thư mục mới> bằng Python môi trường ddos_detection hiện có. Không ghi đè kết quả cũ.',
      'Chưa có reviewer độc lập: lần gọi agent trước bị hệ thống xét duyệt chặn do workspace hết credit. Đã thực hiện kiểm định tại máy, không thử vượt qua chặn này.'
    ])
    return '\n\n'.join(parts)+'\n'

if __name__=='__main__':main()
