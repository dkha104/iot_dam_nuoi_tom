"""Create a Vietnamese research report and static scientific comparison plots."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_experiment_v2 as e

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_v2'
summary=pd.read_csv(OUT/'metrics_summary.csv')
scores=pd.read_csv(OUT/'metrics_per_seed.csv')
pred=pd.read_csv(OUT/'predictions.csv')
labels={'persistence':'Giữ giá trị cuối','linear_trend':'Xu hướng tuyến tính','real':'LSTM: dữ liệu thật','aug10':'LSTM: thật + 10% mô phỏng','aug25':'LSTM: thật + 25% mô phỏng'}
colors={'persistence':'#78838e','linear_trend':'#bd8527','real':'#2775b6','aug10':'#3b9978','aug25':'#9955a4'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def chart(metric,domains,filename):
    fig,axs=plt.subplots(1,len(domains),figsize=(13 if len(domains)>1 else 7,4.8),squeeze=False)
    for ax,domain in zip(axs[0],domains):
        frame=summary[(summary.metric==metric)&(summary.domain==domain)]
        variants=list(frame.variant.unique()); width=.8/len(variants); x=np.arange(3)
        for i,v in enumerate(variants):
            a=frame[frame.variant==v].sort_values('horizon_minutes')
            ax.bar(x+(i-(len(variants)-1)/2)*width,a.mae_mean,width,color=colors[v],label=labels[v],yerr=a.mae_seed_std,capsize=2)
        ax.set_xticks(x,['15 phút','30 phút','60 phút']); ax.set_xlabel('Thời gian dự báo trước')
        ax.set_ylabel('MAE (°C)' if metric=='temperature' else 'MAE (đơn vị pH)')
        ax.set_title(('Test thật đã lọc' if domain=='real_test' else 'Test mô phỏng tăng nhiệt')+f' — {int(frame.n.iloc[0])} cửa sổ')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    handles,names=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=3 if len(domains)>1 else 1,frameon=False,fontsize=9)
    fig.suptitle(('Nhiệt độ' if metric=='temperature' else 'pH')+': sai số thấp hơn là tốt hơn',fontsize=14)
    fig.tight_layout(rect=(0,.16 if len(domains)>1 else .23,1,.94))
    with (OUT/filename).open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
    plt.close(fig)

chart('temperature',['real_test','synthetic_stress_test'],'temperature_comparison.png')
chart('ph',['real_test'],'ph_comparison.png')

def table(metric,domain):
    frame=summary[(summary.metric==metric)&(summary.domain==domain)]
    lines=['Mô hình | MAE +15 phút | MAE +30 phút | MAE +60 phút']
    for v in frame.variant.unique():
        a=frame[frame.variant==v].sort_values('horizon_minutes')
        cells=[f'{r.mae_mean:.6f} ± {r.mae_seed_std:.6f}' if v in ['real','aug10','aug25'] else f'{r.mae_mean:.6f}' for r in a.itertuples()]
        lines.append(labels[v]+' | '+' | '.join(cells))
    return '\n'.join(lines)

means=summary.groupby(['metric','domain','variant']).mae_mean.mean()
def get(domain,v):return float(means.loc[('temperature',domain,v)])
real=get('real_test','real'); stress=get('synthetic_stress_test','real')
v=json.loads((OUT/'local_verification.json').read_text())
report=f'''BÁO CÁO BƯỚC 4–5: LSTM DỮ LIỆU THẬT VÀ BỔ SUNG NHIỆT ĐỘ MÔ PHỎNG
Ngày hoàn thành: 06/12/2026 (Asia/Bangkok)

1. KẾT LUẬN
Đã hoàn tất 24 lượt huấn luyện: 18 lượt chỉ dữ liệu thật (nhiệt độ/pH × 3 độ dài lịch sử × 3 seed), và 6 lượt nhiệt độ có mô phỏng (2 tỷ lệ × 3 seed). Đã lưu trọng số, cấu hình, lịch sử học, dữ liệu mô phỏng, dự đoán và bảng sai số. Chưa tích hợp vào hệ thống, chưa thay đổi cơ sở dữ liệu hay điều khiển phần cứng.

pH: LSTM dữ liệu thật có MAE trung bình ba thời hạn 0.213713 đơn vị pH, thấp hơn giữ giá trị cuối (0.286101) và xu hướng tuyến tính (0.307238) trên tập test đã lọc. Đây là kết quả bước đầu có triển vọng, chưa phải chứng minh vận hành thực tế.

Nhiệt độ: LSTM dữ liệu thật có MAE trung bình {real:.6f} °C. Xu hướng tuyến tính đạt 0.034262 °C và tốt hơn LSTM ở cả ba thời hạn trên tập test này. LSTM chỉ tốt hơn giữ giá trị cuối ở +30 và +60 phút.

Thêm 10% mô phỏng: MAE test thật tăng {(get('real_test','aug10')/real-1)*100:.1f}%, MAE test mô phỏng giảm {(1-get('synthetic_stress_test','aug10')/stress)*100:.1f}% so với LSTM dữ liệu thật.
Thêm 25% mô phỏng: MAE test thật tăng {(get('real_test','aug25')/real-1)*100:.1f}%, MAE test mô phỏng giảm {(1-get('synthetic_stress_test','aug25')/stress)*100:.1f}%.
Không nên chọn mô hình bổ sung mô phỏng này làm mô hình dự báo mặc định. Chưa có bằng chứng lợi ích tổng thể từ cách trộn dữ liệu hiện tại.

Đáng chú ý: trong test mô phỏng có 89/146 cửa sổ tăng ít nhất 0.5 °C trong 15 phút tiếp theo. Tất cả mô hình và đối chứng đều dự báo tăng dưới ngưỡng đó: TP=0, FN=89, FP=0, TN=57; recall=0%. Giảm MAE mô phỏng KHÔNG đồng nghĩa đã dự báo được các ca tăng nhanh. Test thật không có ca đạt ngưỡng này, nên không thể đo recall bất thường trên dữ liệu thật.

2. THIẾT KẾ THÍ NGHIỆM
Nguồn: Aquaponic Fish Pond (Mendeley v2), dữ liệu raw đã chuẩn bị ở bước 1–3.
https://data.mendeley.com/datasets/yd36bx6f8f/2
https://pmc.ncbi.nlm.nih.gov/articles/PMC10293995/
Raw SHA256: ac69aff715a31f3f35439247b02d9e7bf95e409652bf88e5f15329c6effb9dba
Không đưa dữ liệu MongoDB thử dung dịch pH của nhóm vào huấn luyện này. Không có dữ liệu độ đục/độ ẩm đủ điều kiện; TDS không thay thế độ đục.

Dữ liệu lấy trung vị theo phút rồi theo cửa sổ 5 phút; yêu cầu tối thiểu 4 phút có dữ liệu/cửa sổ. Không nội suy qua mất dữ liệu, không nối các phiên mất liên tục. Chia theo thời gian 70/15/15 trên lưới lịch; mọi đầu vào và đích của mỗi cửa sổ cùng một tập. Chuẩn hóa bằng mean/std chỉ fit trên train.
Train đến 06/03/2023 03:40; validation từ 06/03 03:45 đến 14/03 10:45; test từ 14/03 10:50. Múi giờ dữ liệu gốc không rõ, không tự giả định.

Đầu ra trực tiếp: +15, +30, +60 phút. LSTM riêng từng biến, 1 tầng, 32 nút ẩn, Linear 32→3, cộng giá trị cuối làm nhánh residual. Head khởi tạo bằng 0, dự báo ban đầu tương đương giữ giá trị cuối. Adam lr=0.001, weight decay=0.0001, batch=128, MSE chuẩn hóa, clip gradient=1; tối đa 60 epoch, dừng sớm sau 10 epoch không cải thiện validation MAE. Seed 17/29/43. CPU PyTorch 2.8.0, 4 luồng; không cài hay sửa môi trường.

Chọn lịch sử 60/180/360 phút bằng MAE validation trung bình ba seed, ba thời hạn. Dùng cùng giao tập origin validation khi so sánh lịch sử: nhiệt độ 409, pH 71 cửa sổ. Lịch sử được chọn: nhiệt độ 360 phút (72 điểm); pH 180 phút (36 điểm).
Nhiệt độ được chọn: 3375 cửa sổ train, 146 test; pH: 3049 train, 106 test. Các cửa sổ chồng lấn, không phải 146/106 sự kiện độc lập. Chỉ đánh giá trên các cửa sổ đáp ứng lịch sử đã chọn; không tự suy rộng sang các đoạn ngắn hơn bị loại.
Đối chứng: giữ giá trị cuối; hồi quy tuyến tính OLS trên 12 điểm cuối (1 giờ). Đối chứng và LSTM được đánh giá cùng origin/đích.

3. XỬ LÝ pH BẤT THƯỜNG
Giữ nguyên dữ liệu gốc và bảng cờ chất lượng. Loại khỏi tập học/dự báo sạch các khoảng pH <6 hoặc >10, có giá trị raw ngoài 0–14, nhiễu trong phút lớn, hoặc thay đổi tuyệt đối >=1 đơn vị/15 phút; mở rộng vùng xem xét 15 phút trước và 30 phút sau. Mức thay đổi >=0.5/15 phút chỉ là cờ thông tin nếu chưa vi phạm quy tắc khác. Không ép pH về biên, không gán nguyên nhân hóa chất/hỏng cảm biến khi thiếu nhãn xác minh.
Ngưỡng 6–10 là giả định sàng lọc của thí nghiệm, không phải quy chuẩn an toàn hay chứng cứ thiết bị hỏng. Bộ lọc có ngữ cảnh hồi cứu, nên tập test được chọn theo chất lượng sau khi có dữ liệu. Điểm số chỉ áp dụng trên tập sạch được chọn, không đại diện cho mọi pH ngoài thực địa và không chứng minh mô hình xử lý được các đoạn đã loại. Không sinh pH để train trong bước này.

4. DỮ LIỆU NHIỆT ĐỘ MÔ PHỎNG
Chỉ lấy nền từ train để sinh dữ liệu train. Tạo 844 cửa sổ mô phỏng (25% của 3375); nhánh 10% dùng 338 cửa sổ đầu của cùng pool. Đây là tỷ lệ so với số cửa sổ thật, tương ứng khoảng 9.1% và 20.0% trong pool kết hợp.
Ba dạng: tăng rồi giữ, tăng gia tốc rồi giữ, tăng rồi hồi phục. Mức tăng danh nghĩa 0.25/0.5/1 °C mỗi 15 phút, pha tăng 30/45/60 phút; thêm nhiễu nhỏ. Biến động đã xuất hiện 10–30 phút trước thời điểm dự báo. Tốc độ danh nghĩa là tham số đường cong; tốc độ tức thời của dạng gia tốc thay đổi.
Đây là tín hiệu cộng giả định trên nền thật, chưa được xác thực bằng vật lý ao. Các cửa sổ lấy từ nền chồng lấn, không phải 844 chuỗi thực địa độc lập. Mô hình không có thông tin để dự báo một tác động bên ngoài hoàn toàn chưa xuất hiện.
Mỗi epoch trộn pool rồi lấy 3375 mẫu, cùng số bước tối ưu tối đa cho A/B/C; số epoch thực tế thay đổi theo dừng sớm. Cùng kiến trúc, seed khởi tạo, scaler và validation thật. Không refit scaler bằng dữ liệu tự sinh.
Test mô phỏng dùng 146 nền chỉ từ test; tham số tốc độ 0.35/0.75/0.9 °C mỗi 15 phút và thời gian tăng 35/50/65 phút được giữ khác train. Cùng họ đường cong, không phải kiểm chứng trên loại sự kiện hoàn toàn mới. Nền test thật/mô phỏng liên quan trực tiếp; hai tập là đối chứng cặp, không độc lập. Không dùng test để chọn checkpoint hoặc chỉnh tham số.
Tất cả checkpoint augmentation tốt nhất đều ở epoch 1 theo validation thật; validation xấu đi khi học tiếp. Điều này cho thấy phân bố mô phỏng hiện tại xung đột với tiêu chí dự báo bình thường. Thí nghiệm chưa tối ưu riêng mục tiêu dự báo sự cố; không kết luận mọi phương pháp sinh dữ liệu đều thất bại.

5. KẾT QUẢ CHI TIẾT
MAE càng thấp càng tốt. Dấu ± là độ lệch chuẩn giữa 3 seed (ddof=0), KHÔNG phải khoảng tin cậy thống kê. Giá trị bảng là trung bình chỉ số của từng mô hình, không phải dự đoán ensemble. RMSE và bias có trong CSV.

NHIỆT ĐỘ — TEST THẬT (°C; 146 cửa sổ)
{table('temperature','real_test')}

NHIỆT ĐỘ — TEST MÔ PHỎNG (°C; 146 cửa sổ)
{table('temperature','synthetic_stress_test')}

pH — TEST THẬT (đơn vị pH; 106 cửa sổ)
{table('ph','real_test')}

6. KHUYẾN NGHỊ VÀ GIỚI HẠN
Giữ LSTM pH dữ liệu thật làm ứng viên nghiên cứu; giữ LSTM nhiệt độ thật làm mốc so sánh và tiếp tục so với xu hướng tuyến tính. Chưa chọn augmented LSTM cho triển khai. Chưa tích hợp, chưa huấn luyện bộ phân loại nguyên nhân sự cố.
Nếu tiếp tục nghiên cứu: đăng ký một thí nghiệm mới có validation sự kiện tách riêng từ train, kiểm soát chất lượng dự báo bình thường và recall tăng nhanh đồng thời; xem xét mức mô phỏng nhẹ hơn, tỷ lệ nhỏ hơn hoặc mô hình riêng cho chế độ sự kiện. Vì test hiện tại đã xem, các quyết định mới cần tập holdout khác hoặc đánh giá cuốn chiếu được xác định trước; không chỉnh trên test rồi coi đó là kiểm chứng độc lập.
Nguồn thật chỉ bao phủ nhiệt độ khoảng 21.63–27.19 °C, có nhiều mất dữ liệu; chưa có sự kiện tăng nhiệt nhanh được xác minh. Sai số thấp trên tập nhỏ đã lọc không bảo đảm cho ao của nhóm, điều kiện nóng hơn hoặc cảm biến khác. Không có nhãn nguyên nhân và độ đục để xác nhận bốn tình huống trong hình. Mục tiêu dự báo chuỗi 5 phút cũng khác phân loại sự kiện dưới giây/phút.

7. KIỂM ĐỊNH, TÁI LẬP VÀ FILE
8 bài kiểm tra mã thí nghiệm đã qua, gồm hồi quy lỗi kiểu thời gian. Script kiểm định riêng đã tính lại {v['score_rows_recomputed']} dòng MAE/RMSE/bias, thống kê ngưỡng tăng nhanh, bảng tổng hợp; nạp lại trọng số để tái tạo {v['checkpoint_domain_evaluations_reproduced']} lượt mô hình/tập đánh giá; xác minh SHA256 toàn bộ 24 checkpoint và dữ liệu chuẩn bị; kiểm tra liên kết nguồn và nhất quán X/y mô phỏng. Đây là tự kiểm định tại máy, không phải đánh giá bởi reviewer độc lập.
Lượt chạy đầu dừng sau khi lưu đủ 18 mô hình thật vì pandas từ chối numpy.str_ ở bước sinh dữ liệu. Bản v2 chỉ chuyển timestamp sang str. Giữ nguyên toàn bộ bản v1, nạp lại và kiểm tra validation của 18 checkpoint khớp trước khi chạy tiếp 6 mô hình augmented. Không đổi giao thức học hay dùng test để sửa mô hình. resume_provenance.json ghi nguồn gốc đầy đủ; completion.json trong v2 đo thời gian lượt tiếp tục, không phải tổng thời gian mọi lượt cũ.

Các file trong results_v2:
- models/: trọng số state_dict weights.pt, scaler/cấu hình model_info.json và history.csv.
- protocol_locked_before_training.json; selection_locked_before_test.json; training_runs.json.
- synthetic_train_pool_25pct.npz; synthetic_stress_test.npz; hai CSV lineage.
- predictions.csv; metrics_per_seed.csv; metrics_summary.csv.
- local_verification.json; resume_provenance.json; completion.json.
- temperature_comparison.png; ph_comparison.png.

Chạy lại toàn bộ vào một thư mục MỚI (runner từ chối ghi đè):
python -B data_train/experiments/lstm_20261206_01/run_experiment_v2.py --dataset data_train/prepared/aquaponic_20261206_01/dataset_v1 --output <thu_muc_ket_qua_moi>
Môi trường đã dùng: C:/Users/Lenovo/miniconda3/envs/ddos_detection/python.exe.
Không xóa hay ghi đè kết quả cũ. verify_results.py và build_report.py cũng ghi file mới theo chế độ exclusive; không chạy lại vào cùng vị trí nếu file đầu ra đã có.

Giới hạn rà soát: yêu cầu gọi agent kiểm tra độc lập chưa được thực hiện vì automatic approval review báo workspace hết credit. Đây là lỗi xét duyệt, không phải kết luận thao tác không an toàn. Các kiểm định tại máy nêu trên đã hoàn tất.
'''
with (OUT/'BAO_CAO_KET_QUA.txt').open('x',encoding='utf-8') as f:f.write(report)
e.save_json(OUT/'delivery_manifest.json',{str(p.relative_to(OUT)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()})
print('Created report, two plots and delivery checksum manifest.')

if __name__=='__main__':pass
