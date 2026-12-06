"""Add a concise findings note and a plot with separated annotations; preserve originals."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_sweep as s
e=s.e;OUT=s.ROOT/'results_v1'
a=pd.read_csv(OUT/'comparison_table.csv')
v=a[(a.policy=='balanced')&(a.split=='validation')].set_index('ratio')
t=a[(a.policy=='balanced')&(a.split=='test_reused')].set_index('ratio')
lock=json.loads((OUT/'selection_locked_before_test.json').read_text())['selection']['balanced']
front=lock['knee']['pareto_ratios']
points=v.loc[front,['normal_mae','synthetic_mae']].to_numpy()
z=(points-points.min(axis=0))/np.ptp(points,axis=0)
distance=(1-z[:,0]-z[:,1])/np.sqrt(2)
weak=int(front[int(np.argmax(distance))])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(9,6))
ax.plot(v.loc[front,'normal_mae'],v.loc[front,'synthetic_mae'],color='#407b9d',alpha=.55,label='Đường Pareto')
ax.scatter(v.normal_mae,v.synthetic_mae,color='#407b9d',s=55)
offset={0:(10,5),15:(-15,20),20:(-35,14),25:(-38,-24),30:(12,10),35:(-48,23),40:(12,18),45:(10,-23),50:(-23,-24)}
for ratio,row in v.iterrows():
    ax.annotate(f'{ratio}%',(row.normal_mae,row.synthetic_mae),xytext=offset[int(ratio)],textcoords='offset points',arrowprops={'arrowstyle':'-','color':'#a5a5a5','lw':.6})
ax.scatter([v.loc[weak,'normal_mae']],[v.loc[weak,'synthetic_mae']],s=220,facecolors='none',edgecolors='#b86632',linewidths=2,label=f'{weak}%: điểm gãy yếu, chưa đạt tiêu chí khuỷu tay')
ax.set_xlabel('MAE validation thật, trung bình 15/30/60 phút (°C)')
ax.set_ylabel('MAE validation mô phỏng, trung bình 15/30/60 phút (°C)')
ax.set_title('Chưa tìm thấy điểm khuỷu tay ổn định\nCheckpoint cân bằng; trung bình 3 seed',pad=15)
ax.grid(alpha=.2);ax.margins(x=.15,y=.13);ax.legend(loc='upper right',frameon=False,fontsize=9)
fig.tight_layout()
with (OUT/'pareto_readable.png').open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
plt.close(fig)
lines=['KẾT QUẢ CHÍNH — QUÉT TỶ LỆ MÔ PHỎNG 15–50%',
 'Đã hoàn tất 27 lượt (9 mức gồm 0% đối chứng × 3 seed), mỗi lượt 60 epoch. Lưu 54 checkpoint theo hai tiêu chí. Không tích hợp vào hệ thống.',
 'Kết luận: chưa có điểm khuỷu tay rõ và ổn định. Không có tỷ lệ 15–50% nào đạt mục tiêu vừa cải thiện sự kiện vừa bảo toàn sai số bình thường trong thí nghiệm này.',
 f'Điểm gãy yếu nhất đáng xem xét nằm tại {weak}%: khoảng cách chuẩn hóa {max(distance):.5f}, dưới ngưỡng 0.05 đã khóa trước khi chạy. Con số sát ngưỡng không chứng minh hoàn toàn không có độ cong; nó cho thấy kết luận khuỷu tay phụ thuộc tiêu chí. Khuỷu tay từng seed là 15%, 50%, 15%, nên không ổn định.',
 'Bảng chính dưới đây dùng checkpoint cân bằng và validation (nơi chọn tỷ lệ), trung bình 3 seed. MAE trung bình ba thời hạn 15/30/60 phút, đơn vị °C; recall là tỷ lệ bắt được cửa sổ tăng >=0.5 °C ở +15 phút.',
 'Tỷ lệ | MAE thật | MAE mô phỏng | Recall mô phỏng (%) | FPR mô phỏng (%)']
for r,row in v.iterrows():lines.append(f'{int(r)}% | {row.normal_mae:.5f} | {row.synthetic_mae:.5f} | {row.recall*100:.2f} | {row.synthetic_fpr*100:.2f}')
lines.extend([
 f'25%: MAE bình thường tăng {v.loc[25,"normal_mae_change_pct"]:.1f}% so với 0%; MAE mô phỏng giảm {-v.loc[25,"synthetic_mae_change_pct"]:.1f}%; recall trung bình {v.loc[25,"recall"]*100:.2f}%. Recall này do một seed đạt 83.19%, hai seed còn lại 0%; không phải ba mô hình đều bắt được khoảng 28%.',
 f'Test cũ tại 25%: MAE thật {t.loc[25,"normal_mae"]:.5f} °C, MAE mô phỏng {t.loc[25,"synthetic_mae"]:.5f} °C, recall {t.loc[25,"recall"]*100:.2f}%. Đây là kiểm tra thăm dò trên test đã xem trước, không dùng để chọn lại tỷ lệ hay khẳng định hiệu quả thực địa.',
 'Cả chính sách chọn theo bình thường và chọn cân bằng đều cho 0% là điểm số tổng hợp tốt nhất. Không tỷ lệ augmented nào vượt qua kiểm tra giữ nguyên MAE từng thời hạn/FPR thật; ngay cả nới MAE thêm tối đa 5% từng thời hạn vẫn không có tỷ lệ augmented đạt. 0% bảo vệ dự báo bình thường nhưng chưa giải quyết tăng nhanh.',
 'Nếu tiếp tục nghiên cứu riêng một tỷ lệ trong 15–50%, có thể giữ 25% làm ứng viên thăm dò vì có điểm gãy yếu và dùng ít mô phỏng hơn 45–50%; đây không phải chọn mô hình triển khai. Chỉ quét thêm tỷ lệ chưa giải quyết được sự xung đột của mục tiêu học trong cấu hình hiện tại. Đánh giá hướng thay hàm lỗi/đặc trưng cần một thí nghiệm khác với validation theo thời gian và giới hạn suy giảm được định trước.',
 'Đã kiểm định lại 224 dòng chỉ số, tái tạo 216 lượt checkpoint/tập dự báo, kiểm tra 54 hash trọng số và nguồn dữ liệu bất biến. 23 bài kiểm tra thuộc ba bộ dữ liệu/thí nghiệm đều đạt. Mô phỏng không phải sự kiện thật; cửa sổ chồng lấn không độc lập; SD giữa seed không phải khoảng tin cậy.',
 'File đọc tiếp: BAO_CAO_QUET_TY_LE.txt, comparison_table.csv, normal_quality_crosscheck.csv, validation_ratio_curves.png, pareto_readable.png, reused_test_curves.png. Mọi kết quả cũ được giữ nguyên.',
 'Chưa có reviewer độc lập: yêu cầu gọi agent trước đó bị hệ thống xét duyệt chặn vì workspace hết credit; đã hoàn tất kiểm định tại máy, không thử vượt qua chặn này.'
])
with (OUT/'TOM_TAT_KET_QUA.txt').open('x',encoding='utf-8') as f:f.write('\n\n'.join(lines)+'\n')
e.save_json(OUT/'delivery_manifest_final.json',{str(p.relative_to(OUT)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()})
print('Added concise findings and readable plot; original files preserved.')
