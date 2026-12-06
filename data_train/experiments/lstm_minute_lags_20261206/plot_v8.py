from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent/'alarm_v8'
d=pd.read_csv(p/'test_summary_mean.csv').set_index('arm')
groups=['full','lag3_15_30','lag1_5_15_30','lag5_15_30','lag3_15']
labels=['1/2/3/5/15/30','3/15/30','1/5/15/30','5/15/30','3/15']
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,metric,title in zip(axes,['recall','macro_fpr'],['Recall gộp (%)','Báo sai trung bình từng nhóm (%)']):
    for mode,shift,color,label in [('plain',-.18,'#8195aa','Không thêm đặc trưng'),('combo',.18,'#357a6b','Thêm độ cong + nhiễu')]:
        vals=d.loc[[g+'_'+mode for g in groups],metric]*100
        bars=ax.bar(np.arange(5)+shift,vals,.36,color=color,label=label)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(np.arange(5),labels);ax.set_xlabel('Kênh chênh lệch bậc nhất giữ lại (phút)')
    ax.set_title(title);ax.set_ylim(0,105 if metric=='recall' else max(d[metric])*125+2)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.legend(loc='upper right')
fig.suptitle('V8: rút gọn đầu vào nhánh cảnh báo — cùng bộ test mới, trung bình ba seed\nCác kênh 45/60 phút và sai phân bậc hai vẫn giữ; dự báo nhiệt độ V5 đóng băng')
with (p/'lag_feature_comparison_v8.png').open('xb') as f:fig.savefig(f,format='png',dpi=150)
print('Saved lag_feature_comparison_v8.png')
