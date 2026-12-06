from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent/'alarm_v7'
d=pd.read_csv(p/'test_summary_mean.csv').set_index('arm')
groups=['slope','curvature','residual_noise','peak_turn','persistence','sensor_quality']
labels=['Độ dốc','Độ cong /\ngiảm tốc','Nhiễu quanh\nxu hướng','Đỉnh /\nquay đầu','Liên tục\ntăng–giảm','Dấu hiệu\ncảm biến']
fig,axes=plt.subplots(2,1,figsize=(13,9),layout='constrained')
for ax,prefix,base,title in zip(axes,['add_','drop_'],['none','all'],['Thêm riêng từng nhóm so với không thêm đặc trưng','Bỏ từng nhóm khỏi bộ đầy đủ']):
    arms=[base]+[prefix+g for g in groups];x=np.arange(7)
    for shift,col,color,name in [(-.18,'recall','#357a6b','Recall gộp'),(.18,'macro_fpr','#b88f63','Báo sai trung bình từng nhóm')]:
        bars=ax.bar(x+shift,d.loc[arms,col]*100,.36,label=name,color=color)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_xticks(x,[('Không thêm' if base=='none' else 'Bộ đầy đủ')]+labels)
    ax.set_ylim(0,105);ax.set_ylabel('%');ax.set_title(title);ax.legend(loc='upper right')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('V7: cùng bộ test mới, trung bình ba seed\nNhóm được chọn bằng validation trước test; mọi dự báo nhiệt độ giữ nguyên V5')
with (p/'feature_ablation_v7.png').open('xb') as f:fig.savefig(f,format='png',dpi=150)
print('Saved feature_ablation_v7.png')
