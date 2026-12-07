from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p=Path(__file__).resolve().parent/'guarded_v5'
d=pd.read_csv(p/'metrics_mean.csv')
groups=['early_onset','sigmoid_heating','heldout_exponential','heldout_turnaround','threshold_linear','threshold_saturation','threshold_turnaround','novel_logistic_decay']
labels=['Mới tăng','Chữ S','Bão hòa','Quay đầu','Sát ngưỡng\ntuyến tính','Sát ngưỡng\nbão hòa','Sát ngưỡng\nquay đầu','Logistic suy giảm\nchưa học']
fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
for ax,metric,title,limit in zip(axes,['recall','fpr'],['Recall tăng nhanh (%)','Tỷ lệ báo sai (%)'],[80,10]):
    for j,version in enumerate(['v4','v5']):
        frame=d[d.version==version].set_index('family').loc[groups]
        ax.bar(np.arange(len(groups))+(j-.5)*.36,frame[metric]*100,.36,label=version.upper(),color=['#889aaf','#246e60'][j])
    ax.axhline(limit,color='#b23b3b',linestyle='--',linewidth=1)
    ax.set_xticks(np.arange(len(groups)),labels);ax.set_ylabel(title);ax.set_ylim(0,105)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.legend()
fig.suptitle('V4 và V5 trên cùng bộ kiểm chứng mô phỏng mới\nTrung bình ba seed; không phải kết quả thực địa')
out=p/'comparison_v5.png'
with out.open('xb') as f:fig.savefig(f,format='png',dpi=150)
print('Saved comparison_v5.png')
