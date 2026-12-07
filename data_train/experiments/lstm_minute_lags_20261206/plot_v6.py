from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=Path(__file__).resolve().parent/'alarm_v6'
b=pd.read_csv(p/'baseline_summary.csv').mean(numeric_only=True)
a=pd.read_csv(p/'test_summary_mean.csv').set_index('arm')
m=pd.read_csv(p/'metrics_mean.csv').set_index(['family','arm'])
arms=['head','features','uni','bi']
labels=['Quy tắc V5','Thêm đầu\ncảnh báo','Thêm\nđặc trưng','LSTM mới\nmột chiều','BiLSTM mới']
values=[[b.recall]+[a.loc[k,'recall'] for k in arms],
        [b.macro_fpr]+[a.loc[k,'macro_fpr'] for k in arms],
        [0]+[m.loc[('natural_diurnal',k),'fpr'] for k in arms]]
titles=['Recall gộp (%)','Báo sai trung bình từng nhóm (%)','Báo sai dao động ngày đêm (%)']
fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
for ax,val,title in zip(axes,values,titles):
    bars=ax.bar(labels,[100*v for v in val],color=['#888888','#357a6b','#659985','#849db4','#b1936c'])
    ax.bar_label(bars,fmt='%.1f',padding=3);ax.set_title(title);ax.tick_params(axis='x',labelrotation=20)
    ax.spines[['top','right']].set_visible(False);ax.set_ylim(0,max(val)*125+2);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('V6: cùng bộ test mới, trung bình ba seed\nDự báo nhiệt độ giữ nguyên V5; chất lượng cảnh báo được chấm riêng')
with (p/'comparison_v6.png').open('xb') as f:fig.savefig(f,format='png',dpi=150)
print('Saved comparison_v6.png')
