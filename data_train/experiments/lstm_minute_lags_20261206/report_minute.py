"""Report matched native-minute lag comparisons; all outputs exclusive."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_minute as s
from report_text import narrative
e=s.e;OUT=s.ROOT/'results_v1'
LABELS={'lags_5_15':'5–15 phút','lags_1':'1 phút','lags_2':'2 phút','lags_3':'3 phút','lags_30':'30 phút',
        'lags_1_2_3':'1–2–3 phút','lags_1_2_3_30':'1–2–3–30 phút'}

def main():
    verified=json.loads((OUT/'verification.json').read_text());assert verified['all_checks_passed']
    audit=json.loads((OUT/'data_audit.json').read_text());lock=json.loads((OUT/'selection_locked_before_test.json').read_text())
    av=pd.read_csv(OUT/'metrics_mean.csv');std=pd.read_csv(OUT/'metrics_seed_std.csv');per=pd.read_csv(OUT/'metrics_per_seed.csv')
    def get(frame,split,domain,arm,policy):
        d=frame[(frame.split==split)&(frame.domain==domain)&(frame.arm==arm)&(frame.policy==policy)]
        assert len(d)==1
        return d.iloc[0]
    rows=[]
    for split in ['validation','test']:
        for arm in s.ARMS:
            for policy in (['normal'] if arm=='real_only' else ['diagnostic','strict']):
                if per[(per.split==split)&(per.arm==arm)&(per.domain=='real')&(per.policy==policy)].seed.nunique()!=3:continue
                real=get(av,split,'real',arm,policy);core=get(av,split,'core',arm,policy);hard=get(av,split,'hard',arm,policy)
                baseline=get(av,split,'real','real_only','normal')
                rows.append({'split':split,'arm':arm,'policy':policy,'normal_mae':real.mae,'core_mae':core.mae,'core_recall':core.recall,
                  'core_precision':core.precision,'core_fpr':core.fpr,'hard_fpr':hard.fpr,'normal_fpr':real.fpr,
                  'normal_change_pct':100*(real.mae/baseline.mae-1),
                  'normal_all_horizons_no_increase':bool(all(real[f'mae_{h}']<=baseline[f'mae_{h}']+1e-12 for h in [15,30,60])),
                  **{f'mae_{h}':real[f'mae_{h}'] for h in [15,30,60]}})
    e.save_csv(OUT/'comparison.csv',rows)
    chosen=lock['strict_selected'] or lock['diagnostic_selected']
    feature_candidates=[a for a in lock['diagnostic_candidates'] if a['arm'] in LABELS]
    best_feature=min(feature_candidates,key=lambda a:a['diagnostic_score'])
    selected_rows=[r for r in rows if r['arm']==chosen['arm'] and r['policy']==chosen['policy']]
    result={'strict_candidate_available':lock['strict_selected'] is not None,'selected_for_report':chosen,'best_feature_diagnostic':best_feature,
      'selected_results':selected_rows,'not_integrated':True,'same_native_minute_targets_all_arms':True,
      'older_five_minute_scores_not_directly_comparable':True,'test_calendar_previously_explored':True}
    e.save_json(OUT/'findings.json',result)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,4,figsize=(17,8))
    configs=[('real','mae','MAE bình thường (°C)',1),('core','recall','Recall tăng nhanh (%)',100),('core','fpr','Báo sai: nhóm tăng (%)',100),('hard','fpr','Báo sai: ca dễ nhầm (%)',100)]
    for i,split in enumerate(['validation','test']):
        for j,(domain,col,title,factor) in enumerate(configs):
            ax=axs[i,j];names=list(LABELS);values=[get(av,split,domain,arm,'diagnostic')[col]*factor for arm in names]
            errors=[get(std,split,domain,arm,'diagnostic')[col]*factor for arm in names]
            colors=['#a9a9a9']+['#397c9a']*6
            colors[names.index(best_feature['arm'])]='#b87937'
            ax.bar(np.arange(7),values,yerr=errors,color=colors,capsize=2)
            ax.set_xticks(np.arange(7),[LABELS[a] for a in names],rotation=40,ha='right',fontsize=8)
            ax.set_title(('Validation' if i==0 else 'Test thăm dò')+' — '+title,fontsize=10)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            if domain=='real':ax.axhline(get(av,split,'real','real_only','normal').mae,color='#9d3d3d',ls='--',lw=1)
            elif col=='recall':ax.axhline(80,color='#9d3d3d',ls='--',lw=1)
            else:ax.axhline(10,color='#9d3d3d',ls='--',lw=1)
    fig.suptitle('So sánh khoảng biến động trên cùng dữ liệu phút và lịch sử 60 phút\nCheckpoint chẩn đoán; thanh sai số = SD giữa 3 seed',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.93))
    with (OUT/'lag_comparison.png').open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4.7))
    names=['real_only','ordinary_5_15','hard_5_15_mse','lags_5_15']
    labels=['Chỉ dữ liệu thật','Mô phỏng thường','Thêm ca dễ nhầm','Thêm phạt báo sai']
    for ax,(domain,col,title,factor) in zip(axs,configs[:3]):
        vals=[get(av,'validation',domain,a,'normal' if a=='real_only' else 'diagnostic')[col]*factor for a in names]
        errs=[get(std,'validation',domain,a,'normal' if a=='real_only' else 'diagnostic')[col]*factor for a in names]
        ax.bar(np.arange(4),vals,yerr=errs,capsize=3,color=['#aaa','#397c9a','#64977e','#b87937'])
        ax.set_xticks(np.arange(4),labels,rotation=25,ha='right',fontsize=9);ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Tách ảnh hưởng dữ liệu và hàm lỗi — cùng đặc trưng 5–15 phút, validation',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.92))
    with (OUT/'data_loss_ablation.png').open('xb') as f:fig.savefig(f,format='png',dpi=160,bbox_inches='tight')
    plt.close(fig)
    report=narrative(rows,result,audit,verified,per,lock)
    with (OUT/'BAO_CAO_DAC_TRUNG_PHUT.txt').open('x',encoding='utf-8') as f:f.write(report)
    e.save_json(OUT/'delivery_manifest.json',{str(p.relative_to(OUT)).replace('\\','/'):{'sha256':e.sha(p),'bytes':p.stat().st_size} for p in OUT.rglob('*') if p.is_file()})
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
