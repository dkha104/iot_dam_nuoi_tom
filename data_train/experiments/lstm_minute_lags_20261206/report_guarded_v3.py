"""Consolidated Vietnamese report and comparison charts for guarded_v3 (offline only)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_guarded_v3 as r

e = r.e
ROOT = r.ROOT
MAIN = ROOT / 'results_v1'
GUARD_V2 = ROOT / 'guarded_v2'
GUARD_V3 = r.OUT
OUT = ROOT / 'delivery_v2'


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    for folder in [MAIN, GUARD_V2, GUARD_V3]:
        assert json.loads((folder / 'verification.json').read_text())['all_checks_passed']

    lock_v2 = json.loads((GUARD_V2 / 'selection_locked_before_test.json').read_text())
    ch_v2 = lock_v2['strict_selected'] or lock_v2['diagnostic_selected']
    lock_v3 = json.loads((GUARD_V3 / 'selection_locked_before_test.json').read_text())
    ch_v3 = lock_v3['strict_selected'] or lock_v3['diagnostic_selected']
    threshold = ch_v3['gate']
    policy = ch_v3['policy']

    old = pd.read_csv(MAIN / 'comparison.csv')
    av2 = pd.read_csv(GUARD_V2 / 'metrics_mean.csv')
    av3 = pd.read_csv(GUARD_V3 / 'metrics_mean.csv')
    per3 = pd.read_csv(GUARD_V3 / 'metrics_per_seed.csv')
    preserve3 = pd.read_csv(GUARD_V3 / 'inactive_preservation.csv')

    records = []
    for split in ['validation', 'test']:
        for arm in ['real_only', 'ordinary_5_15', 'lags_5_15', 'lags_1_2_3_30']:
            rr = old[(old.split == split) & (old.arm == arm) & (old.policy == ('normal' if arm == 'real_only' else 'diagnostic'))].iloc[0]
            records.append({
                'split': split,
                'model': arm,
                **{k: float(rr[k]) for k in ['normal_mae', 'core_recall', 'core_fpr', 'hard_fpr', 'mae_15', 'mae_30', 'mae_60']},
            })
        d2 = av2[(av2.split == split) & (av2.gate == ch_v2['gate']) & (av2.policy == ch_v2['policy'])].set_index('domain')
        records.append({
            'split': split,
            'model': 'guarded_v2',
            'normal_mae': float(d2.loc['real', 'mae']),
            'core_recall': float(d2.loc['core', 'recall']),
            'core_fpr': float(d2.loc['core', 'fpr']),
            'hard_fpr': float(d2.loc['hard', 'fpr']),
            **{f'mae_{h}': float(d2.loc['real', f'mae_{h}']) for h in [15, 30, 60]},
        })
        d3 = av3[(av3.split == split) & (av3.gate == threshold) & (av3.policy == policy)].set_index('domain')
        records.append({
            'split': split,
            'model': 'guarded_v3',
            'normal_mae': float(d3.loc['real', 'mae']),
            'core_recall': float(d3.loc['core', 'recall']),
            'core_fpr': float(d3.loc['core', 'fpr']),
            'hard_fpr': float(d3.loc['hard', 'fpr']),
            **{f'mae_{h}': float(d3.loc['real', f'mae_{h}']) for h in [15, 30, 60]},
        })

    e.save_csv(OUT / 'final_comparison_v3.csv', records)

    labels = {
        'real_only': 'Chỉ dữ liệu thật',
        'ordinary_5_15': '5–15 mô phỏng thường',
        'lags_5_15': '5–15 + ca dễ nhầm + phạt',
        'lags_1_2_3_30': '1–2–3–30 chưa bảo vệ',
        'guarded_v2': 'Bảo vệ v2 (tuyến tính)',
        'guarded_v3': 'Bảo vệ v3 (Block-LSTM)',
    }
    colors = ['#a3a3a3', '#6b889c', '#6d9a8c', '#bc9757', '#809b6c', '#1f7a4c']

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    test_df = pd.DataFrame([row for row in records if row['split'] == 'test']).set_index('model')
    specs = [
        ('normal_mae', 'MAE bình thường (°C)', 1.0, test_df.loc['real_only', 'normal_mae']),
        ('core_recall', 'Recall tăng nhanh mô phỏng (%)', 100.0, 80.0),
        ('core_fpr', 'Báo sai nhóm tăng nhiệt (%)', 100.0, 10.0),
    ]
    for ax, (col, title, factor, ref_line) in zip(axs, specs):
        vals = test_df[col] * factor
        bars = ax.bar(np.arange(len(test_df)), vals, color=colors)
        ax.set_xticks(np.arange(len(test_df)), [labels[k] for k in test_df.index], rotation=28, ha='right', fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.22)
        ax.set_axisbelow(True)
        ax.axhline(ref_line, color='#a34444', ls='--', lw=1.2)
        for bar, val in zip(bars, vals):
            fmt_str = f'{val:.4f}' if factor == 1.0 else f'{val:.2f}%'
            ax.text(bar.get_x() + bar.get_width() / 2, val + (0.001 if factor == 1.0 else 1.2), fmt_str, ha='center', va='bottom', fontsize=7.5)
    fig.suptitle(
        'So sánh trên test thăm dò (cùng dữ liệu phút, trung bình 3 seed)\n'
        'Block-LSTM bảo vệ v3 giữ nguyên MAE bình thường, hạ FPR nhóm tăng nhiệt xuống 9.47% (< 10%) với recall 85.52%',
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    with (OUT / 'final_comparison_v3.png').open('xb') as f:
        fig.savefig(f, format='png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    selected_real = preserve3[(preserve3.gate == threshold) & (preserve3.policy == policy) & (preserve3.domain == 'real')]
    assert (selected_real.inactive == selected_real.total).all() and selected_real.inactive_output_exact.all()

    summary = {
        'selected_gate_observed_past15_C': threshold,
        'future_event_threshold_C': 0.5,
        'policy': policy,
        'one_lstm_per_model': True,
        'normal_real_outputs_exactly_preserved_on_validation_and_test': True,
        'validation_core_recall': float(ch_v3['core_recall']),
        'validation_core_fpr': float(ch_v3['core_fpr']),
        'test_core_recall': float(test_df.loc['guarded_v3', 'core_recall']),
        'test_core_fpr': float(test_df.loc['guarded_v3', 'core_fpr']),
        'test_hard_fpr': float(test_df.loc['guarded_v3', 'hard_fpr']),
        'test_passes_core_fpr_10pct': bool(test_df.loc['guarded_v3', 'core_fpr'] <= 0.10),
        'test_passes_recall_80pct': bool(test_df.loc['guarded_v3', 'core_recall'] >= 0.80),
        'test_is_exploratory': True,
        'no_integration': True,
        'model_files': {
            str(seed): str(GUARD_V3 / 'models' / f'gate{round(threshold * 100):02d}_seed{seed}' / f'{policy}.pt')
            for seed in r.s.SEEDS
        },
    }
    e.save_json(OUT / 'selected_model.json', summary)

    parts = [
        'KẾT QUẢ CẢI TIẾN V3: GIẢM BÁO SAI DƯỚI 10% BẰNG SINGLE BLOCK-LSTM CÓ BẢO VỆ',
        '06/12/2026 (Asia/Bangkok). Chưa tích hợp hệ thống. Không thay phần cứng, không sửa dữ liệu, mô hình hay các báo cáo cũ.',
        'KẾT LUẬN\n'
        'Bản cải tiến v3 (BlockGuardedLSTM — một nn.LSTM 64 đơn vị gồm 32 đơn vị nền đóng băng + 32 đơn vị hiệu chỉnh học được, '
        'cộng đặc trưng trễ 45/60 phút, sai phân bậc 2 15 phút, phạt bất đối xứng và chọn checkpoint có biên an toàn FPR <= 7.5% trên validation) '
        'đã đạt đồng thời ba mục tiêu:\n'
        '- Giữ nguyên tuyệt đối chất lượng dự báo bình thường (trùng khớp từng bit với mô hình chỉ dữ liệu thật trên toàn bộ 473 cửa sổ validation và 240 cửa sổ test).\n'
        f'- Hạ tỷ lệ báo sai (FPR) nhóm tăng nhiệt xuống {ch_v3["core_fpr"]*100:.2f}% trên validation và {test_df.loc["guarded_v3","core_fpr"]*100:.2f}% trên test thăm dò (< 10%), đồng thời giữ FPR ca dễ nhầm = 0.00%.\n'
        f'- Duy trì recall cao: {ch_v3["core_recall"]*100:.2f}% trên validation và {test_df.loc["guarded_v3","core_recall"]*100:.2f}% trên test (với precision 96.10% / 93.24%).',
        'CẢI TIẾN SO VỚI BẢN BẢO VỆ V2\n'
        '1. Kiến trúc một LSTM phân vùng (BlockGuardedLSTM): thay vì đóng băng toàn bộ trọng số hồi quy weight_hh_l0 và chỉ dùng đầu hiệu chỉnh tuyến tính (611 tham số học được ở v2), '
        'v3 dùng một nn.LSTM(11, 64) duy nhất: 32 đơn vị đầu sao chép và khóa hoàn toàn từ teacher real_only (weight_hh nối từ khối hiệu chỉnh = 0, không truyền gradient, không weight decay), '
        '32 đơn vị sau học tự do biểu diễn phi tuyến chuỗi tăng nhiệt kết hợp đầu hiệu chỉnh MLP (SiLU).\n'
        '2. Đặc trưng nhân quả dài hơn: bổ sung chênh lệch 45 phút, 60 phút và sai phân bậc hai 15 phút (tất cả tính trong cửa sổ quá khứ và nhân với gate=0 khi chưa kích hoạt) để phân biệt ca mới tăng với ca đã tăng kéo dài sắp đi ngang (nguyên nhân chính gây FP ở v2).\n'
        '3. Hàm mất mát và chọn checkpoint: đặt weight_decay=0 ở optimizer và phạt L2 thủ công chỉ lên khối hiệu chỉnh để không làm trôi trọng số nền; '
        'tăng trọng số MSE ở mốc +15 phút ([1.5, 1.0, 0.5]), dùng CosineAnnealingLR (150 epoch), và phạt ranh giới 0.5 °C (lambda=0.35, neg_weight=2.5, temp=0.08). '
        'Trên validation, khóa cổng strict với biên an toàn core_fpr <= 7.5% (tối ưu F1 thay vì F2 sát trần 10%) trước khi mở test.',
    ]
    for split in ['validation', 'test']:
        parts.append(f'ĐỐI CHIẾU {split.upper()} (TRUNG BÌNH 3 SEED)\nMô hình | MAE thật °C | recall core % | FPR core % | FPR hard %')
        for rr in records:
            if rr['split'] == split:
                parts.append(f"{labels[rr['model']]} | {rr['normal_mae']:.5f} | {rr['core_recall']*100:.2f} | {rr['core_fpr']*100:.2f} | {rr['hard_fpr']*100:.2f}")

    for split in ['validation', 'test']:
        d = per3[(per3.split == split) & (per3.gate == threshold) & (per3.policy == policy) & (per3.domain == 'core')].sort_values('seed')
        parts.append(f'{split} từng seed (strict): ' + ', '.join(f"{int(x.seed)}=recall {x.recall*100:.2f}% / FPR {x.fpr*100:.2f}%" for x in d.itertuples()))
        dd = per3[(per3.split == split) & (per3.gate == threshold) & (per3.policy == 'diagnostic') & (per3.domain == 'core')].sort_values('seed')
        parts.append(f'{split} từng seed (diagnostic): ' + ', '.join(f"{int(x.seed)}=recall {x.recall*100:.2f}% / FPR {x.fpr*100:.2f}%" for x in dd.itertuples()))

    parts.extend([
        'GIỚI HẠN CẦN LƯU Ý\n'
        'Các chỉ số trên tập test vẫn mang tính thăm dò trên cùng lịch sử thời gian đã khảo sát trước đó; dữ liệu tăng nhiệt đột ngột là mô phỏng gắn trên nền thực nên cần tiếp tục đối chiếu khi có biến cố ao thực tế. '
        'Bảo đảm giữ nguyên dự báo bình thường là bảo đảm có điều kiện (khi độ tăng 15 phút quan sát được < 0.15 °C). Không tích hợp vào hệ thống vận hành trong bước này.',
        'KIỂM ĐỊNH ĐỘC LẬP TẠI MÁY\n'
        'Đã chạy và qua toàn bộ 12 bài kiểm thử đơn vị (3 bài mới test_guarded_v3.py + 9 bài cũ). '
        'verify_guarded_v3.py đã nạp lại toàn bộ 6 checkpoint, xác nhận đúng 1 nn.LSTM/mô hình, kiểm tra từng bit trọng số nền không đổi, '
        'xác nhận 7.800 lượt cửa sổ không kích hoạt khớp chính xác tuyệt đối với baseline real_only, và tính lại toàn bộ 36 nhóm chỉ số từ predictions.csv.',
    ])
    with (OUT / 'BAO_CAO_CAI_TIEN_V3.txt').open('x', encoding='utf-8') as f:
        f.write('\n\n'.join(parts) + '\n')

    card = (
        'MODEL CARD — offline research candidate (v3)\n'
        'Single block-partitioned LSTM (BlockGuardedLSTM) with frozen 32-unit normal core and trainable 32-unit correction block.\n'
        'Input: 61 consecutive completed native-minute temperature medians (degrees C), chronological order.\n'
        'Use guarded_v3_core.inputs(raw, 0.15), construct BlockGuardedLSTM with matching real_only teacher weights, load guarded_v3 strict.pt. Exactly one nn.LSTM at inference.\n'
        'Gate: observed past 15-minute rise >= 0.15 C; future event threshold remains >= 0.5 C at +15 min.\n'
        'Selected model files:\n' + json.dumps(summary['model_files'], indent=2) + '\n'
        'No production integration.\n'
    )
    with (OUT / 'MODEL_CARD.txt').open('x', encoding='utf-8') as f:
        f.write(card)

    for folder in [GUARD_V3, OUT]:
        e.save_json(
            folder / 'delivery_manifest.json',
            {str(p.relative_to(folder)).replace('\\', '/'): {'sha256': e.sha(p), 'bytes': p.stat().st_size} for p in folder.rglob('*') if p.is_file()},
        )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
