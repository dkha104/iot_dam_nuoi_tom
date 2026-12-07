import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_v5 as r

O=r.OUT
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    torch.set_num_threads(4)
    lock=json.loads((O/'protocol_before_training.json').read_text())
    assert all(sha(p)==h for p,h in lock['source_hashes'].items())
    selection=json.loads((O/'selection_before_test.json').read_text())
    assert all(sha(O/f'seed{s}.pt')==h for s,h in selection['hashes'].items())
    data=np.load(O/'test.npz');x=data['X'];full=data['latent'];fam=data['family']
    predictions=np.load(O/'predictions.npz');scores=pd.read_csv(O/'metrics_per_seed.csv')
    for row in scores.itertuples():
        mask=fam==row.family;p=predictions[f'{row.version}_{row.seed}'][mask]
        y=full[mask][:,[75,90,120]];truth=full[mask,75]-full[mask,60]>=.5
        forecast=p[:,0]-x[mask,-1]>=.5
        assert [int((truth&forecast).sum()),int((truth&~forecast).sum()),int((~truth&forecast).sum()),int((~truth&~forecast).sum())]==[row.tp,row.fn,row.fp,row.tn]
        assert abs(np.abs(y.astype(float)-p).mean()-row.mae)<1e-9
    # Test data independent of development data: compare complete trajectory hashes.
    sets=[]
    for split in ['train','validation','test']:
        a=np.load(O/f'{split}.npz');sets.append({hashlib.sha256(z.tobytes()).hexdigest() for z in a['latent']})
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    history=pd.read_csv(O/'history.csv')
    for info in selection['selection']:
        assert not info.get('fallback',False), 'No eligible checkpoint: report manually as failure'
        h=history[(history.seed==info['seed']) & (history.strict_ok if info.get('strict_qualified') else history.normal_ok)]
        assert int(h.loc[h.value.idxmin(),'epoch'])==info['epoch']
    for seed in r.SEEDS:
        teacher=r.r.teacher(seed);model=r.v.g.BlockGuardedLSTM(teacher)
        model.load_state_dict(torch.load(O/f'seed{seed}.pt',weights_only=True))
        np.testing.assert_array_equal(r.pred(model,x),predictions[f'v5_{seed}'])
        for k in range(4):
            rows=slice(k*64,k*64+32);src=slice(k*32,(k+1)*32)
            np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[rows][:,[0,4,5,7]],teacher.lstm.weight_ih_l0.detach()[src][:,[0,4,5,7]])
            np.testing.assert_array_equal(model.lstm.weight_ih_l0.detach()[rows][:,r.v.g.GATED_COLS],0)
            np.testing.assert_array_equal(model.lstm.weight_hh_l0.detach()[rows,:32],teacher.lstm.weight_hh_l0.detach()[src])
            np.testing.assert_array_equal(model.lstm.weight_hh_l0.detach()[rows,32:],0)
            for name in ['bias_ih_l0','bias_hh_l0']:
                np.testing.assert_array_equal(getattr(model.lstm,name).detach()[rows],getattr(teacher.lstm,name).detach()[src])
        for name in ['weight','bias']:
            np.testing.assert_array_equal(getattr(model.head,name).detach(),getattr(teacher.head,name).detach())
        off=r.v.inputs(x)[2]==0
        np.testing.assert_array_equal(predictions[f'v5_{seed}'][off],predictions[f'teacher_{seed}'][off])
    normal=json.loads((O/'normal_preservation.json').read_text())
    mean=scores.groupby(['family','version']).mean(numeric_only=True)
    labels={'natural_diurnal':'Dao động ngày đêm','natural_gate_crossing':'Tăng tự nhiên vượt cổng',
            'sensor_spike':'Xung cảm biến','sensor_drift':'Trôi cảm biến','sensor_stuck':'Cảm biến đứng giá trị',
            'sigmoid_heating':'Tăng chữ S','two_stage_heating':'Tăng hai giai đoạn','oscillating_heating':'Tăng kèm dao động',
            'early_onset':'Mới tăng 1–5 phút','unobservable_future_onset':'Tác động chưa xuất hiện',
            'heldout_exponential':'Tăng bão hòa','heldout_turnaround':'Tăng rồi quay đầu',
            'threshold_saturation':'Sát ngưỡng - bão hòa','threshold_linear':'Sát ngưỡng - tuyến tính','threshold_turnaround':'Sát ngưỡng - quay đầu','novel_logistic_decay':'Logistic suy giảm (họ giữ riêng)'}
    def pct(a):return '—' if pd.isna(a) else f'{100*a:.2f}%'
    lines=['V5 — HUẤN LUYỆN BỔ SUNG VÀ KIỂM CHỨNG MỚI, 06/12/2026',
           'Chưa tích hợp. Giữ nguyên V4 và kết quả cũ. Ba seed độc lập, số liệu trung bình không phải ensemble.',
           '6.000 ca train, 2.400 validation mô phỏng. 80 epoch/seed từ V4, chỉ cập nhật khối hiệu chỉnh. Cổng trung vị 3 điểm so với 15 phút trước >=0.15°C hoặc tăng liên tục 3 phút >=0.12°C, mỗi bước >0.015°C. Ngưỡng sự kiện tương lai vẫn >=0.5°C/15 phút. Tăng phạt báo sai và thêm phạt lệch teacher ở ca tự nhiên.',
           'Chọn checkpoint bằng validation, sau đó mới sinh 6.400 ca test mới. 15 họ dùng seed độc lập; một họ logistic suy giảm giữ riêng khỏi train/validation. Các họ giữ riêng của V4 nay đã thành dữ liệu phát triển V5. Đây là kiểm chứng mô phỏng, không phải dữ liệu ao thật mới. Các bộ sinh chưa được hiệu chuẩn bằng sự cố thực địa.',
           'Tiêu chí strict: không tăng MAE từng thời hạn trên validation thật và từng nhóm tự nhiên mô phỏng; recall >=80%, FPR <=10% gộp các họ có thể quan sát. Nếu không đạt, lưu bản diagnostic và ghi rõ. Việc đạt chỉ số gộp không bảo đảm đạt từng họ. Không dùng họ tác động chưa xuất hiện để xếp hạng; vẫn báo cáo riêng trên test.',
           'Nhãn sự kiện/đích nhiệt độ lấy từ nhiệt độ thật tiềm ẩn. Cảnh báo vẫn lấy dự báo trừ số đo hiện tại. Điều này cố ý phơi bày lỗi khi số đo trôi.',
           'Cổng tắt giữ nguyên đầu ra nền. Cổng bật không có bảo đảm toán học về sai số; báo cáo riêng các ca tự nhiên vượt cổng.',
           'Đối chứng thật cũ: '+('Tất cả dự báo validation/test khớp chính xác teacher.' if all(z['exact'] for z in normal) else 'Có đầu ra khác teacher: xem normal_preservation.json, không tuyên bố giữ nguyên.'),
           'Kịch bản | dương/âm mỗi seed | recall V4 -> V5 | FPR V4 -> V5 | MAE V4 -> V5 / teacher']
    for family,label in labels.items():
        a=mean.loc[(family,'v4')];b=mean.loc[(family,'v5')];c=mean.loc[(family,'teacher')]
        lines.append(f'{label} | {int(b.tp+b.fn)}/{int(b.fp+b.tn)} | {pct(a.recall)} -> {pct(b.recall)} | {pct(a.fpr)} -> {pct(b.fpr)} | {a.mae:.5f} -> {b.mae:.5f} / {c.mae:.5f}')
    lines += ['LƯU Ý: — là không có mẫu để tính. Những họ có rất ít ca âm không cho ước lượng FPR ổn định. Ba seed dùng chung ca test, không nhân ba cỡ mẫu độc lập. Không gộp các họ để che bỏ sót hoặc báo sai.',
              'Lỗi cảm biến và tăng nhiệt thật có thể tạo cùng chuỗi đo; chỉ một biến nhiệt độ không bảo đảm phân biệt được. Trường hợp chưa có tác động ở đầu vào là giới hạn thông tin, không phải kỳ vọng dự báo khả thi.',
              'Không đổi checkpoint hoặc học lại sau khi xem test. Nếu dùng bộ này phát triển tiếp, cần bộ kiểm chứng khác.',
              f'Đã tính lại {len(scores)} nhóm chỉ số, nạp lại ba checkpoint và tái tạo dự báo, kiểm tra hash, kiểm tra khối nền đóng băng và không trùng toàn bộ quỹ đạo giữa các split. Không có reviewer độc lập.']
    lines.insert(1,'Checkpoint đạt strict theo validation: '+str({z['seed']:z.get('strict_qualified',False) for z in selection['selection']}))
    with (O/'BAO_CAO_V5.txt').open('x',encoding='utf-8') as f:f.write('\n\n'.join(lines))
    r.save('verification.json',{'groups':len(scores),'checkpoint_predictions_exact':True,'source_hashes_unchanged':True,'trajectory_split_duplicates':0,'real_normal_all_exact':all(z['exact'] for z in normal)})
    manifest={p.name:sha(p) for p in O.iterdir() if p.is_file()}
    r.save('manifest.json',manifest)
    print('Verified',len(scores),'groups. Normal exact:',all(z['exact'] for z in normal),flush=True)

if __name__=='__main__':main()
