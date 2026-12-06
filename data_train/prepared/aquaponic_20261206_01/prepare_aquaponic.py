"""Offline, non-destructive Aquaponic preparation. No ML training or app connections.

Each invocation requires a NEW output directory. Source CSVs are read-only.
Dependencies: pandas, numpy. Run with --help for the standalone interface.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd

POLICY = {
    "version": "conservative-review-v1",
    "cadence_minutes": 5,
    "minimum_observed_minutes_per_bin": 4,
    "ph_context_review_below": 6.0,
    "ph_context_review_above": 10.0,
    "ph_instrument_screen_range": [0.0, 14.0],
    "ph_within_minute_spread_median_review_above": 2.0,
    "ph_absolute_change_15min_review_at_least": 1.0,
    "ph_absolute_change_15min_informational_at_least": 0.5,
    "ph_review_before_minutes": 15,
    "ph_review_after_minutes": 30,
    "temperature_within_minute_spread_review_at_least": 0.5,
    "lookback_minutes": [60, 180, 360],
    "horizon_minutes": [15, 30, 60],
    "split_time_grid_fractions": [0.70, 0.15, 0.15],
    "interpretation": "Review thresholds are explicit conservative screening assumptions, NOT pond safety limits or confirmed sensor-fault labels. Values outside 6.5-8.5 are not universally rejected. No interpolation, clipping, synthetic rows or model training.",
    "causality": "Values use only samples in the completed bin. Quality quarantine includes retrospective context and is OFFLINE sample selection, never an online predictor feature. Future online quality checks must be designed separately.",
    "evaluation_limit": "Accepted means a candidate for the initial forecasting experiment, not verified environmental ground truth. Metrics on accepted test windows will be conditional on this selection; do not generalize them to quarantined events.",
}


def create_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, frame, index=False):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        frame.to_csv(f, index=index, date_format="%Y-%m-%dT%H:%M:%S")


def aggregate(raw):
    d = raw.copy()
    d["timestamp"] = pd.to_datetime(d.created_date, format="%m/%d/%Y %H:%M", errors="raise")
    if d.id.duplicated().any():
        raise ValueError("Duplicate source IDs need review before preparation")
    cols = ["water_temp", "water_pH", "TDS"]
    if not np.isfinite(d[cols].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite raw readings need review before preparation")
    d = d.sort_values(["timestamp", "id"]).set_index("timestamp")
    m = d[cols].resample("1min").median()
    five = dict(rule="5min", closed="left", label="right")
    b = m.resample(**five).median().rename(columns={"water_temp": "temperature", "water_pH": "ph", "TDS": "tds_context_only"})
    b["observed_minutes"] = m.water_temp.resample(**five).count()
    b["raw_count"] = d.water_temp.resample(**five).size()
    spread = d[["water_temp", "water_pH"]].resample("1min").max() - d[["water_temp", "water_pH"]].resample("1min").min()
    b["temperature_max_minute_spread"] = spread.water_temp.resample(**five).max()
    b["ph_median_minute_spread"] = spread.water_pH.resample(**five).median()
    for source_col, name in [("water_temp", "temperature"), ("water_pH", "ph")]:
        b[name + "_raw_min"] = d[source_col].resample(**five).min()
        b[name + "_raw_max"] = d[source_col].resample(**five).max()
    b["ph_outside_0_14_count"] = ((d.water_pH < 0) | (d.water_pH > 14)).resample(**five).sum()
    b["source_id_first"] = d.id.resample(**five).min().astype("Int64")
    b["source_id_last"] = d.id.resample(**five).max().astype("Int64")
    b["bin_start"] = b.index - pd.Timedelta(minutes=5)
    return b


def add_quality(frame):
    b = frame.copy()
    coverage = b.observed_minutes.ge(POLICY["minimum_observed_minutes_per_bin"])
    continuous15 = coverage.rolling(4).sum().eq(4)
    b["ph_change_15min"] = b.ph.diff(3).round(6).where(continuous15)
    b["temperature_change_15min"] = b.temperature.diff(3).round(6).where(continuous15)
    b["ph_change_warning"] = b.ph_change_15min.abs().ge(POLICY["ph_absolute_change_15min_informational_at_least"])
    reasons = {
        "ph_context_extreme_review": b.ph.lt(POLICY["ph_context_review_below"]) | b.ph.gt(POLICY["ph_context_review_above"]),
        "ph_outside_instrument_screen": b.ph_outside_0_14_count.gt(0),
        "ph_high_minute_noise_review": b.ph_median_minute_spread.gt(POLICY["ph_within_minute_spread_median_review_above"]),
        "ph_rapid_change_review": b.ph_change_15min.abs().ge(POLICY["ph_absolute_change_15min_review_at_least"]),
    }
    for name, flag in reasons.items():
        b[name] = flag
    direct = pd.DataFrame(reasons).any(axis=1)
    guard = pd.Series(False, index=b.index)
    for offset in range(-3, 7):
        guard |= direct.shift(offset, fill_value=False)
    b["ph_review_context"] = guard
    b["temperature_review"] = b.temperature_max_minute_spread.ge(POLICY["temperature_within_minute_spread_review_at_least"])
    b["temperature_eligible"] = coverage & ~b.temperature_review
    b["ph_eligible"] = coverage & ~guard
    b["ph_status"] = np.where(~coverage, "insufficient_coverage", np.where(guard, "review_required", "accepted_candidate"))
    b["temperature_status"] = np.where(~coverage, "insufficient_coverage", np.where(b.temperature_review, "review_required", "accepted_candidate"))
    b["ph_review_reasons"] = [";".join(k for k in reasons if bool(b.at[t, k])) for t in b.index]
    b.loc[guard & b.ph_review_reasons.eq(""), "ph_review_reasons"] = "context_of_flagged_interval"
    return b


def split_grid(frame):
    b = frame.copy()
    n = len(b)
    first, second = int(n * .70), int(n * .85)
    if first < 1 or second >= n:
        raise ValueError("Insufficient time grid to split")
    b["split"] = np.where(np.arange(n) < first, "train", np.where(np.arange(n) < second, "validation", "test"))
    return b, {"train_last_bin_end": str(b.index[first - 1]), "validation_first_bin_end": str(b.index[first]),
               "validation_last_bin_end": str(b.index[second - 1]), "test_first_bin_end": str(b.index[second])}


def fit_scaler(series):
    x = series.loc[series.eligible & series.split.eq("train"), "value"].to_numpy(float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Insufficient finite accepted training values")
    std = float(np.std(x, ddof=0))
    if std == 0:
        raise ValueError("Constant training series; do not manufacture a normalization scale")
    return {"mean": float(np.mean(x)), "std": std, "count": len(x), "ddof": 0, "fit_partition": "train", "clip": False}


def window_arrays(series, split, lookback, horizons, scaler):
    if len(series) > 1 and not (series.index.to_series().diff().dropna() == pd.Timedelta(minutes=5)).all():
        raise ValueError("Window creation requires a complete 5-minute time grid; keep missing bins explicit")
    horizon = max(horizons)
    values = series.value.to_numpy(float)
    good = series.eligible.to_numpy(bool) & series.split.eq(split).to_numpy() & np.isfinite(values)
    complete = pd.Series(good).rolling(lookback + horizon).sum().eq(lookback + horizon).to_numpy()
    ends = np.flatnonzero(complete) - horizon
    xi = ends[:, None] + np.arange(-lookback + 1, 1)
    yi = ends[:, None] + np.array(horizons)
    times = series.index.strftime("%Y-%m-%dT%H:%M:%S").to_numpy(dtype="U19")
    x = values[xi]
    y = values[yi]
    return {"X": ((x - scaler["mean"]) / scaler["std"]).astype(np.float32)[..., None],
            "y_raw": y.astype(np.float32), "y_scaled": ((y - scaler["mean"]) / scaler["std"]).astype(np.float32),
            "input_times": times[xi], "origin_times": times[ends], "target_times": times[yi]}


def review_events(b, metric):
    flag = b.ph_review_context if metric == "ph" else b.temperature_review
    groups = flag.ne(flag.shift(fill_value=False)).cumsum()
    rows = []
    for _, part in b.loc[flag].groupby(groups[flag]):
        reason_set = sorted({r for text in (part.ph_review_reasons if metric == "ph" else ["large_intra_minute_temperature_change"]) for r in text.split(";") if r})
        rows.append({"event_id": f"{metric}-review-{len(rows)+1:04d}", "start_inclusive": part.bin_start.iloc[0],
                     "end_exclusive": part.index[-1], "bins": len(part), "observed_bins": int(part.raw_count.gt(0).sum()),
                     "aggregate_min": part[metric].min(), "aggregate_max": part[metric].max(),
                     "source_id_first": part.source_id_first.min(), "source_id_last": part.source_id_last.max(),
                     "partitions": ";".join(part.split.unique()), "reasons": ";".join(reason_set),
                     "decision": "quarantined_pending_review", "cause_label": "unknown", "reviewer_note": ""})
    return pd.DataFrame(rows)


def prepare(raw_path, filtered_path, output):
    raw_path, filtered_path = Path(raw_path).resolve(), Path(filtered_path).resolve()
    before = {str(p): digest(p) for p in [raw_path, filtered_path]}
    raw, filtered = pd.read_csv(raw_path), pd.read_csv(filtered_path)
    expected = ["id", "created_date", "water_pH", "TDS", "water_temp"]
    if list(raw.columns) != expected or list(filtered.columns) != expected:
        raise ValueError("Unexpected source schema")
    b, boundaries = split_grid(add_quality(aggregate(raw)))
    out = create_output(output)
    write_json(out / "preparation_policy.json", POLICY)
    t = pd.to_datetime(raw.created_date, format="%m/%d/%Y %H:%M")
    ut = t.sort_values().drop_duplicates()
    gaps = ut.diff().dt.total_seconds().div(60)
    matched = filtered.set_index("id").equals(raw.set_index("id").loc[filtered.id])
    stats = {
        "raw_rows": len(raw), "filtered_rows": len(filtered), "filtered_exact_subset": bool(matched),
        "start_original_time": str(t.min()), "end_original_time": str(t.max()),
        "timezone": "not declared in CSV; naive file timestamps retained; NOT assumed UTC or Vietnam time",
        "timestamp_precision": "minute", "unique_observed_minutes": int(t.nunique()),
        "duplicate_ids": int(raw.id.duplicated().sum()), "duplicate_full_rows": int(raw.duplicated().sum()),
        "missing_values": {c: int(v) for c, v in raw.isna().sum().items()},
        "ranges": {c: {"min": float(raw[c].min()), "max": float(raw[c].max())} for c in ["water_temp", "water_pH", "TDS"]},
        "ph_above14": int(raw.water_pH.gt(14).sum()), "gaps_over60min": int(gaps.gt(60).sum()),
        "largest_gap_minutes": float(gaps.max()), "grid_bins": len(b), "split_boundaries": boundaries,
        "temperature_status_counts": b.temperature_status.value_counts().to_dict(),
        "ph_status_counts": b.ph_status.value_counts().to_dict(),
        "review_flag_counts": {c: int(b[c].sum()) for c in ["ph_context_extreme_review", "ph_outside_instrument_screen", "ph_high_minute_noise_review", "ph_rapid_change_review", "ph_review_context", "temperature_review"]},
    }
    write_json(out / "audit.json", stats)
    write_json(out / "source_manifest.json", {"files": before, "source_type": "real_sensor_readings",
                "dataset": "Aquaponic Fish Pond, Boby Siswanto", "mendeley": "https://data.mendeley.com/datasets/yd36bx6f8f/2",
                "kaggle": "https://www.kaggle.com/datasets/bobsis/small-aquaculture-fishpond", "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/", "source_files_modified": False,
                "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "preparer_sha256": digest(__file__)})
    write_csv(out / "series_5min_with_quality.csv", b, index=True)
    events = {}
    for metric in ["temperature", "ph"]:
        events[metric] = review_events(b, metric)
        write_csv(out / f"{metric}_review_intervals.csv", events[metric])
    daily = raw.assign(timestamp=t).set_index("timestamp").resample("D").agg(
        raw_rows=("id", "size"), temp_min=("water_temp", "min"), temp_median=("water_temp", "median"),
        temp_max=("water_temp", "max"), ph_min=("water_pH", "min"), ph_median=("water_pH", "median"), ph_max=("water_pH", "max"))
    write_csv(out / "daily_source_audit.csv", daily, index=True)
    gap_table = pd.DataFrame({"previous_observation": ut.shift(), "next_observation": ut, "gap_minutes": gaps})
    write_csv(out / "source_gaps_over5min.csv", gap_table.loc[gaps.gt(5)])
    inventory = []
    for metric, unit in [("temperature", "degC"), ("ph", "pH")]:
        directory = out / metric
        directory.mkdir()
        s = pd.DataFrame({"value": b[metric], "eligible": b[metric + "_eligible"], "split": b.split}, index=b.index)
        scaler = fit_scaler(s)
        write_json(directory / "scaler_train_only.json", scaler)
        session_start = s.eligible & (~s.eligible.shift(fill_value=False) | s.split.ne(s.split.shift()))
        session_ids = session_start.cumsum().where(s.eligible)
        for split in ["train", "validation", "test"]:
            accepted = s.loc[s.eligible & s.split.eq(split)].copy()
            accepted["normalized_value"] = (accepted.value - scaler["mean"]) / scaler["std"]
            accepted["session_id"] = session_ids.loc[accepted.index].astype(int)
            accepted["source_type"] = "real"
            accepted["quality"] = "accepted_candidate"
            accepted["unit"] = unit
            write_csv(directory / f"accepted_{split}.csv", accepted, index=True)
            for minutes in POLICY["lookback_minutes"]:
                arrays = window_arrays(s, split, minutes // 5, (3, 6, 12), scaler)
                filename = f"{split}_lookback_{minutes:03d}min.npz"
                with (directory / filename).open("xb") as f:
                    np.savez_compressed(f, **arrays)
                assert arrays["X"].shape[1:] == (minutes // 5, 1)
                assert arrays["y_raw"].shape[1:] == (3,)
                assert np.isfinite(arrays["X"]).all() and np.isfinite(arrays["y_raw"]).all()
                inventory.append({"metric": metric, "split": split, "lookback_minutes": minutes,
                                  "horizons_minutes": "15;30;60", "windows": len(arrays["X"]),
                                  "accepted_points_in_partition": len(accepted), "file": f"{metric}/{filename}",
                                  "ready_for_experiment": bool(len(arrays["X"]) > 0), "source_type": "real"})
    inv = pd.DataFrame(inventory)
    write_csv(out / "window_inventory.csv", inv)
    checks = {"raw_hash_unchanged": digest(raw_path) == before[str(raw_path)],
              "filtered_hash_unchanged": digest(filtered_path) == before[str(filtered_path)],
              "filtered_is_exact_subset": bool(matched), "no_interpolation": True, "synthetic_samples_created": 0,
              "models_trained": 0, "classification_labels_created": 0,
              "full_grid_step_5min": bool(b.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()),
              "notes": "Independent saved-file verification is required in addition to these generation-time assertions."}
    assert all(checks[k] for k in ["raw_hash_unchanged", "filtered_hash_unchanged", "filtered_is_exact_subset", "full_grid_step_5min"])
    write_json(out / "generation_checks.json", checks)
    report = f'''KẾT QUẢ CHUẨN BỊ AQUAPONIC — GIAI ĐOẠN 1, 2, 3

Phạm vi: kiểm kê nguồn, đánh dấu chất lượng pH, chuẩn bị dữ liệu thật và chia tập.
Chưa sinh dữ liệu nhiệt độ, chưa huấn luyện, chưa tạo bộ phân loại sự kiện.

NGUỒN
{raw_path}
{filtered_path}
SHA-256 nguồn được ghi trong source_manifest.json và kiểm tra lại sau khi xuất.
Bản thô: {len(raw):,} dòng; bản đã lọc: {len(filtered):,} dòng.
Khoảng thời gian gốc: {t.min()} đến {t.max()}. CSV chỉ lưu đến phút, không rõ múi giờ.
TDS là tổng chất rắn hòa tan, không phải độ đục; không tạo cột độ đục từ TDS.

XỬ LÝ
Trung vị theo phút, rồi trung vị trong từng khung 5 phút. Nhãn timestamp là cuối khung [bin_start, timestamp).
Yêu cầu ít nhất 4/5 phút có quan sát. Không nội suy, không điền khoảng mất, không ép giá trị về khoảng tối ưu.
pH <6 hoặc >10: cách ly để xem xét ngữ cảnh, KHÔNG kết luận cảm biến hỏng hoặc pH nguy hiểm.
Đây là lựa chọn thận trọng cho thí nghiệm đầu tiên; các đoạn pH ngoài vùng này có thể là thật và có thể được duyệt lại ở phiên bản sau.
Giữ cả pH 6–6.5 và 8.5–10 nếu các kiểm tra khác đạt, không dùng bản lọc 6.5–8.5 làm nguồn train.
pH có mẫu ngoài 0–14, trung vị độ dao động trong phút >2, hoặc thay đổi tuyệt đối >=1/15 phút được cách ly.
Mức thay đổi >=0.5/15 phút là cờ thông tin, tự nó không loại dữ liệu.
Khoảng cách ly gồm 15 phút trước và 30 phút sau cờ nghi vấn. Đây là đánh dấu chất lượng hồi cứu, không phải đặc trưng dự báo thời gian thực.
Nhiệt độ: cách ly khung có chênh lệch trong cùng phút >=0.5°C; chỉ là nghi vấn, chưa khẳng định lỗi.
Các điểm và khoảng bị cách ly được giữ nguyên trong series_5min_with_quality.csv và các bảng review.
Tất cả nhãn nguyên nhân ở bảng review là unknown. accepted_candidate không đồng nghĩa đã xác minh ngoài thực địa.

KẾT QUẢ CHỌN MẪU
Nhiệt độ: {json.dumps(stats['temperature_status_counts'], ensure_ascii=False)}
pH: {json.dumps(stats['ph_status_counts'], ensure_ascii=False)}
Khoảng pH cần rà soát: {len(events['ph'])}; khoảng nhiệt độ cần rà soát: {len(events['temperature'])}.
Mức pH cao/thấp và sự kiện nghi vấn bị cách ly làm tập test thiên về các đoạn được chấp nhận. Phải báo cáo phạm vi này khi đánh giá.

CHIA TẬP VÀ CỬA SỔ
70/15/15 theo lưới thời gian toàn nguồn; không chia ngẫu nhiên theo dòng.
{json.dumps(boundaries, ensure_ascii=False)}
Lịch sử 60/180/360 phút; đầu ra ở +15/+30/+60 phút.
Toàn bộ đầu vào, các điểm trung gian đến đích xa nhất và các nhãn phải đủ dữ liệu, được chấp nhận và cùng phân vùng.
Không có dữ liệu nguyên gốc dùng chung giữa train/validation/test. Cửa sổ trong CÙNG tập được phép chồng lấn, không phải mẫu độc lập.
Scaler mean/std chỉ học từ các điểm được chấp nhận trong train của từng biến. Không cắt giá trị ngoài miền train.

{inv[['metric','split','lookback_minutes','windows']].to_string(index=False)}

CÁCH DÙNG
window_inventory.csv liệt kê 18 tập NPZ. X có dạng [samples, lookback_points, 1]; y_raw và y_scaled có 3 cột theo thứ tự +15,+30,+60 phút.
NPZ có input_times/origin_times/target_times (chuỗi thời gian gốc không gán múi giờ), có thể đọc bằng numpy.load(..., allow_pickle=False).
Các file accepted_*.csv giữ session_id; không được nối qua session hoặc khoảng mất chỉ vì các dòng nằm cạnh nhau.
Không cần huấn luyện lại scaler trên validation/test. Hãy giữ test đóng khi tinh chỉnh mô hình.
Khi sinh dữ liệu nhiệt độ ở giai đoạn sau: chỉ lấy đoạn nền từ train, giữ các bản sinh có chung đoạn nền trong train; không ghi đè bộ dữ liệu thật này.

GIỚI HẠN PHÂN LOẠI BỐN TÌNH HUỐNG
Aquaponic không có độ đục, nhãn hóa chất, nhãn lỗi cảm biến hay nhãn biến thiên tự nhiên được xác nhận.
Không thể huấn luyện/kiểm chứng bộ phân loại 4 nguyên nhân chỉ bằng bộ này. Dữ liệu tự sinh hỗ trợ demo giả thuyết, không tạo bằng chứng thực địa.
Chuỗi 5 phút dùng cho dự báo không giữ được dạng xung 5–60 giây. Cần một nhánh nhận dạng khác dùng tín hiệu đồng bộ pH, độ đục và nhiệt độ gốc của nhóm (khoảng 5 giây/lần).
Với nhịp 5 giây không thể phân biệt chắc chắn bước nhảy dưới 1 giây, và timestamp Aquaponic chỉ đến phút không thể dùng làm bằng chứng thời gian dưới phút.
Độ đục hiện có thể dùng biến động tương đối theo thiết bị; không gọi % là NTU khi chưa có hiệu chuẩn.
Phải có nhãn 'không đủ bằng chứng/không rõ nguyên nhân'; không buộc mọi tín hiệu vào một trong bốn nguyên nhân.
Không tự gán pH=7 là lỗi; pH+độ đục cùng đổi không tự xác nhận đổ hóa chất; đuôi giảm không phải dấu hiệu độc quyền của hóa chất lỏng.
Nhiệt độ không nhất thiết giữ nguyên khi có hóa chất: một số quá trình hòa tan/phản ứng tỏa nhiệt. Không dùng các mốc thời gian trong ảnh như định luật chung.

Nguồn tham chiếu:
https://data.mendeley.com/datasets/yd36bx6f8f/2
https://www.kaggle.com/datasets/bobsis/small-aquaculture-fishpond
https://www.usgs.gov/water-science-school/science/turbidity-and-water
https://www.dfrobot.com/product-1782.html (ví dụ độ trễ cảm biến; không xác nhận đây là đầu dò của nhóm)
https://www.cdc.gov/niosh/npg/npgd0565.html (NaOH có thể tỏa nhiệt khi tiếp xúc nước)
'''
    with (out / "READ_ME_VI.txt").open("x", encoding="utf-8") as f:
        f.write(report)
    files = {str(p.relative_to(out)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": digest(p)} for p in out.rglob("*") if p.is_file()}
    write_json(out / "artifact_manifest.json", files)
    print(json.dumps({"output": str(out.resolve()), "status_counts": {"temperature": stats["temperature_status_counts"], "ph": stats["ph_status_counts"]},
                      "ph_review_intervals": len(events['ph']), "windows": inventory}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--filtered", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Must not already exist; no overwrite/cleanup")
    args = parser.parse_args()
    prepare(args.raw, args.filtered, args.output)
