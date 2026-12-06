"""
Dịch vụ HTTP nội bộ cho AI nhận diện người (ai/server.py).
Chạy song song 2 luồng:
  1) POST /api/analyze : phân tích ảnh tải lên demo hoặc ảnh đã chụp (được Node.js proxy qua).
  2) POST /api/frame   : nhận khung hình từ ESP32-CAM (hoặc luồng nền tự kéo khi bật AI_AUTO_MONITOR=1).

Mặc định chỉ lắng nghe 127.0.0.1:5000 để mọi truy cập từ trình duyệt/điện thoại đi qua
backend Node.js (giữ nguyên lớp bảo vệ PIN và CSRF của AoTom Nexus).
Chạy: python ai/server.py
"""
import base64
import threading
import time

import cv2
import numpy as np
import requests
from flask import Flask, Response, jsonify, request

from detector import alerts, analyze, env, get_detector, jpeg, log, send_alert, zalo_configured

# ============================== CONFIG ==============================
AI_HOST = env("AI_HOST", "127.0.0.1")
AI_PORT = int(env("AI_PORT", "5000"))
API_KEY = env("AI_API_KEY", "")                     # tùy chọn: khóa chung nếu ESP32-CAM gọi trực tiếp /api/frame
CONFIRM_FRAMES = int(env("AI_CONFIRM_FRAMES", "2")) # cần N khung liên tiếp có người mới báo
COOLDOWN_S = int(env("AI_COOLDOWN_S", "60"))        # tối thiểu giữa 2 lần báo Zalo
OFFLINE_S = int(env("AI_OFFLINE_S", "10"))

# Luồng nền tự kéo ảnh từ ESP32-CAM: TẮT mặc định (chỉ bật khi cắm cam thật: AI_AUTO_MONITOR=1)
AUTO_MONITOR = env("AI_AUTO_MONITOR", "0") == "1"
CAM_PULL_URL = env("AI_CAM_PULL_URL", env("CAMERA_CAPTURE_URL", ""))
PULL_INTERVAL = float(env("AI_PULL_INTERVAL", "2"))
# =====================================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # tối đa 10 MB


@app.after_request
def no_cache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


lock = threading.Lock()
S = {
    "annotated": None,
    "raw": None,
    "ts": 0.0,
    "frames": 0,
    "person": False,
    "count": 0,
    "conf": 0.0,
    "boxes": [],
    "consecutive": 0,
    "last_alert": 0.0,
}


def authorized():
    return (not API_KEY) or request.headers.get("X-Key") == API_KEY or request.args.get("key") == API_KEY


@app.get("/health")
def health():
    det = get_detector()
    return jsonify(ok=True, detector=det.name, zaloConfigured=zalo_configured(), autoMonitor=AUTO_MONITOR)


@app.get("/api/status")
def api_status():
    det = get_detector()
    with lock:
        age = time.time() - S["ts"] if S["ts"] else None
        return jsonify(
            ok=True,
            online=age is not None and age < OFFLINE_S,
            age_s=None if age is None else round(age, 1),
            person=S["person"],
            count=S["count"],
            conf=round(S["conf"], 2),
            boxes=S["boxes"],
            frames=S["frames"],
            detector=det.name,
            zaloConfigured=zalo_configured(),
            autoMonitor=AUTO_MONITOR,
            cameraPullConfigured=bool(CAM_PULL_URL),
            confirm_frames=CONFIRM_FRAMES,
            cooldown_s=COOLDOWN_S,
            alerts=list(alerts),
        )


@app.post("/api/frame")
def api_frame():
    """Nhận ảnh JPEG từ ESP32-CAM hoặc luồng puller nền."""
    if not authorized():
        return jsonify(error="Sai khóa truy cập."), 401
    data = request.get_data()
    if not data:
        return jsonify(error="Thiếu dữ liệu ảnh."), 400
    t0 = time.time()
    try:
        count, conf, boxes, ann = analyze(data)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    person = count > 0

    fire = False
    with lock:
        S.update(annotated=ann, raw=data, ts=time.time(), person=person, count=count, conf=conf, boxes=boxes)
        S["frames"] += 1
        S["consecutive"] = S["consecutive"] + 1 if person else 0
        if S["consecutive"] >= CONFIRM_FRAMES and time.time() - S["last_alert"] >= COOLDOWN_S:
            S["last_alert"] = time.time()
            fire = True
    if fire:
        log(f"CÓ NGƯỜI ({count}) trên luồng camera")
        if zalo_configured():
            threading.Thread(target=send_alert, args=(ann, count, conf), daemon=True).start()
    return jsonify(
        person=person,
        count=count,
        conf=round(conf, 2),
        boxes=boxes,
        detector=get_detector().name,
        ms=int((time.time() - t0) * 1000),
    )


@app.post("/api/analyze")
def api_analyze():
    """Phân tích ảnh demo tải lên hoặc ảnh đã chụp (không ảnh hưởng luồng camera nền)."""
    raw_bytes = None
    if "file" in request.files:
        raw_bytes = request.files["file"].read()
    else:
        raw_bytes = request.get_data()
    if not raw_bytes:
        return jsonify(error="Chưa chọn file ảnh."), 400

    t0 = time.time()
    try:
        count, conf, boxes, ann = analyze(raw_bytes)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    want_zalo = request.form.get("zalo") == "1" or request.args.get("zalo") == "1"
    zalo_queued = False
    if want_zalo and zalo_configured():
        zalo_queued = True
        reason = "Ảnh kiểm tra: " + ("có người" if count else "không có người")
        threading.Thread(target=send_alert, args=(ann, count, conf, reason), daemon=True).start()

    return jsonify(
        person=count > 0,
        count=count,
        conf=round(conf, 2),
        boxes=boxes,
        detector=get_detector().name,
        ms=int((time.time() - t0) * 1000),
        zaloConfigured=zalo_configured(),
        zaloQueued=zalo_queued,
        image="data:image/jpeg;base64," + base64.b64encode(ann).decode(),
    )


@app.get("/latest.jpg")
def latest():
    with lock:
        data = S["annotated"]
    if data is None:
        blank = np.zeros((240, 320, 3), np.uint8)
        cv2.putText(blank, "Chua co khung hinh", (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        data = jpeg(blank)
    return Response(data, mimetype="image/jpeg")


@app.get("/raw.jpg")
def raw():
    with lock:
        data = S["raw"]
    return Response(data, mimetype="image/jpeg") if data else ("", 404)


def puller():
    """Chỉ chạy khi bật AI_AUTO_MONITOR=1 và có URL capture của ESP32-CAM."""
    time.sleep(2)
    while True:
        t0 = time.time()
        try:
            r = requests.get(CAM_PULL_URL, timeout=6)
            if r.ok and len(r.content) > 1000:
                requests.post(
                    f"http://{AI_HOST}:{AI_PORT}/api/frame",
                    data=r.content,
                    headers={"X-Key": API_KEY},
                    timeout=20,
                )
            else:
                log("Camera trả về lỗi HTTP", r.status_code)
        except Exception as e:
            log("Không lấy được ảnh từ camera:", e)
        time.sleep(max(0.2, PULL_INTERVAL - (time.time() - t0)))


if __name__ == "__main__":
    det = get_detector()
    log(f"AoTom AI Service ({det.name}) · http://{AI_HOST}:{AI_PORT}")
    if AUTO_MONITOR and CAM_PULL_URL:
        log("Bật giám sát tự động từ:", CAM_PULL_URL)
        threading.Thread(target=puller, daemon=True).start()
    else:
        log("Chế độ phân tích theo yêu cầu (tải ảnh demo / ảnh đã chụp). Đặt AI_AUTO_MONITOR=1 khi cắm ESP32-CAM.")
    app.run(host=AI_HOST, port=AI_PORT, threaded=True)
