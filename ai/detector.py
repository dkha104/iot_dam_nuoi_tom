"""
AI xử lý ảnh nhận diện người cho AoTom Nexus (ai/detector.py).
Nhận ảnh JPEG/PNG -> nhận diện NGƯỜI (YOLOv8n, OpenCV HOG, hoặc FakeDetector)
-> vẽ khung đỏ + timestamp -> (tùy chọn) upload imgbb + gửi Zalo Bot.
Đọc cấu hình chung từ file .env ở thư mục gốc dự án.
"""
import math
import os
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def env(key, default=""):
    val = os.environ.get(key)
    return default if val is None or val == "" else val


def _clean_secret(value):
    val = (value or "").strip()
    if not val or val.startswith("DAN_"):
        return ""
    return val


# ============================== CONFIG ==============================
DETECTOR = env("AI_DETECTOR", env("DETECTOR", "auto")).lower()  # auto | yolo | hog | fake
YOLO_MODEL = env("AI_YOLO_MODEL", env("YOLO_MODEL", "yolov8n.pt"))
CONF = float(env("AI_CONF", env("CONF", "0.5")))
HOG_MIN_WEIGHT = float(env("AI_HOG_MIN_WEIGHT", env("HOG_MIN_WEIGHT", "0.8")))

ZALO_TOKEN = _clean_secret(env("ZALO_BOT_TOKEN", ""))
ZALO_CHAT_ID = _clean_secret(env("ZALO_CHAT_ID", ""))
ZALO_API = env("ZALO_API", "https://bot-api.zaloplatforms.com").rstrip("/")
IMGBB_KEY = _clean_secret(env("IMGBB_KEY", ""))
IMGBB_URL = env("IMGBB_URL", "https://api.imgbb.com/1/upload")
IMG_EXPIRE_S = int(env("IMG_EXPIRE_S", "3600"))
# =====================================================================


def log(*args):
    print(datetime.now().strftime("%H:%M:%S"), "[AI]", *args, flush=True)


def zalo_configured():
    return bool(ZALO_TOKEN and ZALO_CHAT_ID and IMGBB_KEY)


# ------------------------- Bộ nhận diện -------------------------
class YoloDetector:
    name = "YOLOv8n"

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(YOLO_MODEL)

    def detect(self, bgr):
        result = self.model.predict(bgr, classes=[0], conf=CONF, imgsz=640, verbose=False)[0]
        out = []
        for box in result.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            out.append((x1, y1, x2, y2, float(box.conf[0])))
        return out


class HogDetector:
    name = "OpenCV HOG"

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, bgr):
        rects, weights = self.hog.detectMultiScale(bgr, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, w, h), wt in zip(rects, np.ravel(weights)):
            if wt >= HOG_MIN_WEIGHT:
                score = min(0.99, 1.0 / (1.0 + math.exp(-float(wt))))
                out.append((int(x), int(y), int(x + w), int(y + h), score))
        return out


class FakeDetector:
    """Dùng để thử luồng: tạo file 'fake_person.flag' hoặc bật AI_FAKE_ALWAYS=1."""
    name = "Giả lập (thử nghiệm)"

    def detect(self, bgr):
        flag_root = Path(__file__).resolve().parent.parent / "fake_person.flag"
        flag_ai = Path(__file__).resolve().parent / "fake_person.flag"
        if env("AI_FAKE_ALWAYS", "") == "1" or flag_root.exists() or flag_ai.exists():
            h, w = bgr.shape[:2]
            return [(w // 4, h // 4, w * 3 // 4, max(h - 5, h // 4 + 10), 0.99)]
        return []


def make_detector():
    if DETECTOR == "fake":
        return FakeDetector()
    if DETECTOR in ("auto", "yolo"):
        try:
            return YoloDetector()
        except Exception as e:
            if DETECTOR == "yolo":
                raise
            log("Không nạp được YOLO (", e, ") -> chuyển sang OpenCV HOG. Cài ultralytics để dùng YOLOv8n.")
    return HogDetector()


_detector = None
alerts = deque(maxlen=20)


def get_detector():
    global _detector
    if _detector is None:
        _detector = make_detector()
        log("Bộ nhận diện:", _detector.name)
    return _detector


def annotate(bgr, boxes):
    img = bgr.copy()
    for (x1, y1, x2, y2, c) in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            img,
            f"person {c:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
    cv2.putText(
        img,
        datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
        (8, img.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )
    return img


def jpeg(img, quality=82):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Không thể mã hóa ảnh JPEG")
    return buf.tobytes()


# ------------------------- Báo qua Zalo (tùy chọn) -------------------------
def upload_imgbb(data: bytes) -> str:
    r = requests.post(
        IMGBB_URL,
        params={"key": IMGBB_KEY, "expiration": IMG_EXPIRE_S},
        files={"image": ("snap.jpg", data, "image/jpeg")},
        timeout=30,
    )
    j = r.json()
    if r.status_code != 200 or "data" not in j:
        raise RuntimeError(f"imgbb HTTP {r.status_code}: {str(j)[:150]}")
    return j["data"]["url"]


def zalo(method, body):
    r = requests.post(f"{ZALO_API}/bot{ZALO_TOKEN}/{method}", json=body, timeout=20)
    if not r.ok:
        raise RuntimeError(f"Zalo {method} HTTP {r.status_code}: {r.text[:150]}")


def send_alert(img_bytes, count, conf, reason="Phát hiện người"):
    when = datetime.now().strftime("%H:%M:%S %d/%m/%Y")
    caption = f"⚠️ AO TOM: {reason}\nThời gian: {when}\nSố người: {count} (độ tin cậy {conf:.0%})"
    entry = {"time": when, "count": count, "conf": round(conf, 2), "status": "", "link": ""}
    alerts.appendleft(entry)
    if not zalo_configured():
        entry["status"] = "Chưa cấu hình Zalo/imgbb trong .env"
        log(entry["status"])
        return False
    try:
        link = upload_imgbb(img_bytes)
        entry["link"] = link
        zalo("sendPhoto", {"chat_id": ZALO_CHAT_ID, "photo": link, "caption": caption})
        entry["status"] = "Đã gửi Zalo"
        log("Đã gửi ảnh Zalo:", link)
        return True
    except Exception as e:
        entry["status"] = f"Lỗi: {e}"
        log("Gửi Zalo lỗi:", e)
        try:
            zalo("sendMessage", {"chat_id": ZALO_CHAT_ID, "text": f"{caption}\n(Không gửi được ảnh: {e})"})
        except Exception as e2:
            log("Gửi tin báo lỗi cũng thất bại:", e2)
        return False


def analyze(data: bytes):
    """Nhận bytes ảnh (JPEG/PNG) -> (count, max_conf, boxes_list, annotated_jpeg_bytes)."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không phải file ảnh hợp lệ (chỉ hỗ trợ JPEG/PNG/WebP).")
    raw_boxes = get_detector().detect(bgr)
    boxes = [
        {"label": "person", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": round(c, 3)}
        for (x1, y1, x2, y2, c) in raw_boxes
    ]
    conf = max((b["conf"] for b in boxes), default=0.0)
    return len(boxes), conf, boxes, jpeg(annotate(bgr, raw_boxes))
