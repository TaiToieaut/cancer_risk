"""Nạp mô hình YOLO phát hiện nốt phổi và chạy nhận diện trên ảnh."""
import os
from pathlib import Path

import numpy as np
from PIL import Image

# Có thể đổi bằng biến môi trường: export YOLO_WEIGHTS=/duong/dan/best.pt
YOLO_WEIGHTS = Path(os.environ.get(
    "YOLO_WEIGHTS",
    "/home/taitoi/Source_AI_YOLO/yolov5/runs/detect/CHEST_NODULE_YOLO26S-2/weights/best.pt",
))


def load_yolo(path: Path = YOLO_WEIGHTS):
    from ultralytics import YOLO
    return YOLO(str(path))


def detect(model, image: Image.Image, conf: float = 0.25,
           iou: float = 0.45, imgsz: int = 640):
    """Trả về (ảnh đã vẽ khung RGB, danh sách kết quả dạng dict)."""
    rgb = np.array(image.convert("RGB"))
    bgr = rgb[:, :, ::-1]  # ultralytics coi mảng numpy là BGR

    r = model.predict(source=bgr, conf=conf, iou=iou,
                      imgsz=imgsz, verbose=False)[0]

    annotated = Image.fromarray(r.plot()[:, :, ::-1])  # BGR -> RGB

    rows = []
    for b in r.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        rows.append({
            "Lớp": r.names[int(b.cls[0])],
            "Độ tin cậy": round(float(b.conf[0]), 3),
            "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
        })
    return annotated, rows