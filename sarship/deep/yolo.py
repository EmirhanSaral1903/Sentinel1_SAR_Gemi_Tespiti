"""YOLO (Ultralytics) training / inference helpers.

Ultralytics is an optional dependency:  pip install ultralytics
"""
from __future__ import annotations

import numpy as np

from ..evaluation.metrics import nms
from ..simulation.scene import scene_to_uint8


def _yolo(weights):
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover
        raise ImportError("YOLO needs `pip install ultralytics` (and PyTorch).") from e
    return YOLO(weights)


def train(data_yaml, model="yolo11n.pt", epochs=100, imgsz=640, batch=16, device=None,
          project="outputs/yolo", name="ship", **kw):
    """Fine-tune a COCO-pretrained YOLO on the ship dataset. SAR-friendly augmentations:
    no hue/saturation jitter (single channel), flips in both axes, mosaic on."""
    import os
    m = _yolo(model)
    # absolute path: recent Ultralytics nests relative projects under runs/detect/
    return m.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                   project=os.path.abspath(project), name=name, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3,
                   flipud=0.5, fliplr=0.5, degrees=0.0, mosaic=1.0, **kw)


def predict_files(weights, paths, conf=0.001, imgsz=640, device=None):
    """Returns {path: (boxes_rc (n,4), scores (n,))}."""
    m = _yolo(weights)
    out = {}
    for p in paths:
        r = m.predict(p, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        sc = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
        out[p] = (xyxy[:, [1, 0, 3, 2]], sc)
    return out


def predict_large(weights, intensity, tile=640, overlap=128, conf=0.05, imgsz=640,
                  db_range=(-25.0, 5.0), iou_merge=0.5, device=None):
    """Sliding-window inference on a large calibrated scene (sigma0, linear)."""
    m = _yolo(weights)
    img8 = scene_to_uint8(intensity, db_range)
    h, w = img8.shape
    step = tile - overlap
    boxes, scores = [], []
    for r0 in range(0, max(h - overlap, 1), step):
        for c0 in range(0, max(w - overlap, 1), step):
            t = img8[r0:r0 + tile, c0:c0 + tile]
            if t.size == 0 or (t == 0).mean() > 0.9:
                continue
            rgb = np.repeat(t[:, :, None], 3, axis=2)
            res = m.predict(rgb, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
            if len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            boxes.append(xyxy[:, [1, 0, 3, 2]] + np.array([r0, c0, r0, c0]))
            scores.append(res.boxes.conf.cpu().numpy())
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    b, s = np.concatenate(boxes), np.concatenate(scores)
    keep = nms(b, s, iou_merge)
    return b[keep], s[keep]
