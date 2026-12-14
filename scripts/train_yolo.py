"""Train YOLO on a prepared dataset (needs `pip install ultralytics`).

    python scripts/train_yolo.py --data data/ssdd_yolo/dataset.yaml --model yolo11n.pt --epochs 100
Best weights end up in outputs/yolo/<name>/weights/best.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sarship.deep.yolo import train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model", default="yolo11n.pt")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default=None)
ap.add_argument("--name", default="ship")
a = ap.parse_args()
train(a.data, a.model, a.epochs, a.imgsz, a.batch, a.device, name=a.name)
