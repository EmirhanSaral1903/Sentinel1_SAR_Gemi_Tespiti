"""Compare CA/OS/K-CFAR with YOLO on the same test images: PR curves, AP and FROC.

    python scripts/compare_cfar_yolo.py --data data/ssdd_yolo --weights outputs/yolo/ship/weights/best.pt
    python scripts/compare_cfar_yolo.py --data data/synthetic_yolo          # CFAR only

Scoring
  CFAR : detections at a lenient design Pfa, score = max(I/T) over the cluster; sweeping a
         threshold on the score is equivalent to tightening the design Pfa.
  YOLO : box confidence (conf >= 0.001).
Matching: IoU >= --iou (default 0.5); --criterion center uses "centre inside GT box",
which is fairer to CFAR whose boxes hug bright scatterers instead of the hull outline.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from sarship.cfar import native_available, run_cfar  # noqa: E402
from sarship.deep import list_split, read_yolo_labels  # noqa: E402
from sarship.detection import cluster_detections, detections_to_arrays  # noqa: E402
from sarship.evaluation import (average_precision, f1_at_best, froc_curve, match_image,  # noqa: E402
                                pr_curve)


def load_intensity(img_path, data_dir, split, stem):
    npy = os.path.join(data_dir, "intensity", split, stem + ".npy")
    land = os.path.join(data_dir, "intensity", split, stem + "_land.npy")
    if os.path.exists(npy):
        inten = np.load(npy).astype(np.float64)
        mask = ~np.load(land) if os.path.exists(land) else None
        return inten, mask
    a = np.asarray(Image.open(img_path).convert("L"), dtype=np.float64)
    return (a + 1.0) ** 2, None   # 8-bit amplitude -> intensity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--weights")
    ap.add_argument("--detectors", nargs="+", default=["ca", "os", "k"])
    ap.add_argument("--pfa", type=float, default=1e-3)
    ap.add_argument("--looks", type=float, default=None, help="ENL; default: 4.4 for .npy, 1 for 8-bit")
    ap.add_argument("--guard", type=int, default=6)
    ap.add_argument("--train", type=int, default=10)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--criterion", choices=["iou", "center"], default="iou")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out", default="outputs/compare")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = list_split(a.data, a.split)
    if a.max_images:
        items = items[:a.max_images]
    backend = "cpp" if native_available() else "numpy"

    per = {d.upper() + "-CFAR": [] for d in a.detectors}
    yolo_preds = None
    if a.weights:
        from sarship.deep.yolo import predict_files
        yolo_preds = predict_files(a.weights, [p for p, _, _ in items])
        per["YOLO"] = []

    for img_path, lbl, stem in items:
        inten, mask = load_intensity(img_path, a.data, a.split, stem)
        h, w = inten.shape
        gt = read_yolo_labels(lbl, w, h)
        looks = a.looks or (4.4 if mask is not None or img_path.endswith(".png") else 1.0)
        for d in a.detectors:
            kw = dict(pfa=a.pfa, guard=a.guard, train=a.train, looks=looks, mask=mask)
            if d != "k":
                kw["backend"] = backend
            else:
                kw["shape_radius"] = 30
            res = run_cfar(d, inten, **kw)
            dets = cluster_detections(res.detections, inten, res.ratio, min_pixels=3, merge_distance=1)
            b, s = detections_to_arrays(dets)
            per[d.upper() + "-CFAR"].append(match_image(b, s, gt, a.iou, a.criterion))
        if yolo_preds is not None:
            b, s = yolo_preds[img_path]
            per["YOLO"].append(match_image(b, s, gt, a.iou, a.criterion))

    summary = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, pi in per.items():
        p, r, sc = pr_curve(pi)
        ap_ = average_precision(p, r)
        f1, pb, rb, thr = f1_at_best(p, r, sc)
        pd, fa, _ = froc_curve(pi)
        summary[name] = dict(AP=round(ap_, 4), best_F1=round(f1, 4), precision=round(pb, 4),
                             recall=round(rb, 4), score_thr=float(thr), max_recall=float(r[-1]) if len(r) else 0)
        ax1.plot(r, p, label=f"{name} (AP={ap_:.3f})")
        ax2.semilogx(np.maximum(fa, 1e-3), pd, label=name)
    crit = f"IoU >= {a.iou}" if a.criterion == "iou" else "centre inside GT box"
    ax1.set(xlabel="recall", ylabel="precision", title=f"PR ({crit})",
            xlim=(0, 1), ylim=(0, 1.02))
    ax2.set(xlabel="false alarms / image", ylabel="Pd", title="FROC", ylim=(0, 1.02))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "pr_froc.png"), dpi=130)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
