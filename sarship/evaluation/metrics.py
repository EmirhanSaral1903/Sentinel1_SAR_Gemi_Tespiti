"""Detection metrics: IoU matching, PR curve / AP, (F)ROC curves.

Boxes are (r0, c0, r1, c1) with exclusive ends (image rows/cols). For YOLO outputs
convert from (x1, y1, x2, y2) with ``xyxy_to_rc``.

* Object level PR / AP (VOC all-point interpolation, IoU >= thr, greedy by score).
* FROC: detection probability vs mean false alarms per image (or per km^2) while the
  score threshold is swept. This is the object-detection analogue of the radar ROC and is
  what we use to compare CFAR and YOLO on the same axes.
* Pixel ROC: classical Pd vs Pfa over pixels for a CFAR test statistic (I / clutter).
"""
from __future__ import annotations

import numpy as np


def xyxy_to_rc(b):
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    return b[:, [1, 0, 3, 2]]


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    r0 = np.maximum(a[:, None, 0], b[None, :, 0])
    c0 = np.maximum(a[:, None, 1], b[None, :, 1])
    r1 = np.minimum(a[:, None, 2], b[None, :, 2])
    c1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(r1 - r0, 0, None) * np.clip(c1 - c0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def center_hit_matrix(det, gt, margin=0.0):
    """1 if the detection centre falls inside the (enlarged) GT box. Lenient criterion for
    CFAR whose boxes follow bright scatterers rather than the hull outline."""
    det = np.asarray(det, float).reshape(-1, 4)
    gt = np.asarray(gt, float).reshape(-1, 4)
    cy = 0.5 * (det[:, 0] + det[:, 2])
    cx = 0.5 * (det[:, 1] + det[:, 3])
    return ((cy[:, None] >= gt[None, :, 0] - margin) & (cy[:, None] <= gt[None, :, 2] + margin) &
            (cx[:, None] >= gt[None, :, 1] - margin) & (cx[:, None] <= gt[None, :, 3] + margin)).astype(float)


def match_image(det_boxes, scores, gt_boxes, iou_thr=0.5, criterion="iou"):
    """Greedy matching by descending score. Returns tp flags (per detection, score order),
    sorted scores and number of GT."""
    det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)
    scores = np.asarray(scores, float)
    order = np.argsort(-scores)
    det_boxes, scores = det_boxes[order], scores[order]
    if criterion == "iou":
        sim = iou_matrix(det_boxes, gt_boxes)
        thr = iou_thr
    else:
        sim = center_hit_matrix(det_boxes, gt_boxes)
        thr = 0.5
    used = np.zeros(sim.shape[1], dtype=bool)
    tp = np.zeros(len(det_boxes), dtype=bool)
    for i in range(len(det_boxes)):
        if sim.shape[1] == 0:
            break
        cand = np.where(~used, sim[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            tp[i] = True
            used[j] = True
    return tp, scores, sim.shape[1]


def accumulate(per_image):
    """per_image: list of (tp, scores, n_gt) -> concatenated arrays sorted by score."""
    tp = np.concatenate([p[0] for p in per_image]) if per_image else np.zeros(0, bool)
    sc = np.concatenate([p[1] for p in per_image]) if per_image else np.zeros(0)
    img_id = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(per_image)]) if per_image else np.zeros(0)
    n_gt = sum(p[2] for p in per_image)
    o = np.argsort(-sc, kind="stable")
    return tp[o], sc[o], img_id[o], n_gt


def pr_curve(per_image):
    tp, sc, _, n_gt = accumulate(per_image)
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    return precision, recall, sc


def average_precision(precision, recall):
    """VOC2010+ all-point interpolated AP."""
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def froc_curve(per_image, area_km2=None):
    """Returns (pd, fa_rate, thresholds); fa_rate per image, or per km^2 if area given."""
    tp, sc, _, n_gt = accumulate(per_image)
    n_img = max(len(per_image), 1)
    pd = np.cumsum(tp) / max(n_gt, 1)
    fa = np.cumsum(~tp) / (area_km2 if area_km2 else n_img)
    return pd, fa, sc


def f1_at_best(precision, recall, scores):
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1)) if len(f1) else 0
    return (float(f1[i]), float(precision[i]), float(recall[i]), float(scores[i])) if len(f1) else (0, 0, 0, np.nan)


def pixel_roc(statistic, target_mask, clutter_mask, n_points=200):
    """Pd (fraction of target pixels above threshold) vs Pfa (clutter pixels above threshold)."""
    s_t = np.asarray(statistic)[target_mask & np.isfinite(statistic)]
    s_c = np.asarray(statistic)[clutter_mask & np.isfinite(statistic)]
    thr = np.unique(np.quantile(np.concatenate([s_t, s_c]), np.linspace(0, 1, n_points)))
    s_c_sorted = np.sort(s_c)
    s_t_sorted = np.sort(s_t)
    pfa = 1.0 - np.searchsorted(s_c_sorted, thr, side="right") / max(len(s_c), 1)
    pd = 1.0 - np.searchsorted(s_t_sorted, thr, side="right") / max(len(s_t), 1)
    return pfa, pd, thr


def nms(boxes, scores, iou_thr=0.5):
    """Plain NumPy non-maximum suppression (used when merging tiled YOLO predictions)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    order = np.argsort(-np.asarray(scores))
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return np.array(keep, dtype=int)
