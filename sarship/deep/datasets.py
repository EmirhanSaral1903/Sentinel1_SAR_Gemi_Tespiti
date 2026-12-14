"""Dataset preparation for YOLO (Ultralytics format).

Supported sources
-----------------
* SSDD  (Li et al. 2017; "Official-SSDD", Zhang et al. 2021): PASCAL-VOC XML boxes.
  Split: if the folder names contain train/test they are used, otherwise the official
  rule is applied (image index ending in 1 or 9 -> test).
* HRSID (Wei et al. 2020): COCO JSON (annotations/train2017.json, test2017.json).
* Synthetic scenes from ``sarship.simulation`` (no download needed, for pipeline tests).

Output layout
-------------
    out/images/{train,val}/*.jpg|png
    out/labels/{train,val}/*.txt      "0 cx cy w h" normalised
    out/dataset.yaml
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def _link_or_copy(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_label(path, boxes_xyxy, w, h):
    with open(path, "w") as f:
        for x1, y1, x2, y2 in boxes_xyxy:
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            f.write(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                    f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")


def write_yaml(out):
    p = os.path.join(out, "dataset.yaml")
    with open(p, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\n"
                "names:\n  0: ship\n")
    return p


def _prepare_dirs(out):
    for s in ("train", "val"):
        os.makedirs(os.path.join(out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", s), exist_ok=True)


def ssdd_official_split(stem: str) -> str:
    m = re.findall(r"\d+", stem)
    if not m:
        return "train"
    return "val" if m[-1][-1] in "19" else "train"


def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    w = float(root.findtext("size/width"))
    h = float(root.findtext("size/height"))
    boxes = []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        if bb is None:  # rotated-box variants
            continue
        boxes.append([float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
    return w, h, np.array(boxes, dtype=float).reshape(-1, 4)


def convert_ssdd(root, out):
    _prepare_dirs(out)
    images = {}
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if p.lower().endswith(IMG_EXT):
            images.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    n = {"train": 0, "val": 0}
    for xml in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True):
        stem = os.path.splitext(os.path.basename(xml))[0]
        if stem not in images:
            continue
        low = os.path.relpath(xml, root).lower().replace("\\", "/")
        if "test" in low:
            split = "val"
        elif "train" in low:
            split = "train"
        else:
            split = ssdd_official_split(stem)
        w, h, boxes = parse_voc(xml)
        img = images[stem]
        _link_or_copy(img, os.path.join(out, "images", split, os.path.basename(img)))
        _write_label(os.path.join(out, "labels", split, stem + ".txt"), boxes, w, h)
        n[split] += 1
    print(f"SSDD -> {out}: {n}")
    return write_yaml(out)


def convert_hrsid(root, out):
    _prepare_dirs(out)
    imgdir_cands = [d for d in glob.glob(os.path.join(root, "**", "JPEGImages"), recursive=True)]
    imgdir = imgdir_cands[0] if imgdir_cands else root
    n = {}
    for js in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
        name = os.path.basename(js).lower()
        split = "val" if "test" in name else "train" if "train" in name else None
        if split is None:
            continue
        with open(js, "r", encoding="utf-8") as f:
            coco = json.load(f)
        anns = {}
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            anns.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
        for im in coco["images"]:
            src = os.path.join(imgdir, im["file_name"])
            if not os.path.exists(src):
                continue
            stem = os.path.splitext(im["file_name"])[0]
            _link_or_copy(src, os.path.join(out, "images", split, os.path.basename(src)))
            _write_label(os.path.join(out, "labels", split, stem + ".txt"),
                         anns.get(im["id"], []), im["width"], im["height"])
            n[split] = n.get(split, 0) + 1
    print(f"HRSID -> {out}: {n}")
    return write_yaml(out)


def write_synthetic(out, n_train=200, n_val=50, size=512, seed=0, **scene_kw):
    """Synthetic YOLO dataset; also stores the float32 intensity (.npy) for CFAR."""
    from PIL import Image

    from ..simulation import make_scene, scene_to_uint8
    _prepare_dirs(out)
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        os.makedirs(os.path.join(out, "intensity", split), exist_ok=True)
        for i in range(n):
            sc = make_scene((size, size), n_ships=int(rng.integers(3, 15)),
                            nu=float(rng.uniform(1.0, 8.0)), with_land=bool(rng.random() < 0.4),
                            rng=rng, **scene_kw)
            stem = f"syn_{split}_{i:04d}"
            Image.fromarray(scene_to_uint8(sc.intensity)).save(
                os.path.join(out, "images", split, stem + ".png"))
            np.save(os.path.join(out, "intensity", split, stem + ".npy"), sc.intensity.astype(np.float32))
            np.save(os.path.join(out, "intensity", split, stem + "_land.npy"), sc.land)
            b = sc.boxes  # r0 c0 r1 c1
            _write_label(os.path.join(out, "labels", split, stem + ".txt"),
                         b[:, [1, 0, 3, 2]], size, size)
    return write_yaml(out)


def read_yolo_labels(label_path, w, h):
    """YOLO txt -> boxes (r0, c0, r1, c1) in pixels."""
    if not os.path.exists(label_path):
        return np.zeros((0, 4))
    a = np.loadtxt(label_path, ndmin=2)
    if a.size == 0:
        return np.zeros((0, 4))
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    return np.stack([cy - bh / 2, cx - bw / 2, cy + bh / 2, cx + bw / 2], axis=1)


def list_split(dataset_dir, split="val"):
    imgs = sorted(p for p in glob.glob(os.path.join(dataset_dir, "images", split, "*"))
                  if p.lower().endswith(IMG_EXT))
    out = []
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        out.append((p, os.path.join(dataset_dir, "labels", split, stem + ".txt"), stem))
    return out
