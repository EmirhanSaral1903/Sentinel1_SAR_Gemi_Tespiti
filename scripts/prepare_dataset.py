"""Convert SSDD / HRSID to YOLO format, or generate a synthetic dataset.

    python scripts/prepare_dataset.py ssdd  --src data/SSDD  --out data/ssdd_yolo
    python scripts/prepare_dataset.py hrsid --src data/HRSID --out data/hrsid_yolo
    python scripts/prepare_dataset.py synthetic --out data/synthetic_yolo --n-train 400 --n-val 80
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sarship.deep import convert_hrsid, convert_ssdd, write_synthetic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["ssdd", "hrsid", "synthetic"])
ap.add_argument("--src")
ap.add_argument("--out", required=True)
ap.add_argument("--n-train", type=int, default=300)
ap.add_argument("--n-val", type=int, default=60)
ap.add_argument("--size", type=int, default=512)
a = ap.parse_args()
if a.kind == "ssdd":
    print(convert_ssdd(a.src, a.out))
elif a.kind == "hrsid":
    print(convert_hrsid(a.src, a.out))
else:
    print(write_synthetic(a.out, a.n_train, a.n_val, a.size))
