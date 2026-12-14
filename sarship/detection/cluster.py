"""Turn a CFAR detection mask into ship objects (connected components)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class Detection:
    row: float          # intensity-weighted centroid
    col: float
    r0: int
    c0: int
    r1: int             # exclusive
    c1: int
    n_pixels: int
    peak: float         # peak intensity
    score: float        # max I/T over the cluster (CFAR) or detector confidence
    length_m: float = float("nan")
    width_m: float = float("nan")
    lat: float = float("nan")
    lon: float = float("nan")

    @property
    def box(self):
        return (self.r0, self.c0, self.r1, self.c1)

    def to_dict(self):
        return asdict(self)


def _extent(rows, cols, w, dy, dx):
    """Length/width from the 2-D second moments of the cluster (metres)."""
    if len(rows) < 2:
        return dy, dx
    y = (rows - np.average(rows, weights=w)) * dy
    x = (cols - np.average(cols, weights=w)) * dx
    cov = np.cov(np.vstack([y, x]), aweights=w)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    # uniform rectangle: var = L^2 / 12
    return float(np.sqrt(12 * max(ev[0], 0)) + max(dx, dy)), float(np.sqrt(12 * max(ev[1], 0)) + min(dx, dy))


def cluster_detections(det_mask, intensity, ratio=None, min_pixels=2, max_pixels=5000,
                       connectivity=2, merge_distance=0, pixel_spacing=(10.0, 10.0)):
    """Label connected components and return a list of Detection.

    merge_distance > 0 closes gaps of that many pixels first (fragmented ship returns).
    pixel_spacing = (azimuth, range) in metres, used for the length estimate.
    """
    m = det_mask.astype(bool)
    if merge_distance > 0:
        lab_src = ndi.binary_closing(m, iterations=merge_distance) | m
    else:
        lab_src = m
    st = ndi.generate_binary_structure(2, connectivity)
    lab, n = ndi.label(lab_src, structure=st)
    out = []
    if n == 0:
        return out
    objs = ndi.find_objects(lab)
    img = np.nan_to_num(np.asarray(intensity, dtype=np.float64))
    rat = None if ratio is None else np.nan_to_num(np.asarray(ratio, dtype=np.float64))
    for k, sl in enumerate(objs, start=1):
        sub = (lab[sl] == k) & m[sl]
        npx = int(sub.sum())
        if npx < min_pixels or npx > max_pixels:
            continue
        rr, cc = np.nonzero(sub)
        wts = img[sl][sub]
        wsum = wts.sum() if wts.sum() > 0 else 1.0
        r = sl[0].start + float((rr * wts).sum() / wsum)
        c = sl[1].start + float((cc * wts).sum() / wsum)
        score = float(rat[sl][sub].max()) if rat is not None else float(wts.max())
        ln, wd = _extent(rr.astype(float), cc.astype(float), np.maximum(wts, 1e-12), *pixel_spacing)
        out.append(Detection(r, c, sl[0].start, sl[1].start, sl[0].stop, sl[1].stop, npx,
                             float(wts.max()), score, ln, wd))
    return out


def detections_to_arrays(dets):
    boxes = np.array([d.box for d in dets], dtype=float).reshape(-1, 4)
    scores = np.array([d.score for d in dets], dtype=float)
    return boxes, scores
