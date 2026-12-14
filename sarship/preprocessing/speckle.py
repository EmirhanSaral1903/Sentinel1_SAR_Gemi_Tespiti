"""Speckle filters on intensity images: Boxcar, Lee (1980) and Refined Lee (1981).

All filters accept NaN as no-data and ignore it in the local statistics.

Lee (multiplicative model I = x * n, E[n]=1, var[n]=Cu^2 = 1/L):
    var_x = (var_I - mean_I^2 Cu^2) / (1 + Cu^2)
    k     = var_x / var_I                     (clipped to [0, 1])
    x_hat = mean_I + k (I - mean_I)

Refined Lee: in a 7x7 window the 3x3 grid of 3x3-subwindow means is examined with four
directional gradient masks. The strongest gradient selects one of eight edge-aligned
non-square windows (half planes and diagonal halves). The Lee estimate is then computed
only from the pixels of that window, so edges (coastlines, ship hulls) are preserved.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate

from ..utils import box_sum


def _masked_moments_box(img, r):
    valid = np.isfinite(img)
    x = np.where(valid, img, 0.0).astype(np.float64)
    n = box_sum(valid.astype(np.float64), r)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = box_sum(x, r) / n
        m2 = box_sum(x * x, r) / n
    return m, np.maximum(m2 - m * m, 0.0)


def boxcar(img, size=5):
    m, _ = _masked_moments_box(img, size // 2)
    m[~np.isfinite(img)] = np.nan
    return m


def _lee_combine(img, mean, var, looks):
    cu2 = 1.0 / looks
    with np.errstate(invalid="ignore", divide="ignore"):
        var_x = (var - mean * mean * cu2) / (1.0 + cu2)
        k = np.clip(var_x / var, 0.0, 1.0)
    k = np.where(np.isfinite(k), k, 0.0)
    out = mean + k * (img - mean)
    out[~np.isfinite(img)] = np.nan
    return out


def lee(img, size=7, looks=4.4):
    """Classical Lee filter. ``looks`` is the ENL of the input (S1 IW GRDH ~ 4.4)."""
    img = np.asarray(img, dtype=np.float64)
    m, v = _masked_moments_box(img, size // 2)
    return _lee_combine(img, m, v, looks)


def _refined_lee_masks():
    """Eight 7x7 directional windows (row i, column j, centre 3,3)."""
    i, j = np.mgrid[0:7, 0:7]
    return [
        (j >= 3),          # 0: right half   (vertical edge, keep right)
        (j <= 3),          # 1: left half
        (i >= 3),          # 2: lower half   (horizontal edge, keep lower)
        (i <= 3),          # 3: upper half
        (i <= j),          # 4: upper-right triangle (edge along the main diagonal)
        (i >= j),          # 5: lower-left triangle
        (i + j <= 6),      # 6: upper-left triangle  (edge along the anti-diagonal)
        (i + j >= 6),      # 7: lower-right triangle
    ]


def refined_lee(img, looks=4.4):
    img = np.asarray(img, dtype=np.float64)
    valid = np.isfinite(img)
    x = np.where(valid, img, 0.0)
    vf = valid.astype(np.float64)

    # 3x3 means sampled at offsets (-2, 0, +2) => 3x3 grid of subwindow means in 7x7
    m3, _ = _masked_moments_box(img, 1)
    m3 = np.where(np.isfinite(m3), m3, 0.0)
    pad = np.pad(m3, 2, mode="edge")
    h, w = img.shape

    def M(a, b):  # subwindow mean at offset (2a, 2b)
        return pad[2 + 2 * a:2 + 2 * a + h, 2 + 2 * b:2 + 2 * b + w]

    g_vert = (M(-1, 1) + M(0, 1) + M(1, 1)) - (M(-1, -1) + M(0, -1) + M(1, -1))   # change along j
    g_horz = (M(1, -1) + M(1, 0) + M(1, 1)) - (M(-1, -1) + M(-1, 0) + M(-1, 1))   # change along i
    g_d1 = (M(-1, 0) + M(-1, 1) + M(0, 1)) - (M(0, -1) + M(1, -1) + M(1, 0))      # across main diag
    g_d2 = (M(-1, -1) + M(-1, 0) + M(0, -1)) - (M(0, 1) + M(1, 0) + M(1, 1))      # across anti diag
    grads = np.abs(np.stack([g_vert, g_horz, g_d1, g_d2]))
    direction = np.argmax(grads, axis=0)

    c = M(0, 0)
    # choose the side whose neighbouring subwindow is most similar to the centre
    choose = np.where(direction == 0, np.where(np.abs(M(0, 1) - c) < np.abs(M(0, -1) - c), 0, 1),
             np.where(direction == 1, np.where(np.abs(M(1, 0) - c) < np.abs(M(-1, 0) - c), 2, 3),
             np.where(direction == 2, np.where(np.abs(M(-1, 1) - c) < np.abs(M(1, -1) - c), 4, 5),
                      np.where(np.abs(M(-1, -1) - c) < np.abs(M(1, 1) - c), 6, 7))))

    mean = np.zeros_like(img)
    var = np.zeros_like(img)
    for k, mask in enumerate(_refined_lee_masks()):
        sel = choose == k
        if not sel.any():
            continue
        kern = mask.astype(np.float64)
        n = correlate(vf, kern, mode="constant")
        s1 = correlate(x, kern, mode="constant")
        s2 = correlate(x * x, kern, mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            mk = s1 / n
            vk = np.maximum(s2 / n - mk * mk, 0.0)
        mean[sel] = mk[sel]
        var[sel] = vk[sel]
    return _lee_combine(img, mean, var, looks)
