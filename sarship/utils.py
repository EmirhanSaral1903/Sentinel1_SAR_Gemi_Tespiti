"""Small numerical helpers shared by several modules."""
from __future__ import annotations

import numpy as np


def integral_image(x: np.ndarray) -> np.ndarray:
    """Summed-area table with a leading row/column of zeros (shape (H+1, W+1))."""
    s = np.zeros((x.shape[0] + 1, x.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(x, axis=0, dtype=np.float64), axis=1, out=s[1:, 1:])
    return s


def box_sum(x: np.ndarray, r: int) -> np.ndarray:
    """Sum of ``x`` over a (2r+1)x(2r+1) window centred on each pixel.

    Outside the image counts as zero, so pair it with ``box_sum(valid, r)`` to
    obtain the number of valid samples at the borders.
    """
    if r < 0:
        return np.zeros(x.shape, dtype=np.float64)
    h, w = x.shape
    xp = np.pad(x.astype(np.float64, copy=False), r)
    s = integral_image(xp)
    k = 2 * r + 1
    return s[k:k + h, k:k + w] - s[:h, k:k + w] - s[k:k + h, :w] + s[:h, :w]


def ring_sum(x: np.ndarray, guard: int, train: int) -> np.ndarray:
    """Sum over a square training ring: outer radius guard+train minus inner radius guard."""
    return box_sum(x, guard + train) - box_sum(x, guard)


def box_mean(x: np.ndarray, r: int, valid: np.ndarray | None = None) -> np.ndarray:
    """Mean over a (2r+1)^2 window, ignoring invalid pixels."""
    if valid is None:
        valid = np.ones(x.shape, dtype=bool)
    xs = np.where(valid, x, 0.0)
    n = box_sum(valid.astype(np.float64), r)
    with np.errstate(invalid="ignore", divide="ignore"):
        return box_sum(xs, r) / n


def to_db(x: np.ndarray, floor: float = 1e-10) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x, floor))


def from_db(x_db: np.ndarray) -> np.ndarray:
    return 10.0 ** (np.asarray(x_db) / 10.0)


def estimate_enl(intensity: np.ndarray) -> float:
    """Equivalent number of looks of a homogeneous intensity region: mean^2 / var."""
    v = np.asarray(intensity, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    return float(v.mean() ** 2 / v.var())
