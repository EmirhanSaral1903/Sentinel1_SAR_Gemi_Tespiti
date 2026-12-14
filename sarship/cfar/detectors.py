"""2-D CFAR detectors on SAR intensity images, implemented from scratch.

Window geometry (square, centred on the cell under test):

    +-----------------------+
    |   training ring       |   outer half-width  guard + train
    |   +---------------+   |
    |   |  guard band   |   |   inner half-width  guard  (excluded: ship pixels)
    |   |      CUT      |   |
    |   +---------------+   |
    +-----------------------+

All detectors support a validity mask (False = land / no-data); only valid pixels are
used as clutter samples, and the threshold multiplier is recomputed for the actual number
of valid training cells so the design Pfa holds near the coast as well.

Back-ends: ``backend="numpy"`` (vectorised, integral images / block-wise order statistics)
or ``backend="cpp"`` (sarship/cfar/native/cfar.cpp via ctypes; CA and OS).
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from ..utils import ring_sum
from . import theory


@dataclass
class CFARResult:
    detections: np.ndarray   # bool
    threshold: np.ndarray    # float, NaN where undefined
    clutter: np.ndarray      # local clutter level estimate (mean or order statistic)
    n_train: np.ndarray      # number of valid training cells
    params: dict

    @property
    def ratio(self):
        """Test statistic I / T (>1 means detection); useful as a detection score."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.params["_img"] / self.threshold

    def empirical_pfa(self, clutter_mask=None):
        ok = np.isfinite(self.threshold)
        if clutter_mask is not None:
            ok &= clutter_mask
        return float(self.detections[ok].mean()), int(ok.sum())


def ring_size(guard: int, train: int) -> int:
    return (2 * (guard + train) + 1) ** 2 - (2 * guard + 1) ** 2


def _prepare(img, mask):
    img = np.asarray(img, dtype=np.float64)
    valid = np.isfinite(img)
    if mask is not None:
        valid &= mask.astype(bool)
    return img, valid


def _alpha_table(kind, pfa, n_max, counts, looks, q=0.75):
    """Dense alpha table indexed by training-cell count (only occurring counts filled)."""
    tab = np.full(n_max + 1, np.nan)
    for n, a in _alpha_table_lazy(kind, pfa, counts, looks, q).items():
        tab[n] = a
    return tab


def _alpha_table_lazy(kind, pfa, counts, looks, q=0.75):
    """Alpha only for the counts that actually occur (fast for big rings)."""
    tab = {}
    for n in np.unique(counts):
        n = int(n)
        tab[n] = (theory.ca_alpha(pfa, n, looks) if kind == "ca"
                  else theory.os_alpha(pfa, n, theory.os_rank(n, q), looks))
    return tab


# ----------------------------------------------------------------- native back-end
_LIB = None


def _native():
    global _LIB
    if _LIB is None:
        from .build_native import lib_path
        p = lib_path()
        if not os.path.exists(p):
            raise RuntimeError("native library not built: run `python -m sarship.cfar.build_native`")
        lib = ctypes.CDLL(p)
        f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        ci = ctypes.c_int
        lib.ca_cfar.argtypes = [f32, u8, ci, ci, ci, ci, f64, ci, ci, f32, u8]
        lib.os_cfar.argtypes = [f32, u8, ci, ci, ci, ci, ctypes.c_double, f64, ci, ci, f32, u8]
        _LIB = lib
    return _LIB


def native_available() -> bool:
    try:
        _native()
        return True
    except Exception:
        return False


def _run_native(kind, img, valid, test, guard, train, alpha_tab, min_valid, q=0.75):
    lib = _native()
    h, w = img.shape
    im32 = np.ascontiguousarray(np.where(test, img, np.nan), dtype=np.float32)
    v8 = np.ascontiguousarray(valid, dtype=np.uint8)
    tab = np.ascontiguousarray(np.nan_to_num(alpha_tab, nan=np.inf), dtype=np.float64)
    thr = np.empty((h, w), np.float32)
    det = np.empty((h, w), np.uint8)
    n_max = len(alpha_tab) - 1
    if kind == "ca":
        lib.ca_cfar(im32, v8, h, w, guard, train, tab, n_max, min_valid, thr, det)
    else:
        lib.os_cfar(im32, v8, h, w, guard, train, float(q), tab, n_max, min_valid, thr, det)
    return thr.astype(np.float64), det.astype(bool)


# ----------------------------------------------------------------- CA-CFAR
def ca_cfar(img, pfa=1e-5, guard=4, train=8, looks=1.0, mask=None, min_valid_frac=0.5,
            two_pass=False, backend="numpy") -> CFARResult:
    img, valid = _prepare(img, mask)
    n_max = ring_size(guard, train)
    min_valid = int(np.ceil(min_valid_frac * n_max))
    vf = valid.astype(np.float64)
    params = dict(kind="ca", pfa=pfa, guard=guard, train=train, looks=looks, _img=img)

    def once(valid_train):
        n = np.rint(ring_sum(valid_train.astype(np.float64), guard, train)).astype(int)
        s = ring_sum(np.where(valid_train, img, 0.0), guard, train)
        ok = (n >= min_valid) & valid
        if backend == "cpp":
            tab = _alpha_table("ca", pfa, n_max, n[ok], looks)
            thr, det = _run_native("ca", img, valid_train, valid, guard, train, tab, min_valid)
        else:
            tab = _alpha_table_lazy("ca", pfa, n[ok], looks)
            alpha = np.full(img.shape, np.nan)
            for k, a in tab.items():
                alpha[(n == k) & ok] = a
            with np.errstate(invalid="ignore", divide="ignore"):
                thr = alpha * s / n
            thr[~ok] = np.nan
            det = np.nan_to_num(img) > np.nan_to_num(thr, nan=np.inf)
        with np.errstate(invalid="ignore", divide="ignore"):
            clutter = s / n
        return thr, det, clutter, n

    thr, det, clutter, n = once(valid)
    if two_pass:
        censor = ndi.binary_dilation(det, iterations=2)
        thr, det, clutter, n = once(valid & ~censor)
    return CFARResult(det & valid, thr, clutter, n, params)


# ----------------------------------------------------------------- OS-CFAR
def _ring_offsets(guard, train):
    ro = guard + train
    a, b = np.mgrid[-ro:ro + 1, -ro:ro + 1]
    keep = np.maximum(np.abs(a), np.abs(b)) > guard
    return a[keep], b[keep]


def os_cfar(img, pfa=1e-5, guard=4, train=8, q=0.75, looks=1.0, mask=None, min_valid_frac=0.5,
            backend="numpy", block_elems=40_000_000) -> CFARResult:
    img, valid = _prepare(img, mask)
    h, w = img.shape
    n_max = ring_size(guard, train)
    min_valid = int(np.ceil(min_valid_frac * n_max))
    params = dict(kind="os", pfa=pfa, guard=guard, train=train, q=q, looks=looks, _img=img)
    n = np.rint(ring_sum(valid.astype(np.float64), guard, train)).astype(int)

    ok = (n >= min_valid) & valid
    if backend == "cpp":
        tab = _alpha_table("os", pfa, n_max, n[ok], looks, q)
        thr, det = _run_native("os", img, valid, valid, guard, train, tab, min_valid, q)
        with np.errstate(invalid="ignore", divide="ignore"):
            alpha = np.where(n >= min_valid, tab[np.clip(n, 0, n_max)], np.nan)
            clutter = thr / alpha
        return CFARResult(det, thr, clutter, n, params)

    ro = guard + train
    dr, dc = _ring_offsets(guard, train)
    pad = np.pad(np.where(valid, img, np.nan), ro, constant_values=np.nan).astype(np.float32)
    order_stat = np.full((h, w), np.nan)
    rows_per_block = max(1, block_elems // (w * len(dr)))
    k_full = theory.os_rank(n_max, q)
    for r0 in range(0, h, rows_per_block):
        r1 = min(h, r0 + rows_per_block)
        vals = np.empty((r1 - r0, w, len(dr)), np.float32)
        for k, (a, b) in enumerate(zip(dr, dc)):
            vals[:, :, k] = pad[r0 + ro + a:r1 + ro + a, ro + b:ro + b + w]
        nb = n[r0:r1]
        full = nb == n_max
        if full.any():   # fast path: fixed rank, no NaN
            v = vals[full]
            order_stat[r0:r1][full] = np.partition(v, k_full - 1, axis=1)[:, k_full - 1]
        part = (~full) & ok[r0:r1]
        full &= ok[r0:r1]
        if part.any():   # coastal pixels: NaNs sort last, rank depends on count
            v = np.sort(vals[part], axis=1)
            kk = np.clip(np.ceil(q * nb[part]).astype(int), 1, None) - 1
            order_stat[r0:r1][part] = np.take_along_axis(v, kk[:, None], axis=1)[:, 0]
    tab = _alpha_table_lazy("os", pfa, n[ok], looks, q)
    alpha = np.full(img.shape, np.nan)
    for k, a in tab.items():
        alpha[(n == k) & ok] = a
    thr = alpha * order_stat
    det = np.nan_to_num(img) > np.nan_to_num(thr, nan=np.inf)
    return CFARResult(det, thr, order_stat, n, params)


# ----------------------------------------------------------------- K-CFAR
_K_TABLES: dict = {}


def k_cfar(img, pfa=1e-5, guard=4, train=8, looks=1.0, mask=None, shape_radius=None,
           min_valid_frac=0.5, two_pass=True, nu_fixed=None, estimator="log") -> CFARResult:
    """K-distribution CFAR.

    Local mean mu from the training ring; shape nu from the method of moments over a
    (larger) ring of outer radius ``shape_radius`` (default: same ring) unless ``nu_fixed``
    is given. Threshold T = tau(nu; Pfa, L) * mu with tau from the exact K CCDF.
    ``estimator``: "log" (log-moments, robust, default) or "moments" (E[I^2]/E[I]^2).
    ``two_pass`` censors first-pass detections from the training data (bright ships in the
    ring would otherwise inflate the variance and mask neighbouring targets).
    """
    img, valid = _prepare(img, mask)
    key = (float(pfa), float(looks))
    if key not in _K_TABLES:
        _K_TABLES[key] = theory.KThresholdTable(pfa, looks)
    table = _K_TABLES[key]
    n_max = ring_size(guard, train)
    min_valid = int(np.ceil(min_valid_frac * n_max))
    sr = shape_radius or guard + train
    params = dict(kind="k", pfa=pfa, guard=guard, train=train, looks=looks,
                  shape_radius=sr, estimator=estimator, _img=img)

    def once(vt):
        x = np.where(vt, img, 0.0)
        vf = vt.astype(np.float64)
        n = np.rint(ring_sum(vf, guard, train)).astype(int)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = ring_sum(x, guard, train) / n
            if nu_fixed is not None:
                nu = np.full(img.shape, float(nu_fixed))
            else:
                ns = ring_sum(vf, guard, sr - guard)
                m1 = ring_sum(x, guard, sr - guard) / ns
                if estimator == "log":
                    lx = np.where(vt & (img > 0), np.log(np.where(img > 0, img, 1.0)), 0.0)
                    ml = ring_sum(lx, guard, sr - guard) / ns
                    nu = theory.k_shape_from_logmoments(m1, ml, looks)
                else:
                    m2 = ring_sum(x * x, guard, sr - guard) / ns
                    nu = theory.k_shape_from_moments(m1, m2, looks)
        thr = table(np.nan_to_num(nu, nan=table.nu[-1])) * mu
        ok = (n >= min_valid) & valid & np.isfinite(thr)
        thr = np.where(ok, thr, np.nan)
        det = np.nan_to_num(img) > np.nan_to_num(thr, nan=np.inf)
        return thr, det, mu, n, nu

    thr, det, mu, n, nu = once(valid)
    if two_pass:
        censor = ndi.binary_dilation(det, iterations=2)
        thr, det, mu, n, nu = once(valid & ~censor)
    params["nu"] = nu
    return CFARResult(det, thr, mu, n, params)


def run_cfar(kind: str, img, **kw) -> CFARResult:
    kind = kind.lower()
    if kind in ("ca", "ca-cfar"):
        return ca_cfar(img, **kw)
    if kind in ("os", "os-cfar"):
        return os_cfar(img, **kw)
    if kind in ("k", "k-cfar"):
        kw.pop("backend", None)
        return k_cfar(img, **kw)
    raise ValueError(kind)
