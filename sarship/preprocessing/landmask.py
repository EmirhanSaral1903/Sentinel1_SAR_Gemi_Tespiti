"""Land masking.

1. Vector mask: rasterise land polygons (GeoJSON, e.g. OSM land polygons or GSHHG
   converted to GeoJSON) onto the image using per-pixel lat/lon from the geolocation grid.
2. Data-driven fallback: Otsu threshold on heavily smoothed sigma0 (dB) + morphology +
   removal of small components (ships must never be classified as land).
Both are usually buffered by a few hundred metres to suppress coastal clutter / harbours.
"""
from __future__ import annotations

import json

import numpy as np
from matplotlib.path import Path
from scipy import ndimage as ndi

from ..utils import box_mean, to_db


def load_geojson_polygons(path, bbox=None):
    """Return a list of polygons, each a list of rings [(lon, lat), ...]. bbox=(lon0,lat0,lon1,lat1)."""
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    polys = []
    for ft in feats:
        geom = ft.get("geometry", ft)
        if geom["type"] == "Polygon":
            cand = [geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            cand = geom["coordinates"]
        else:
            continue
        for poly in cand:
            ring = np.asarray(poly[0])
            if bbox is not None:
                if (ring[:, 0].max() < bbox[0] or ring[:, 0].min() > bbox[2] or
                        ring[:, 1].max() < bbox[1] or ring[:, 1].min() > bbox[3]):
                    continue
            polys.append([np.asarray(r)[:, :2] for r in poly])
    return polys


def rasterize_polygons(lat, lon, polygons):
    """Boolean mask (True = inside any polygon, holes respected) for per-pixel lat/lon arrays."""
    pts = np.column_stack([lon.ravel(), lat.ravel()])
    mask = np.zeros(pts.shape[0], dtype=bool)
    lon0, lon1, lat0, lat1 = lon.min(), lon.max(), lat.min(), lat.max()
    for rings in polygons:
        outer = rings[0]
        if (outer[:, 0].max() < lon0 or outer[:, 0].min() > lon1 or
                outer[:, 1].max() < lat0 or outer[:, 1].min() > lat1):
            continue
        inside = Path(outer).contains_points(pts)
        for hole in rings[1:]:
            inside &= ~Path(hole).contains_points(pts)
        mask |= inside
    return mask.reshape(lat.shape)


def otsu_threshold(values, bins=256):
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=bins)
    p = hist.astype(np.float64) / hist.sum()
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = (mu_t * w0 - mu) ** 2 / (w0 * (1.0 - w0))
    return centers[np.nanargmax(sb)]


def landmask_from_backscatter(sigma0, smooth_radius=15, min_area_px=20000, threshold_db=None,
                              min_contrast_db=4.0):
    """Land = large bright regions of the dB-smoothed image (Otsu). Returns (mask, threshold_db).

    Otsu always splits a histogram in two, even a unimodal sea-only one. If the two Otsu
    classes differ by less than ``min_contrast_db`` (land/sea contrast is normally > 8 dB,
    smoothed sea texture only a few dB), the image is taken to contain no land and an
    empty mask is returned with threshold NaN. Not applied when ``threshold_db`` is given.
    """
    valid = np.isfinite(sigma0) & (np.nan_to_num(sigma0) > 0)
    # smoothing in dB: a window straddling the coast crosses the (dB-midpoint) threshold
    # when half of it is land, so the boundary is unbiased (a linear mean would push the
    # bright land several pixels out to sea)
    sm_db = box_mean(np.where(valid, to_db(np.where(valid, sigma0, 1.0)), 0.0), smooth_radius, valid)
    if threshold_db is None:
        v = sm_db[valid]
        thr = otsu_threshold(v)
        lo, hi = v[v <= thr], v[v > thr]
        if lo.size == 0 or hi.size == 0 or hi.mean() - lo.mean() < min_contrast_db:
            return np.zeros(sigma0.shape, dtype=bool), float("nan")
    else:
        thr = threshold_db
    land = (sm_db > thr) & valid
    land = ndi.binary_opening(land, iterations=3)
    land = ndi.binary_closing(land, iterations=3)
    lab, n = ndi.label(land)
    if n:
        sizes = ndi.sum(land, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes >= min_area_px
        land = keep[lab]
    land = ndi.binary_fill_holes(land)
    return land, float(thr)


def buffer_mask(mask, pixels: int):
    if pixels <= 0:
        return mask
    st = ndi.generate_binary_structure(2, 1)
    return ndi.binary_dilation(mask, structure=st, iterations=int(pixels))
