"""Sentinel-1 GRD ship detection pipeline (real data).

SAFE -> sigma0 calibration + thermal noise removal -> land mask (GeoJSON or backscatter)
-> CFAR (CA / OS / K) -> clustering -> rigorous range-Doppler geocoding (validated against
the annotation tie-point grid) -> optional AIS association with moving-target azimuth
shift correction -> CSV / GeoJSON / quick-look PNG / summary.json

Example
    python scripts/run_s1_pipeline.py --safe data/S1A_IW_GRDH_1SDV_..._.SAFE --pol vv \
        --bbox 11.40 56.00 12.10 56.40 --detector k --pfa 1e-6 \
        --land-geojson data/land_polygons.geojson --ais data/ais.csv --out outputs/s1_run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sarship.ais import apply_azimuth_shift, load_ais_csv, match_detections_ais, positions_at  # noqa: E402
from sarship.cfar import native_available, run_cfar  # noqa: E402
from sarship.detection import cluster_detections, detections_to_csv, detections_to_geojson  # noqa: E402
from sarship.geocoding import geodesic_distance_approx  # noqa: E402
from sarship.io import S1GRDProduct, Window  # noqa: E402
from sarship.preprocessing import (buffer_mask, landmask_from_backscatter,  # noqa: E402
                                   load_geojson_polygons, rasterize_polygons)
from sarship.utils import to_db  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--safe", required=True)
    ap.add_argument("--pol", default="vv")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--window", type=int, nargs=4, metavar=("R0", "R1", "C0", "C1"),
                     help="pixel window: rows (azimuth lines) R0..R1, cols (range samples) C0..C1")
    grp.add_argument("--bbox", type=float, nargs=4, metavar=("LON0", "LAT0", "LON1", "LAT1"),
                     help="geographic box in degrees (WGS84); converted to a pixel window")
    ap.add_argument("--detector", default="k", choices=["ca", "os", "k"])
    ap.add_argument("--pfa", type=float, default=1e-6)
    ap.add_argument("--guard", type=int, default=12)
    ap.add_argument("--train", type=int, default=10)
    ap.add_argument("--looks", type=float, default=4.4, help="ENL (IW GRDH ~ 4.4)")
    ap.add_argument("--land-geojson")
    ap.add_argument("--land-buffer-m", type=float, default=300.0)
    ap.add_argument("--min-pixels", type=int, default=3)
    ap.add_argument("--max-length-m", type=float, default=500.0)
    ap.add_argument("--ais")
    ap.add_argument("--ais-preset", choices=["marinecadastre", "dma"])
    ap.add_argument("--gate", type=float, default=500.0)
    ap.add_argument("--out", default="outputs/s1_run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    prod = S1GRDProduct(a.safe, a.pol)
    if a.bbox:
        win = prod.window_from_bbox(*a.bbox)
        print(f"bbox {a.bbox} -> window rows {win.r0}..{win.r1}, cols {win.c0}..{win.c1}")
    else:
        win = Window.from_any(a.window, prod.shape)
    print(f"product {prod.shape}, window {win}, pass {prod.pass_direction}")
    dn = prod.read_dn(win)
    sigma0 = prod.calibrate(dn, win).astype(np.float64)
    nodata = ~np.isfinite(sigma0)

    # ---------------- land mask
    tp = prod.tiepoints()
    lat_g, lon_g = tp.latlon_grid((win.r0, win.r1), (win.c0, win.c1), step=16)
    if a.land_geojson:
        bbox = (lon_g.min(), lat_g.min(), lon_g.max(), lat_g.max())
        land = rasterize_polygons(lat_g, lon_g, load_geojson_polygons(a.land_geojson, bbox))
    else:
        land, thr = landmask_from_backscatter(sigma0)
        print(f"backscatter land mask, Otsu threshold {thr:.1f} dB" if np.isfinite(thr)
              else "backscatter land mask: no land/sea contrast, assuming open sea")
    buf_px = int(round(a.land_buffer_m / prod.range_pixel_spacing))
    sea = ~buffer_mask(land, buf_px) & ~nodata

    # ---------------- CFAR
    kw = dict(pfa=a.pfa, guard=a.guard, train=a.train, looks=a.looks, mask=sea)
    if a.detector != "k":
        kw["backend"] = "cpp" if native_available() else "numpy"
    else:
        kw["shape_radius"] = a.guard + 3 * a.train
    res = run_cfar(a.detector, sigma0, **kw)
    dets = cluster_detections(res.detections, sigma0, res.ratio, min_pixels=a.min_pixels,
                              merge_distance=2,
                              pixel_spacing=(prod.azimuth_pixel_spacing, prod.range_pixel_spacing))
    dets = [d for d in dets if d.length_m <= a.max_length_m]
    print(f"{len(dets)} detections")

    # ---------------- geocoding (rigorous) + check against tie points
    geom = prod.geometry()
    geo_check = {}
    if dets:
        rows = np.array([d.row for d in dets]) + win.r0
        cols = np.array([d.col for d in dets]) + win.c0
        lat, lon, _ = geom.pixel_to_geo(rows, cols, 0.0)
        for d, la, lo in zip(dets, lat, lon):
            d.lat, d.lon = float(la), float(lo)
        tlat, tlon = tp.pixel_to_geo(rows, cols)
        diff = geodesic_distance_approx(lat, lon, tlat, tlon)
        geo_check = dict(rigorous_vs_tiepoint_median_m=float(np.median(diff)),
                         rigorous_vs_tiepoint_max_m=float(np.max(diff)))
        print("geocoding check:", geo_check)

    # ---------------- AIS
    summary = dict(window=vars(win), bbox=a.bbox, detector=a.detector, pfa=a.pfa, n_detections=len(dets),
                   detected_pixel_fraction=res.empirical_pfa(sea)[0], geocoding=geo_check)
    extra = [dict(mmsi="", ais_offset_m=float("nan")) for _ in dets]
    ais_plot = None
    if a.ais:
        mid_line = 0.5 * (win.r0 + win.r1)
        t_img = prod.first_line_time + timedelta(seconds=float(prod.line_time(mid_line)))
        bbox = (lon_g.min() - 0.05, lat_g.min() - 0.05, lon_g.max() + 0.05, lat_g.max() + 0.05)
        tracks = load_ais_csv(a.ais, a.ais_preset, bbox)
        vessels = positions_at(tracks, t_img)
        t_rel = (t_img - prod.ref_time).total_seconds()
        common = dict(t_vessels_s=np.full(len(vessels), t_rel), line_time_s=prod.line_time)
        raw = apply_azimuth_shift(vessels, geom, shift=False, **common)
        cor = apply_azimuth_shift(vessels, geom, shift=True, **common)
        inside = ((cor[2] >= win.r0) & (cor[2] < win.r1) & (cor[3] >= win.c0) & (cor[3] < win.c1))
        idx = np.nonzero(inside)[0]
        vessels = [vessels[i] for i in idx]
        raw = tuple(x[idx] for x in raw)
        cor = tuple(x[idx] for x in cor)
        dl, dn_ = [d.lat for d in dets], [d.lon for d in dets]
        m_raw = match_detections_ais(dl, dn_, raw[0], raw[1], a.gate)
        m_cor = match_detections_ais(dl, dn_, cor[0], cor[1], a.gate)
        for i, j, dist in m_cor.pairs:
            extra[i] = dict(mmsi=vessels[j].mmsi, ais_offset_m=round(dist, 1),
                            ais_length_m=vessels[j].length, ais_sog_kn=vessels[j].sog)
        summary["ais_time"] = t_img.isoformat()
        summary["ais_without_shift_correction"] = m_raw.summary(len(dets), len(vessels))
        summary["ais_with_shift_correction"] = m_cor.summary(len(dets), len(vessels))
        ais_plot = (raw, cor)

    detections_to_csv(dets, os.path.join(a.out, "detections.csv"), extra)
    detections_to_geojson(dets, os.path.join(a.out, "detections.geojson"), extra)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))

    # ---------------- quick-look
    step = max(1, max(sigma0.shape) // 2500)
    fig, ax = plt.subplots(figsize=(12, 12 * sigma0.shape[0] / sigma0.shape[1]))
    ax.imshow(to_db(sigma0[::step, ::step]), cmap="gray", vmin=-25, vmax=0,
              extent=[win.c0, win.c1, win.r1, win.r0])
    ax.contour(np.arange(win.c0, win.c1, step), np.arange(win.r0, win.r1, step),
               land[::step, ::step], levels=[0.5], colors="y", linewidths=0.6)
    for d in dets:
        ax.add_patch(plt.Rectangle((d.c0 + win.c0, d.r0 + win.r0), d.c1 - d.c0, d.r1 - d.r0,
                                   fill=False, ec="cyan", lw=0.8))
    if ais_plot:
        raw, cor = ais_plot
        ax.plot(raw[3], raw[2], "rx", ms=6, label="AIS (time aligned)")
        ax.plot(cor[3], cor[2], "g+", ms=8, label="AIS + azimuth shift")
        ax.legend(loc="lower right")
    ax.set(xlabel="range sample", ylabel="azimuth line", title=f"{a.detector.upper()}-CFAR Pfa={a.pfa:g}")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "quicklook.png"), dpi=110)


if __name__ == "__main__":
    main()
