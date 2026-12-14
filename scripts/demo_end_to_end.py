"""End-to-end demo without downloads: synthetic GRD scene + orbit + AIS.

1. Sentinel-1-like orbit and GRD geometry (10 m pixels, srgr/grsr polynomials).
2. Sea scene (K clutter, ENL 4.4), land, ships. Moving ships are rendered where a
   zero-Doppler SAR would put them, i.e. displaced in azimuth by -R v_r / (V_s V_g).
3. AIS tracks (10 s reports, 5 m GPS noise) written to CSV in MarineCadastre format;
   ~20 % of ships are "dark" (no AIS).
4. Pipeline: Refined Lee (display) -> land mask -> K-CFAR -> clustering -> rigorous
   range-Doppler geocoding -> AIS interpolation to line time -> azimuth-shift correction
   -> Hungarian association. Matching is reported with and without the shift correction.

    python scripts/demo_end_to_end.py --out outputs/demo
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sarship.ais import (apply_azimuth_shift, load_ais_csv, match_detections_ais,  # noqa: E402
                         positions_at, velocity_ecef)
from sarship.cfar import k_cfar  # noqa: E402
from sarship.detection import cluster_detections, detections_to_csv, detections_to_geojson  # noqa: E402
from sarship.geocoding import geodetic_to_ecef, local_metric_offsets  # noqa: E402
from sarship.preprocessing import buffer_mask, refined_lee  # noqa: E402
from sarship.simulation import make_scene  # noqa: E402
from sarship.simulation.orbit_sim import make_grd_geometry  # noqa: E402
from sarship.utils import to_db  # noqa: E402

REF = datetime(2024, 6, 1, 5, 30, 0)  # orbit time origin (t = 0 s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--ships", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--pfa", type=float, default=1e-6)
    ap.add_argument("--gate", type=float, default=300.0)
    ap.add_argument("--out", default="outputs/demo")
    ap.add_argument("--write-safe", action="store_true",
                    help="also write the scene as a mini Sentinel-1 SAFE (for run_s1_pipeline.py)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    N = a.size

    geom = make_grd_geometry(n_samples=N, n_lines=N, pixel_spacing=10.0, dt_az=1.5e-3, t0=-0.75)
    line_time = lambda line: geom.t0 + np.asarray(line, float) * geom.dt_az  # noqa: E731
    t_img = REF + timedelta(seconds=float(line_time(N / 2)))

    scene = make_scene((N, N), n_ships=a.ships, nu=3.0, looks=4.4, length_range=(8, 28),
                       scr_db_range=(8, 18), rng=rng)

    # ---- ground truth: true ship positions/velocities consistent with displaced rendering
    truth = []
    for s in scene.ships:
        th = np.radians(s.heading_deg) + (np.pi if rng.random() < 0.5 else 0.0)
        la0, lo0, _ = geom.pixel_to_geo(s.row, s.col)
        la1, lo1, _ = geom.pixel_to_geo(s.row + np.sin(th), s.col + np.cos(th))
        e, n = local_metric_offsets(la1, lo1, la0, lo0)
        cog = float(np.degrees(np.arctan2(e, n)) % 360)
        sog = float(rng.uniform(0, 22))
        true_line = s.row
        for _ in range(3):
            la, lo, _ = geom.pixel_to_geo(true_line, s.col)
            v = velocity_ecef(la, lo, sog, cog)
            dl, vr = geom.azimuth_shift_lines(geodetic_to_ecef(la, lo), v, true_line)
            true_line = s.row - dl[0]
        la, lo, _ = geom.pixel_to_geo(true_line, s.col)
        truth.append(dict(mmsi=str(219000000 + len(truth)), lat=float(la), lon=float(lo), sog=sog,
                          cog=cog, t=float(line_time(true_line)), length=s.length * 10.0,
                          width=s.width * 10.0, v_r=float(vr[0]), shift_m=float(dl[0] * 10.26),
                          has_ais=bool(rng.random() > 0.2)))

    # ---- AIS CSV (MarineCadastre columns)
    ais_csv = os.path.join(a.out, "ais_synthetic.csv")
    with open(ais_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Length", "Width"])
        for tr in truth:
            if not tr["has_ais"]:
                continue
            t_abs0 = REF + timedelta(seconds=tr["t"])
            base = t_abs0.replace(microsecond=0) - timedelta(seconds=int(rng.integers(30, 90)))
            for k in range(14):
                tk = base + timedelta(seconds=10 * k + int(rng.integers(0, 3)))
                dt = (tk - t_abs0).total_seconds()
                from sarship.ais import dead_reckon
                la, lo = dead_reckon(tr["lat"], tr["lon"], tr["sog"], tr["cog"], dt)
                la += rng.normal(0, 5) / 111_320.0
                lo += rng.normal(0, 5) / (111_320.0 * np.cos(np.radians(la)))
                wr.writerow([tr["mmsi"], tk.isoformat(), f"{la:.7f}", f"{lo:.7f}",
                             f"{tr['sog']:.1f}", f"{tr['cog']:.1f}", round(tr["length"]), round(tr["width"])])

    if a.write_safe:
        from sarship.simulation.fake_safe import write_fake_safe
        safe = write_fake_safe(a.out, scene.intensity, geom, REF, rng=rng)
        print("wrote", safe)

    # ---- detection chain
    sea = ~buffer_mask(scene.land, 10)
    res = k_cfar(scene.intensity, pfa=a.pfa, guard=8, train=10, looks=4.4, mask=sea, shape_radius=40)
    dets = cluster_detections(res.detections, scene.intensity, res.ratio, min_pixels=3,
                              merge_distance=2, pixel_spacing=(10.26, 10.0))
    if dets:
        lat, lon, _ = geom.pixel_to_geo([d.row for d in dets], [d.col for d in dets])
        for d, la, lo in zip(dets, lat, lon):
            d.lat, d.lon = float(la), float(lo)

    # ---- AIS association
    tracks = load_ais_csv(ais_csv)
    vessels = positions_at(tracks, t_img)
    t_v = (t_img - REF).total_seconds()
    raw = apply_azimuth_shift(vessels, geom, t_vessels_s=np.full(len(vessels), t_v),
                              line_time_s=line_time, shift=False)
    cor = apply_azimuth_shift(vessels, geom, t_vessels_s=np.full(len(vessels), t_v),
                              line_time_s=line_time, shift=True)
    dlat = [d.lat for d in dets]
    dlon = [d.lon for d in dets]
    m_raw = match_detections_ais(dlat, dlon, raw[0], raw[1], a.gate)
    m_cor = match_detections_ais(dlat, dlon, cor[0], cor[1], a.gate)
    s_raw = m_raw.summary(len(dets), len(vessels))
    s_cor = m_cor.summary(len(dets), len(vessels))

    extra = [dict(mmsi="", ais_offset_m=float("nan")) for _ in dets]
    for i, j, dist in m_cor.pairs:
        extra[i] = dict(mmsi=vessels[j].mmsi, ais_offset_m=round(dist, 1))
    detections_to_csv(dets, os.path.join(a.out, "detections.csv"), extra)
    detections_to_geojson(dets, os.path.join(a.out, "detections.geojson"), extra)

    summary = dict(
        n_true_ships=len(truth), n_with_ais=sum(t["has_ais"] for t in truth),
        n_detections=len(dets),
        cfar_detected_true_ships=int(sum(any(d.r0 - 3 <= s.row <= d.r1 + 3 and d.c0 - 3 <= s.col <= d.c1 + 3
                                             for d in dets) for s in scene.ships)),
        max_abs_azimuth_shift_m=float(max(abs(t["shift_m"]) for t in truth)),
        matching_without_shift_correction=s_raw, matching_with_shift_correction=s_cor)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # ---- figure
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))
    axes[0].imshow(to_db(scene.intensity), cmap="gray", vmin=-25, vmax=0)
    axes[0].set_title("sigma0 [dB] (raw)")
    axes[1].imshow(to_db(refined_lee(scene.intensity, 4.4)), cmap="gray", vmin=-25, vmax=0)
    axes[1].contour(scene.land, levels=[0.5], colors="y", linewidths=0.8)
    axes[1].set_title("Refined Lee + detections + AIS")
    for d in dets:
        axes[1].add_patch(plt.Rectangle((d.c0 - 0.5, d.r0 - 0.5), d.c1 - d.c0, d.r1 - d.r0,
                                        fill=False, ec="cyan", lw=1))
    axes[1].plot(raw[3], raw[2], "rx", ms=8, label="AIS (time-aligned, no shift)")
    axes[1].plot(cor[3], cor[2], "g+", ms=10, mew=2, label="AIS + azimuth-shift correction")
    for k in range(len(vessels)):
        axes[1].plot([raw[3][k], cor[3][k]], [raw[2][k], cor[2][k]], "y-", lw=0.7)
    axes[1].set_xlim(0, N)
    axes[1].set_ylim(N, 0)
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].set_xlabel("range sample")
    axes[1].set_ylabel("azimuth line")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "end_to_end.png"), dpi=120)


if __name__ == "__main__":
    main()
