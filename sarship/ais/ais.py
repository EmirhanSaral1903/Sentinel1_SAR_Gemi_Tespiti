"""AIS loading, interpolation to the SAR acquisition time and SAR <-> AIS association.

CSV input: one row per AIS position report. Column names are configurable; defaults
match MarineCadastre (US) and are auto-detected for the Danish Maritime Authority format:

    MarineCadastre : MMSI, BaseDateTime, LAT, LON, SOG, COG, Length, Width
    DMA (Denmark)  : MMSI, # Timestamp, Latitude, Longitude, SOG, COG, Length, Width

Position at the image time is obtained by linear interpolation between the bracketing
reports of each vessel (in a local metric frame); if the image time is outside the track,
dead reckoning from the closest report (SOG/COG) is used up to ``max_extrapolation_s``.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..geocoding.ellipsoid import enu_basis, geodetic_to_ecef, local_metric_offsets

KNOT = 0.514444

PRESETS = {
    "marinecadastre": dict(mmsi="MMSI", time="BaseDateTime", lat="LAT", lon="LON", sog="SOG",
                           cog="COG", length="Length", width="Width", time_format=None),
    "dma": dict(mmsi="MMSI", time="# Timestamp", lat="Latitude", lon="Longitude", sog="SOG",
                cog="COG", length="Length", width="Width", time_format="%d/%m/%Y %H:%M:%S"),
}


@dataclass
class AISVessel:
    mmsi: str
    lat: float
    lon: float
    sog: float        # knots
    cog: float        # degrees from north
    length: float
    width: float
    dt_nearest: float  # seconds between image time and the nearest real report
    method: str        # "interp" | "dead-reckoning"


def _parse_time(s, fmt):
    s = s.strip()
    if fmt:
        return datetime.strptime(s, fmt)
    return datetime.fromisoformat(s.replace("Z", "").replace("T", " "))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_ais_csv(path, preset=None, bbox=None, **cols):
    """Return dict mmsi -> structured arrays sorted by time (t as POSIX seconds)."""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        header = rd.fieldnames or []
        if preset is None:
            preset = "dma" if "# Timestamp" in header else "marinecadastre"
        c = dict(PRESETS[preset])
        c.update(cols)
        tracks = {}
        for row in rd:
            lat, lon = _f(row.get(c["lat"])), _f(row.get(c["lon"]))
            if not (np.isfinite(lat) and np.isfinite(lon)):
                continue
            if bbox and not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
                continue
            t = _parse_time(row[c["time"]], c["time_format"]).timestamp()
            tracks.setdefault(row[c["mmsi"]], []).append(
                (t, lat, lon, _f(row.get(c["sog"])), _f(row.get(c["cog"])),
                 _f(row.get(c["length"])), _f(row.get(c["width"]))))
    out = {}
    dt = np.dtype([("t", "f8"), ("lat", "f8"), ("lon", "f8"), ("sog", "f8"), ("cog", "f8"),
                   ("length", "f8"), ("width", "f8")])
    for k, v in tracks.items():
        a = np.array(v, dtype=dt)
        a.sort(order="t")
        out[k] = a
    return out


def dead_reckon(lat, lon, sog_kn, cog_deg, dt_s):
    e, n = np.sin(np.radians(cog_deg)) * sog_kn * KNOT * dt_s, np.cos(np.radians(cog_deg)) * sog_kn * KNOT * dt_s
    eb, nb, _ = enu_basis(lat, lon)
    from ..geocoding.ellipsoid import ecef_to_geodetic
    p = geodetic_to_ecef(lat, lon) + e * eb + n * nb
    la, lo, _ = ecef_to_geodetic(p)
    return float(la), float(lo)


def positions_at(tracks, t_img: datetime, max_gap_s=900.0, max_extrapolation_s=600.0):
    """Interpolate every track to the image time. Returns list of AISVessel."""
    t0 = t_img.timestamp()
    out = []
    for mmsi, a in tracks.items():
        t = a["t"]
        j = np.searchsorted(t, t0)
        L = np.nanmax(a["length"]) if np.isfinite(a["length"]).any() else np.nan
        W = np.nanmax(a["width"]) if np.isfinite(a["width"]).any() else np.nan
        if 0 < j < len(t) and t[j] - t[j - 1] <= max_gap_s:
            i0, i1 = j - 1, j
            w = (t0 - t[i0]) / max(t[i1] - t[i0], 1e-9)
            e1, n1 = local_metric_offsets(a["lat"][i1], a["lon"][i1], a["lat"][i0], a["lon"][i0])
            eb, nb, _ = enu_basis(a["lat"][i0], a["lon"][i0])
            from ..geocoding.ellipsoid import ecef_to_geodetic
            p = geodetic_to_ecef(a["lat"][i0], a["lon"][i0]) + w * (e1 * eb + n1 * nb)
            la, lo, _ = ecef_to_geodetic(p)
            sog = (1 - w) * a["sog"][i0] + w * a["sog"][i1]
            # course: take the displacement direction if the vessel moved, else the reported COG
            cog = np.degrees(np.arctan2(e1, n1)) % 360 if np.hypot(e1, n1) > 20 else a["cog"][i0]
            out.append(AISVessel(mmsi, float(la), float(lo), float(sog), float(cog), L, W,
                                 float(min(t0 - t[i0], t[i1] - t0)), "interp"))
        else:
            k = int(np.argmin(np.abs(t - t0)))
            dt = t0 - t[k]
            if abs(dt) > max_extrapolation_s:
                continue
            sog, cog = a["sog"][k], a["cog"][k]
            if np.isfinite(sog) and np.isfinite(cog) and sog < 102.3 and cog < 360:
                la, lo = dead_reckon(a["lat"][k], a["lon"][k], sog, cog, dt)
            else:
                la, lo = a["lat"][k], a["lon"][k]
            out.append(AISVessel(mmsi, la, lo, float(sog), float(cog), L, W, float(abs(dt)),
                                 "dead-reckoning"))
    return out


def velocity_ecef(lat, lon, sog_kn, cog_deg):
    e, n, _ = enu_basis(lat, lon)
    v = np.asarray(sog_kn, dtype=float)[..., None] * KNOT
    c = np.radians(np.asarray(cog_deg, dtype=float))[..., None]
    return v * np.sin(c) * e + v * np.cos(c) * n


def apply_azimuth_shift(vessels, geometry, height=0.0, t_vessels_s=None, line_time_s=None,
                        shift=True):
    """Predict where each AIS vessel *appears* in the zero-Doppler image.

    1. (optional) move each vessel along SOG/COG from the time its position refers to
       (``t_vessels_s``) to the zero-Doppler time of its own image line
       (``line_time_s(line)`` -> seconds on the same clock), iterating twice;
    2. (optional, ``shift``) apply the moving-target azimuth displacement
       dt = -R v_r / (V_s V_g).
    Returns arrays (lat_app, lon_app, line, sample, shift_lines, v_r)."""
    if not vessels:
        z = np.zeros(0)
        return z, z, z, z, z, z
    lat = np.array([v.lat for v in vessels])
    lon = np.array([v.lon for v in vessels])
    sog = np.nan_to_num(np.array([v.sog for v in vessels]))
    cog = np.nan_to_num(np.array([v.cog for v in vessels]))
    sog = np.where(sog > 102.2, 0.0, sog)  # 102.3 = not available
    line, sample = geometry.geo_to_pixel(lat, lon, height)
    if t_vessels_s is not None and line_time_s is not None:
        lat0, lon0 = lat.copy(), lon.copy()
        for _ in range(2):
            dt = line_time_s(line) - np.asarray(t_vessels_s, dtype=float)
            moved = [dead_reckon(a, b, s, c, d) for a, b, s, c, d in zip(lat0, lon0, sog, cog, dt)]
            lat = np.array([m[0] for m in moved])
            lon = np.array([m[1] for m in moved])
            line, sample = geometry.geo_to_pixel(lat, lon, height)
    if not shift:
        return lat, lon, line, sample, np.zeros_like(line), np.zeros_like(line)
    p = geodetic_to_ecef(lat, lon, height)
    vt = velocity_ecef(lat, lon, sog, cog)
    dl, v_r = geometry.azimuth_shift_lines(p, vt, line)
    la, lo, _ = geometry.pixel_to_geo(line + dl, sample, height)
    return la, lo, line + dl, sample, dl, v_r


@dataclass
class MatchResult:
    pairs: list            # (det_idx, ais_idx, distance_m)
    unmatched_det: list
    unmatched_ais: list

    def summary(self, n_det, n_ais):
        d = np.array([p[2] for p in self.pairs]) if self.pairs else np.zeros(0)
        return dict(n_detections=n_det, n_ais=n_ais, matched=len(self.pairs),
                    det_without_ais=len(self.unmatched_det), ais_without_det=len(self.unmatched_ais),
                    ais_detection_rate=len(self.pairs) / n_ais if n_ais else float("nan"),
                    median_offset_m=float(np.median(d)) if d.size else float("nan"),
                    rmse_offset_m=float(np.sqrt(np.mean(d ** 2))) if d.size else float("nan"))


def match_detections_ais(det_lat, det_lon, ais_lat, ais_lon, gate_m=500.0):
    """Globally optimal one-to-one association (Hungarian) with a distance gate."""
    det_lat, det_lon = np.asarray(det_lat), np.asarray(det_lon)
    ais_lat, ais_lon = np.asarray(ais_lat), np.asarray(ais_lon)
    nd, na = len(det_lat), len(ais_lat)
    if nd == 0 or na == 0:
        return MatchResult([], list(range(nd)), list(range(na)))
    pd = geodetic_to_ecef(det_lat, det_lon)
    pa = geodetic_to_ecef(ais_lat, ais_lon)
    dist = np.linalg.norm(pd[:, None, :] - pa[None, :, :], axis=-1)
    big = 1e9
    cost = np.where(dist <= gate_m, dist, big)
    ri, ci = linear_sum_assignment(cost)
    pairs = [(int(i), int(j), float(dist[i, j])) for i, j in zip(ri, ci) if dist[i, j] <= gate_m]
    md = {p[0] for p in pairs}
    ma = {p[1] for p in pairs}
    return MatchResult(pairs, [i for i in range(nd) if i not in md], [j for j in range(na) if j not in ma])
