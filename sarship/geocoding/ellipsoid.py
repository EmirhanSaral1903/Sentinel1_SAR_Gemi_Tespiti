"""WGS84 ellipsoid: geodetic <-> ECEF conversions and local ENU frames."""
from __future__ import annotations

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
OMEGA_EARTH = 7.2921151467e-5  # rad/s


def geodetic_to_ecef(lat_deg, lon_deg, h=0.0):
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    h = np.asarray(h, dtype=np.float64)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def ecef_to_geodetic(xyz):
    """ECEF -> (lat_deg, lon_deg, h). Bowring initial value + 3 fixed-point iterations (sub-mm)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    ep2 = (WGS84_A ** 2 - WGS84_B ** 2) / WGS84_B ** 2
    theta = np.arctan2(z * WGS84_A, p * WGS84_B)
    lat = np.arctan2(z + ep2 * WGS84_B * np.sin(theta) ** 3,
                     p - WGS84_E2 * WGS84_A * np.cos(theta) ** 3)
    for _ in range(3):
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def enu_basis(lat_deg, lon_deg):
    """Unit vectors (east, north, up) in ECEF at the given geodetic position. Shapes (..., 3)."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    e = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    n = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    u = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    return e, n, u


def local_metric_offsets(lat_deg, lon_deg, lat0_deg, lon0_deg):
    """East/north offsets in metres of points from a reference, via the local ENU frame."""
    p = geodetic_to_ecef(lat_deg, lon_deg, 0.0)
    p0 = geodetic_to_ecef(lat0_deg, lon0_deg, 0.0)
    e, n, _ = enu_basis(lat0_deg, lon0_deg)
    d = p - p0
    return np.sum(d * e, axis=-1), np.sum(d * n, axis=-1)


def geodesic_distance_approx(lat1, lon1, lat2, lon2):
    """Chord distance on the ellipsoid surface (accurate to mm at the < 50 km scales used here)."""
    return np.linalg.norm(geodetic_to_ecef(lat1, lon1) - geodetic_to_ecef(lat2, lon2), axis=-1)
