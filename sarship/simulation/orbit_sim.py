"""Synthetic Sentinel-1-like orbit and image geometry (for tests and demos without data).

Circular sun-synchronous orbit (693 km, i = 98.18 deg) propagated analytically in an
inertial frame and rotated to ECEF (Earth rotation), sampled every 10 s like the S1
annotation state vectors. ``make_grd_geometry`` builds a GRD-like geometry whose
srgr/grsr polynomials are fitted to the true ellipsoidal ground range, i.e. exactly what
the S1 annotation provides.
"""
from __future__ import annotations

import numpy as np

from ..geocoding import GroundRangeModel, Orbit, SARGeometry, SlantRangeModel
from ..geocoding.ellipsoid import OMEGA_EARTH, WGS84_A

GM = 3.986004418e14


def circular_orbit(t, altitude=693e3, incl_deg=98.18, raan_deg=0.0, arg_lat0_deg=0.0):
    """ECEF position/velocity at times t (s) for a circular orbit."""
    t = np.asarray(t, dtype=np.float64)
    r = WGS84_A + altitude
    n = np.sqrt(GM / r ** 3)
    u = np.radians(arg_lat0_deg) + n * t
    i = np.radians(incl_deg)
    O = np.radians(raan_deg)
    # inertial
    x_orb = np.stack([np.cos(u), np.sin(u), np.zeros_like(u)], -1) * r
    v_orb = np.stack([-np.sin(u), np.cos(u), np.zeros_like(u)], -1) * r * n
    R = np.array([[np.cos(O), -np.sin(O) * np.cos(i), np.sin(O) * np.sin(i)],
                  [np.sin(O), np.cos(O) * np.cos(i), -np.cos(O) * np.sin(i)],
                  [0, np.sin(i), np.cos(i)]])
    p_i = x_orb @ R.T
    v_i = v_orb @ R.T
    th = OMEGA_EARTH * t
    c, s = np.cos(th), np.sin(th)
    p = np.stack([c * p_i[:, 0] + s * p_i[:, 1], -s * p_i[:, 0] + c * p_i[:, 1], p_i[:, 2]], -1)
    v = np.stack([c * v_i[:, 0] + s * v_i[:, 1], -s * v_i[:, 0] + c * v_i[:, 1], v_i[:, 2]], -1)
    w = np.array([0.0, 0.0, OMEGA_EARTH])
    v = v - np.cross(w, p)
    return p, v


def synthetic_orbit(t_start=-100.0, t_stop=100.0, step=10.0, **kw):
    t = np.arange(t_start, t_stop + step / 2, step)
    p, v = circular_orbit(t, **kw)
    return Orbit(t, p, v)


def make_slc_geometry(near_range=850e3, dr=2.33, dt_az=2.0e-3, **orbit_kw):
    orb = synthetic_orbit(**orbit_kw)
    return SARGeometry(orbit=orb, t0=-1.0, dt_az=dt_az, range_model=SlantRangeModel(near_range, dr))


def make_grd_geometry(near_range=800e3, n_samples=2000, pixel_spacing=10.0, dt_az=1.5e-3,
                      t0=-1.0, n_lines=2000, degree=5, **orbit_kw):
    """GRD geometry: ground range measured along the ellipsoid from the first pixel."""
    orb = synthetic_orbit(**orbit_kw)
    slc = SARGeometry(orbit=orb, t0=t0, dt_az=dt_az, range_model=SlantRangeModel(near_range, 1.0))
    times, srgr, grsr, sr0s, gr0s = [], [], [], [], []
    swath_slant = 1.2 * n_samples * pixel_spacing * 0.75  # generous
    for line in np.linspace(0, n_lines, 4):
        samples = np.linspace(0, swath_slant, 400)
        p = slc.pixel_to_ecef(np.full_like(samples, line), samples)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        g = np.concatenate([[0.0], np.cumsum(seg)])
        r = near_range + samples
        srgr.append(np.polynomial.polynomial.polyfit(g, r, degree))
        grsr.append(np.polynomial.polynomial.polyfit(r - near_range, g, degree))
        times.append(t0 + line * dt_az)
        sr0s.append(near_range)
        gr0s.append(0.0)
    rm = GroundRangeModel(np.array(times), np.array(gr0s), np.array(srgr), np.array(sr0s),
                          np.array(grsr), pixel_spacing)
    return SARGeometry(orbit=orb, t0=t0, dt_az=dt_az, range_model=rm)
