"""Rigorous range-Doppler geocoding.

A SAR pixel (line, sample) defines an azimuth time t and a slant range R. The ground
point P is the intersection of

    range sphere      |P - S(t)| = R
    Doppler cone      (P - S(t)) . V(t) = lambda * R * f_dc / 2   (zero-Doppler: f_dc = 0)
    ellipsoid         x^2/(a+h)^2 + y^2/(a+h)^2 + z^2/(b+h)^2 = 1

solved by a vectorised 3-D Newton iteration (forward geocoding). The inverse problem
(ground point -> pixel) is a 1-D Newton iteration on the Doppler equation for t.
Sentinel-1 GRD / SLC products are processed to zero-Doppler geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ellipsoid import WGS84_A, WGS84_B, ecef_to_geodetic, geodetic_to_ecef
from .orbit import Orbit

C_LIGHT = 299792458.0


class SlantRangeModel:
    """SLC-like range axis: R = R0 + sample * dR."""

    def __init__(self, r0: float, dr: float):
        self.r0, self.dr = float(r0), float(dr)

    def slant_range(self, sample, t=None):
        return self.r0 + np.asarray(sample, dtype=np.float64) * self.dr

    def sample_from_range(self, r, t=None):
        return (np.asarray(r, dtype=np.float64) - self.r0) / self.dr


@dataclass
class GroundRangeModel:
    """GRD range axis via Sentinel-1 ``coordinateConversion`` polynomials.

    ground range g = sample * pixel_spacing;  R = sum c_i (g - gr0)^i  (srgr)
    and the inverse g = sum d_i (R - sr0)^i (grsr). Coefficient sets are given for a
    number of azimuth times and are linearly interpolated in time.
    """
    times: np.ndarray            # (m,) seconds
    gr0: np.ndarray              # (m,)
    srgr: np.ndarray             # (m, k)
    sr0: np.ndarray              # (m,)
    grsr: np.ndarray             # (m, k)
    pixel_spacing: float

    def _interp(self, t, arr):
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if len(self.times) == 1:
            return np.broadcast_to(arr[0], t.shape + arr.shape[1:])
        i = np.clip(np.searchsorted(self.times, t) - 1, 0, len(self.times) - 2)
        w = ((t - self.times[i]) / (self.times[i + 1] - self.times[i]))
        w = np.clip(w, 0.0, 1.0)
        w = w.reshape(w.shape + (1,) * (arr.ndim - 1))
        return (1 - w) * arr[i] + w * arr[i + 1]

    @staticmethod
    def _polyval(coef, x):
        out = np.zeros_like(x)
        for k in range(coef.shape[-1] - 1, -1, -1):
            out = out * x + coef[..., k]
        return out

    def slant_range(self, sample, t):
        sample, t = np.broadcast_arrays(np.asarray(sample, dtype=np.float64),
                                        np.asarray(t, dtype=np.float64))
        g = sample * self.pixel_spacing
        c = self._interp(t.ravel(), self.srgr).reshape(t.shape + (-1,))
        gr0 = self._interp(t.ravel(), self.gr0).reshape(t.shape)
        return self._polyval(c, g - gr0)

    def sample_from_range(self, r, t):
        r, t = np.broadcast_arrays(np.asarray(r, dtype=np.float64),
                                   np.asarray(t, dtype=np.float64))
        c = self._interp(t.ravel(), self.grsr).reshape(t.shape + (-1,))
        sr0 = self._interp(t.ravel(), self.sr0).reshape(t.shape)
        return self._polyval(c, r - sr0) / self.pixel_spacing


@dataclass
class SARGeometry:
    orbit: Orbit
    t0: float                # azimuth time of line 0 (s, same reference as orbit)
    dt_az: float             # azimuth time interval per line (s)
    range_model: object      # SlantRangeModel | GroundRangeModel
    wavelength: float = C_LIGHT / 5.405e9
    look_side: str = "right"
    fdc: float = 0.0         # Doppler centroid of the processed geometry (0 for S1)
    max_iter: int = 30
    tol: float = 1e-6
    _scratch: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ forward
    def pixel_to_ecef(self, line, sample, h=0.0):
        line, sample, h = np.broadcast_arrays(np.asarray(line, dtype=np.float64),
                                              np.asarray(sample, dtype=np.float64),
                                              np.asarray(h, dtype=np.float64))
        shape = line.shape
        line, sample, h = line.ravel(), sample.ravel(), h.ravel()
        t = self.t0 + line * self.dt_az
        r = self.range_model.slant_range(sample, t)
        s, v, _ = self.orbit.interpolate(t)
        p = self._initial_guess(s, v, r)
        a2 = (WGS84_A + h) ** 2
        b2 = (WGS84_B + h) ** 2
        for _ in range(self.max_iter):
            d = p - s
            f = np.stack([
                np.einsum("ij,ij->i", d, d) - r ** 2,
                np.einsum("ij,ij->i", d, v) - 0.5 * self.wavelength * r * self.fdc,
                (p[:, 0] ** 2 + p[:, 1] ** 2) / a2 + p[:, 2] ** 2 / b2 - 1.0,
            ], axis=-1)
            jac = np.stack([
                2.0 * d,
                v,
                np.stack([2 * p[:, 0] / a2, 2 * p[:, 1] / a2, 2 * p[:, 2] / b2], axis=-1),
            ], axis=1)
            dp = np.linalg.solve(jac, -f[..., None])[..., 0]
            p = p + dp
            if np.max(np.abs(dp)) < self.tol:
                break
        return p.reshape(shape + (3,))

    def pixel_to_geo(self, line, sample, h=0.0):
        """Returns (lat_deg, lon_deg, h)."""
        return ecef_to_geodetic(self.pixel_to_ecef(line, sample, h))

    def _initial_guess(self, s, v, r):
        rs = np.linalg.norm(s, axis=-1, keepdims=True)
        up = s / rs
        vhat = v / np.linalg.norm(v, axis=-1, keepdims=True)
        side = np.cross(vhat, up)
        if self.look_side == "left":
            side = -side
        re = WGS84_A
        height = rs[:, 0] - re
        ground = np.sqrt(np.maximum(r ** 2 - height ** 2, 0.0))
        # small-angle on a sphere of radius re
        ang = ground / re
        return re * (np.cos(ang)[:, None] * up + np.sin(ang)[:, None] * side)

    # ------------------------------------------------------------------ inverse
    def ecef_to_pixel(self, p, t_guess=None):
        p = np.atleast_2d(np.asarray(p, dtype=np.float64))
        n = p.shape[0]
        t = np.full(n, self.orbit.times.mean() if t_guess is None else t_guess, dtype=np.float64)
        for _ in range(self.max_iter):
            s, v, a = self.orbit.interpolate(t)
            d = p - s
            r = np.linalg.norm(d, axis=-1)
            f = np.einsum("ij,ij->i", d, v) - 0.5 * self.wavelength * r * self.fdc
            fp = -np.einsum("ij,ij->i", v, v) + np.einsum("ij,ij->i", d, a)
            dt = -f / fp
            t = t + dt
            if np.max(np.abs(dt)) < 1e-9:
                break
        s, v, _ = self.orbit.interpolate(t)
        d = p - s
        r = np.linalg.norm(d, axis=-1)
        line = (t - self.t0) / self.dt_az
        sample = self.range_model.sample_from_range(r, t)
        side = np.sign(np.einsum("ij,ij->i", d, np.cross(v, s)))  # >0 right-looking
        return line, sample, r, t, side

    def geo_to_pixel(self, lat, lon, h=0.0):
        """Returns (line, sample) floats for geodetic coordinates."""
        p = geodetic_to_ecef(lat, lon, h).reshape(-1, 3)
        line, sample, *_ = self.ecef_to_pixel(p)
        shape = np.shape(np.broadcast_arrays(np.asarray(lat), np.asarray(lon))[0])
        return line.reshape(shape), sample.reshape(shape)

    # ------------------------------------------------------------- helpers
    def satellite_state(self, line):
        t = self.t0 + np.asarray(line, dtype=np.float64) * self.dt_az
        return self.orbit.interpolate(t)

    def azimuth_shift_lines(self, p_ecef, v_target_ecef, line):
        """Azimuth displacement (lines) of a moving target in zero-Doppler SAR imagery.

        A target with line-of-sight velocity v_r (positive = moving away) is focused at
        the zero-Doppler time shifted by  dt = -R v_r / V_eff^2  (Raney, 1971), with
        V_eff^2 ~ |V_sat| |V_ground|. Returns dt / dt_az.
        """
        p = np.atleast_2d(p_ecef)
        vt = np.atleast_2d(v_target_ecef)
        s, v, _ = self.satellite_state(line)
        d = p - s
        r = np.linalg.norm(d, axis=-1)
        u = d / r[:, None]
        v_r = np.einsum("ij,ij->i", u, vt)
        vs = np.linalg.norm(v, axis=-1)
        vg = vs * np.linalg.norm(p, axis=-1) / np.linalg.norm(s, axis=-1)
        dt = -r * v_r / (vs * vg)
        return dt / self.dt_az, v_r
