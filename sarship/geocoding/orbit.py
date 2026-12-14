"""Orbit state-vector interpolation.

Sentinel-1 annotations carry ECEF state vectors every 10 s. Between samples we use a
local Hermite-type fit: for each query time the ``n_local`` nearest state vectors are
used to fit a polynomial to positions *and* velocities simultaneously (velocity rows are
the derivative of the position polynomial). This reproduces a Keplerian orbit to the
millimetre level.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Orbit:
    times: np.ndarray      # (n,) seconds relative to the product reference time
    positions: np.ndarray  # (n, 3) ECEF metres
    velocities: np.ndarray  # (n, 3) ECEF m/s
    n_local: int = 8
    degree: int = 7

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=np.float64)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.velocities = np.asarray(self.velocities, dtype=np.float64)
        order = np.argsort(self.times)
        self.times, self.positions, self.velocities = (
            self.times[order], self.positions[order], self.velocities[order])
        if len(self.times) < 2:
            raise ValueError("need at least two state vectors")
        self.n_local = min(self.n_local, len(self.times))

    def _coeffs(self, lo: int):
        sl = slice(lo, lo + self.n_local)
        tt = self.times[sl]
        tc = tt.mean()
        scale = max(np.ptp(tt), 1.0)
        s = (tt - tc) / scale
        deg = min(self.degree, 2 * self.n_local - 1)
        powers = np.arange(deg + 1)
        a_pos = s[:, None] ** powers
        a_vel = np.zeros_like(a_pos)
        a_vel[:, 1:] = powers[1:] * s[:, None] ** (powers[1:] - 1) / scale
        a = np.vstack([a_pos, a_vel])
        b = np.vstack([self.positions[sl], self.velocities[sl]])
        coef, *_ = np.linalg.lstsq(a, b, rcond=None)
        return coef, tc, scale, powers

    def interpolate(self, t):
        """Return (position, velocity, acceleration) at time(s) t (seconds)."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        pos = np.empty(t.shape + (3,))
        vel = np.empty_like(pos)
        acc = np.empty_like(pos)
        # group queries by their local window to avoid refitting for every sample
        idx = np.clip(np.searchsorted(self.times, t) - self.n_local // 2,
                      0, len(self.times) - self.n_local)
        for lo in np.unique(idx):
            m = idx == lo
            coef, tc, scale, powers = self._coeffs(int(lo))
            s = (t[m] - tc) / scale
            p0 = s[:, None] ** powers
            p1 = np.zeros_like(p0)
            p1[:, 1:] = powers[1:] * s[:, None] ** (powers[1:] - 1) / scale
            p2 = np.zeros_like(p0)
            p2[:, 2:] = powers[2:] * (powers[2:] - 1) * s[:, None] ** (powers[2:] - 2) / scale ** 2
            pos[m], vel[m], acc[m] = p0 @ coef, p1 @ coef, p2 @ coef
        return pos, vel, acc
