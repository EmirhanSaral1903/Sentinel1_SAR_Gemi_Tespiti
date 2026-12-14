"""Fast approximate geocoding from the annotation geolocation grid (tie points).

Used for cheap per-pixel lat/lon (e.g. land-mask rasterisation) and as an independent
check of the rigorous range-Doppler solution.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator


class TiePointGrid:
    def __init__(self, lines, pixels, lat, lon, height=None):
        lines = np.asarray(lines, dtype=np.float64)
        pixels = np.asarray(pixels, dtype=np.float64)
        ul, up = np.unique(lines), np.unique(pixels)
        grid_lat = np.full((ul.size, up.size), np.nan)
        grid_lon = np.full_like(grid_lat, np.nan)
        il = np.searchsorted(ul, lines)
        ip = np.searchsorted(up, pixels)
        grid_lat[il, ip] = lat
        grid_lon[il, ip] = lon
        if np.isnan(grid_lat).any():
            raise ValueError("geolocation grid is not regular")
        self.lines, self.pixels = ul, up
        kw = dict(method="linear", bounds_error=False, fill_value=None)
        self._lat = RegularGridInterpolator((ul, up), grid_lat, **kw)
        self._lon = RegularGridInterpolator((ul, up), grid_lon, **kw)
        # inverse: fit a 2-D cubic polynomial lat/lon -> line/pixel
        x = np.column_stack([np.asarray(lat), np.asarray(lon)])
        self._lat0, self._lon0 = x.mean(axis=0)
        a = self._design(x[:, 0], x[:, 1])
        self._inv_line, *_ = np.linalg.lstsq(a, lines, rcond=None)
        self._inv_pix, *_ = np.linalg.lstsq(a, pixels, rcond=None)

    def _design(self, lat, lon):
        u = np.asarray(lat) - self._lat0
        v = np.asarray(lon) - self._lon0
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v,
                         u ** 3, u * u * v, u * v * v, v ** 3], axis=-1)

    def pixel_to_geo(self, line, sample):
        pts = np.stack(np.broadcast_arrays(np.asarray(line, float), np.asarray(sample, float)), -1)
        return self._lat(pts), self._lon(pts)

    def geo_to_pixel(self, lat, lon):
        a = self._design(lat, lon)
        return a @ self._inv_line, a @ self._inv_pix

    def latlon_grid(self, rows, cols, step=16):
        """Lat/lon for a window (row/col ranges), computed on a coarse grid then upsampled."""
        r = np.arange(rows[0], rows[1], step, dtype=float)
        c = np.arange(cols[0], cols[1], step, dtype=float)
        rr, cc = np.meshgrid(np.append(r, rows[1] - 1), np.append(c, cols[1] - 1), indexing="ij")
        la, lo = self.pixel_to_geo(rr, cc)
        fr = np.arange(rows[0], rows[1], dtype=float)
        fc = np.arange(cols[0], cols[1], dtype=float)
        kw = dict(method="linear", bounds_error=False, fill_value=None)
        f_la = RegularGridInterpolator((rr[:, 0], cc[0]), la, **kw)
        f_lo = RegularGridInterpolator((rr[:, 0], cc[0]), lo, **kw)
        R, Cc = np.meshgrid(fr, fc, indexing="ij")
        pts = np.stack([R, Cc], -1)
        return f_la(pts), f_lo(pts)
