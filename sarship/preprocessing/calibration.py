"""Radiometric calibration of Sentinel-1 GRD digital numbers.

    sigma0 = (DN^2 - eta) / A_sigma^2

with A_sigma the calibration LUT (``sigmaNought``) and eta the thermal noise LUT, both
interpolated to every pixel (ESA, "Sentinel-1 Level 1 Detected Products: Radiometric
Calibration", and the S1 thermal noise removal note).
"""
from __future__ import annotations

import numpy as np


def radiometric_calibration(dn, a_lut, noise_lut=None, floor: float = 1e-6, clip_negative=True):
    dn = np.asarray(dn, dtype=np.float64)
    power = dn * dn
    if noise_lut is not None:
        power = power - noise_lut
    out = power / (np.asarray(a_lut, dtype=np.float64) ** 2)
    if clip_negative:
        out = np.maximum(out, floor)
    out[dn == 0] = np.nan  # no-data border of GRD products
    return out.astype(np.float32)


def sigma0_to_gamma0(sigma0, incidence_deg):
    """Terrain-flattening-free conversion sigma0 -> gamma0 on the ellipsoid."""
    return sigma0 / np.cos(np.radians(incidence_deg))
