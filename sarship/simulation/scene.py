"""Synthetic SAR sea scenes with ground truth.

Sea clutter: compound K model  I = mu * x * n
    x ~ Gamma(nu, 1/nu)  texture (optionally spatially correlated, exact Gamma marginal via
                         a Gaussian copula),
    n ~ Gamma(L, 1/L)    speckle (independent per pixel).
Ships: oriented rectangles built from a few dominant point scatterers plus distributed
hull returns, each with its own speckle; signal-to-clutter ratio drawn per ship.
Land: a smooth random blob attached to one border, bright and textured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy import special, stats


@dataclass
class Ship:
    row: float
    col: float
    length: float      # pixels
    width: float       # pixels
    heading_deg: float
    scr_db: float
    box: tuple = field(default=(0, 0, 0, 0))  # (r0, c0, r1, c1) inclusive-exclusive


@dataclass
class Scene:
    intensity: np.ndarray
    land: np.ndarray
    ship_mask: np.ndarray
    ships: list
    clutter_mean: float
    nu: float
    looks: float

    @property
    def boxes(self):
        return np.array([s.box for s in self.ships], dtype=float).reshape(-1, 4)


def gamma_texture(shape, nu, corr_px=0.0, rng=None):
    rng = np.random.default_rng(rng)
    if corr_px <= 0:
        return rng.gamma(nu, 1.0 / nu, shape)
    g = ndi.gaussian_filter(rng.standard_normal(shape), corr_px)
    g /= g.std()
    u = np.clip(special.ndtr(g), 1e-12, 1 - 1e-12)
    return stats.gamma.ppf(u, nu, scale=1.0 / nu)


def k_clutter(shape, mean=1.0, nu=2.0, looks=1.0, corr_px=0.0, rng=None):
    rng = np.random.default_rng(rng)
    x = gamma_texture(shape, nu, corr_px, rng) if np.isfinite(nu) else np.ones(shape)
    n = rng.gamma(looks, 1.0 / looks, shape)
    return mean * x * n


def gamma_clutter(shape, mean=1.0, looks=1.0, rng=None):
    rng = np.random.default_rng(rng)
    return mean * rng.gamma(looks, 1.0 / looks, shape)


def _land_blob(shape, rng, frac=0.18):
    h, w = shape
    side = rng.integers(4)
    g = ndi.gaussian_filter(rng.standard_normal(shape), min(h, w) / 12)
    g = (g - g.mean()) / g.std()
    rr, cc = np.mgrid[0:h, 0:w]
    dist = [rr / h, (h - 1 - rr) / h, cc / w, (w - 1 - cc) / w][side]
    field_ = -dist * 6.0 + 0.8 * g
    thr = np.quantile(field_, 1 - frac)
    land = field_ > thr
    lab, n = ndi.label(land)
    if n > 1:
        sizes = ndi.sum(land, lab, range(1, n + 1))
        land = lab == (1 + int(np.argmax(sizes)))
    return ndi.binary_fill_holes(land)


def _render_ship(shape, ship, looks, rng):
    """Return (intensity_contribution, footprint_mask) for one ship (mean SCR relative to 1)."""
    h, w = shape
    ln, wd = ship.length, ship.width
    th = np.radians(ship.heading_deg)
    half = 0.5 * np.hypot(ln, wd) + 3
    r0, r1 = int(max(0, np.floor(ship.row - half))), int(min(h, np.ceil(ship.row + half) + 1))
    c0, c1 = int(max(0, np.floor(ship.col - half))), int(min(w, np.ceil(ship.col + half) + 1))
    rr, cc = np.mgrid[r0:r1, c0:c1]
    dy, dx = rr - ship.row, cc - ship.col
    along = dx * np.cos(th) + dy * np.sin(th)
    across = -dx * np.sin(th) + dy * np.cos(th)
    foot = (np.abs(along) <= ln / 2) & (np.abs(across) <= wd / 2)
    if not foot.any():
        foot[np.argmin(np.abs(dy) + np.abs(dx)) // foot.shape[1],
             np.argmin(np.abs(dy) + np.abs(dx)) % foot.shape[1]] = True
    scr = 10 ** (ship.scr_db / 10)
    contrib = np.zeros(foot.shape)
    # distributed hull return (speckled)
    contrib[foot] = scr * rng.gamma(looks, 1.0 / looks, foot.sum())
    # a few dominant scatterers (superstructure), blurred by a sinc^2-like PSF
    n_sc = rng.integers(2, 5)
    pos = rng.uniform(-ln / 2, ln / 2, n_sc)
    for p in pos:
        y = ship.row + p * np.sin(th)
        x = ship.col + p * np.cos(th)
        psf = (np.sinc(rr - y) * np.sinc(cc - x)) ** 2
        contrib += 4 * scr * rng.exponential() * psf
    full = np.zeros(shape)
    fmask = np.zeros(shape, dtype=bool)
    full[r0:r1, c0:c1] = contrib
    fmask[r0:r1, c0:c1] = foot
    ys, xs = np.nonzero(fmask)
    ship.box = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
    return full, fmask


def make_scene(shape=(512, 512), n_ships=12, nu=3.0, looks=4.4, clutter_mean=0.02,
               scr_db_range=(6.0, 18.0), length_range=(6, 30), with_land=True,
               corr_px=1.5, land_mean_ratio=12.0, rng=None) -> Scene:
    """Generate a scene in sigma0 units (default sea sigma0 ~ -17 dB)."""
    rng = np.random.default_rng(rng)
    sea = k_clutter(shape, 1.0, nu, looks, corr_px, rng)
    land = _land_blob(shape, rng) if with_land else np.zeros(shape, dtype=bool)
    land_i = land_mean_ratio * k_clutter(shape, 1.0, 1.5, looks, 4.0, rng)
    img = np.where(land, land_i, sea)
    ships, ship_mask = [], np.zeros(shape, dtype=bool)
    sea_free = ~ndi.binary_dilation(land, iterations=20)
    tries = 0
    while len(ships) < n_ships and tries < 50 * n_ships:
        tries += 1
        ln = rng.uniform(*length_range)
        wd = max(2.0, ln * rng.uniform(0.15, 0.25))
        r = rng.uniform(ln, shape[0] - ln)
        c = rng.uniform(ln, shape[1] - ln)
        ri, ci = int(r), int(c)
        if not sea_free[ri, ci]:
            continue
        if ships and min(np.hypot(s.row - r, s.col - c) for s in ships) < 2 * length_range[1]:
            continue
        s = Ship(r, c, ln, wd, rng.uniform(0, 180), rng.uniform(*scr_db_range))
        contrib, fm = _render_ship(shape, s, looks, rng)
        img = img + contrib
        ship_mask |= fm
        ships.append(s)
    return Scene(clutter_mean * img, land, ship_mask, ships, clutter_mean, nu, looks)


def scene_to_uint8(intensity, db_range=(-25.0, 5.0)):
    """Quick-look 8-bit dB image (used e.g. to feed YOLO)."""
    db = 10 * np.log10(np.maximum(intensity, 1e-10))
    x = (db - db_range[0]) / (db_range[1] - db_range[0])
    return (np.clip(np.nan_to_num(x), 0, 1) * 255).astype(np.uint8)
