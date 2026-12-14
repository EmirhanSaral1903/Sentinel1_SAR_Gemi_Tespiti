"""Closed-form / numerical threshold design for the CFAR detectors.

Clutter model for multilook intensity: I ~ Gamma(L, mu/L) (L = number of looks / ENL).

CA-CFAR  test:  I > alpha * mean(training)   with N training cells.
    I/sum(Z) has a beta-prime(L, N L) law, hence
        Pfa(alpha) = I_{1/(1+alpha/N)}(N L, L)          (regularised incomplete beta)
    L = 1 recovers the textbook Pfa = (1 + alpha/N)^-N.

OS-CFAR  test:  I > alpha * Z_(k)  (k-th smallest of N training cells)
    Pfa(alpha) = int_0^1 Beta(u; k, N-k+1) Q_L(alpha F^-1(u)) du
    L = 1: Pfa = prod_{i=0}^{k-1} (N-i)/(N-i+alpha)    (Rohling, 1983)

K-distribution  I = x * n,  x ~ Gamma(nu, mu/nu) (texture),  n ~ Gamma(L, 1/L) (speckle)
    P(I > T) = int_0^inf p_x(x) Q_L(L T / x) dx       (Q_L = regularised upper gamma)
    L = 1: P(I > T) = 2/Gamma(nu) (nu T/mu)^(nu/2) K_nu(2 sqrt(nu T/mu))
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, optimize, special, stats


# ----------------------------------------------------------------- CA-CFAR
def ca_pfa(alpha, n, looks=1.0):
    t = np.asarray(alpha, dtype=np.float64) / n
    return special.betainc(n * looks, looks, 1.0 / (1.0 + t))


@lru_cache(maxsize=4096)
def ca_alpha(pfa: float, n: int, looks: float = 1.0) -> float:
    f = lambda la: np.log(max(float(ca_pfa(np.exp(la), n, looks)), 1e-300)) - np.log(pfa)
    return float(np.exp(optimize.brentq(f, np.log(1e-6), np.log(1e6), xtol=1e-12)))


# ----------------------------------------------------------------- OS-CFAR
def os_pfa(alpha, n, k, looks=1.0):
    alpha = float(alpha)
    if looks == 1.0:
        i = np.arange(k)
        return float(np.prod((n - i) / (n - i + alpha)))
    g = stats.gamma(a=looks, scale=1.0 / looks)
    b = stats.beta(k, n - k + 1)
    f = lambda u: b.pdf(u) * special.gammaincc(looks, looks * alpha * g.ppf(u))
    lo, hi = b.ppf(1e-12), b.ppf(1 - 1e-12)
    val, _ = integrate.quad(f, lo, hi, limit=200, epsabs=0, epsrel=1e-9, points=[b.mean()])
    return float(val)


@lru_cache(maxsize=4096)
def os_alpha(pfa: float, n: int, k: int, looks: float = 1.0) -> float:
    f = lambda la: np.log(max(os_pfa(np.exp(la), n, k, looks), 1e-300)) - np.log(pfa)
    return float(np.exp(optimize.brentq(f, np.log(1e-4), np.log(1e5), xtol=1e-10)))


def os_rank(n: int, q: float = 0.75) -> int:
    return int(np.clip(int(np.ceil(q * n)), 1, n))


# ----------------------------------------------------------------- K-distribution
_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)


def k_ccdf(t, nu, looks=1.0, mu=1.0):
    """P(I > t) for K-distributed intensity (numerical compound integral in log-texture)."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    scale = mu / nu
    # integrate over s = log x ; texture mass is in [x_lo, x_hi]
    x_lo = stats.gamma.ppf(1e-14, nu, scale=scale)
    x_hi = max(stats.gamma.isf(1e-16, nu, scale=scale), t.max() * 10.0)
    a, b = np.log(max(x_lo, 1e-300)), np.log(x_hi)
    s = 0.5 * (b - a) * _GL_X + 0.5 * (b + a)
    w = 0.5 * (b - a) * _GL_W
    x = np.exp(s)
    px = stats.gamma.pdf(x, nu, scale=scale) * x
    q = special.gammaincc(looks, looks * t[:, None] / x[None, :])
    return (q * (px * w)[None, :]).sum(axis=1)


def k_ccdf_single_look_closed(t, nu, mu=1.0):
    z = 2.0 * np.sqrt(nu * np.asarray(t, dtype=np.float64) / mu)
    return 2.0 / special.gamma(nu) * (z / 2.0) ** nu * special.kv(nu, z)


def k_pdf(i, nu, looks=1.0, mu=1.0):
    i = np.asarray(i, dtype=np.float64)
    z = 2.0 * np.sqrt(looks * nu * i / mu)
    log_c = (np.log(2.0) - special.gammaln(looks) - special.gammaln(nu)
             + 0.5 * (looks + nu) * np.log(looks * nu * i / mu) - np.log(i))
    return np.exp(log_c) * special.kv(nu - looks, z)


def k_threshold(pfa, nu, looks=1.0):
    """Normalised threshold tau = T/mu with P(I > tau mu) = pfa."""
    f = lambda lt: np.log(max(float(k_ccdf(np.exp(lt), nu, looks)[0]), 1e-300)) - np.log(pfa)
    return float(np.exp(optimize.brentq(f, np.log(1e-3), np.log(1e5), xtol=1e-10)))


def gamma_threshold(pfa, looks=1.0):
    """Normalised threshold for pure gamma clutter with known mean (nu -> inf limit)."""
    return float(stats.gamma.isf(pfa, looks, scale=1.0 / looks))


class KThresholdTable:
    """Lookup table tau(nu) for a fixed Pfa and L, interpolated in log-log space."""

    def __init__(self, pfa, looks=1.0, nu_min=0.1, nu_max=100.0, n=48):
        self.pfa, self.looks = pfa, looks
        self.nu = np.geomspace(nu_min, nu_max, n)
        self.tau = np.array([k_threshold(pfa, v, looks) for v in self.nu])
        self.tau_inf = gamma_threshold(pfa, looks)

    def __call__(self, nu):
        nu = np.clip(np.asarray(nu, dtype=np.float64), self.nu[0], None)
        out = np.exp(np.interp(np.log(nu), np.log(self.nu), np.log(self.tau)))
        # beyond the table the K law converges to gamma
        return np.where(nu > self.nu[-1], self.tau_inf + (out - self.tau_inf) * self.nu[-1] / nu, out)


def k_shape_from_moments(mean, second_moment, looks=1.0, nu_max=1e3):
    """Method of moments: E[I^2]/E[I]^2 = (1 + 1/L)(1 + 1/nu)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = second_moment / (mean * mean)
        inv_nu = r / (1.0 + 1.0 / looks) - 1.0
        nu = np.where(inv_nu > 1.0 / nu_max, 1.0 / inv_nu, nu_max)
    return nu


_NU_GRID = np.geomspace(0.05, 1e3, 600)


def _log_stat(nu):
    return np.log(nu) - special.digamma(nu)


def k_shape_from_logmoments(mean, mean_log, looks=1.0, nu_max=1e3):
    """Log-moment estimator (robust to bright outliers):
    ln E[I] - E[ln I] = (ln nu - psi(nu)) + (ln L - psi(L)), solved for nu by table inversion."""
    u = (np.log(mean) - mean_log) - (np.log(looks) - special.digamma(looks))
    g = _log_stat(_NU_GRID)            # decreasing in nu
    with np.errstate(invalid="ignore"):
        nu = np.interp(-u, -g, _NU_GRID, left=_NU_GRID[0], right=nu_max)
    return np.where(np.isfinite(u), nu, np.nan)
