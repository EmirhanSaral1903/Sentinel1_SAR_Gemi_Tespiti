"""Range-Doppler Algorithm (Cumming & Wong 2005, ch. 6), zero-squint stripmap.

    raw --(range FFT, matched filter, IFFT)--> range compressed
        --(azimuth FFT)-------------------------> range-Doppler domain
        --(RCMC: sinc interpolation, range-dependent shift)
        --(azimuth matched filter, exact hyperbolic phase)
        --(azimuth IFFT)------------------------> focused SLC

Key relations (zero Doppler centroid):
    D(f_eta, Vr)   = sqrt(1 - c^2 f_eta^2 / (4 Vr^2 f0^2))        migration factor
    R_rd(f_eta)    = R0 / D(f_eta)                                RCM in the RD domain
    H_az(f_eta)    = exp(+j 4 pi R0 f0 D(f_eta) / c)              azimuth matched filter
Every intermediate product is returned for plotting / teaching.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simulate import C, RadarParams


def kaiser_window(n, beta):
    return np.kaiser(n, beta) if beta > 0 else np.ones(n)


def range_matched_filter(p: RadarParams, window_beta=0.0):
    """Frequency-domain matched filter built from the replica (time reference at index 0)."""
    n = p.n_range
    nrep = int(round(p.pulse_len * p.fs))
    t = (np.arange(nrep) - nrep // 2) / p.fs
    rep = np.exp(1j * np.pi * p.kr * t ** 2) * kaiser_window(nrep, window_beta)
    h = np.zeros(n, dtype=np.complex128)
    h[:nrep - nrep // 2] = rep[nrep // 2:]          # t >= 0 at the start
    h[n - nrep // 2:] = rep[:nrep // 2]             # t < 0 wrapped to the end
    return np.conj(np.fft.fft(h))


def range_compress(raw, p: RadarParams, window_beta=0.0):
    hf = range_matched_filter(p, window_beta)
    return np.fft.ifft(np.fft.fft(raw, axis=1) * hf[None, :], axis=1).astype(p.complex_dtype)


def migration_factor(f_eta, p: RadarParams):
    return np.sqrt(1.0 - (C * f_eta / (2 * p.vr * p.f0)) ** 2)


def sinc_interp_shift(data, shift_bins, taps=8):
    """out[m, n] = data[m, n + shift[m, n]] by a Kaiser-windowed sinc kernel (per row)."""
    na, nr = data.shape
    pos = np.arange(nr)[None, :] + shift_bins
    base = np.floor(pos).astype(int)
    frac = pos - base
    out = np.zeros_like(data)
    half = taps // 2
    win_beta = 2.5
    for k in range(-half + 1, half + 1):
        idx = base + k
        x = frac - k
        w = np.sinc(x) * np.kaiser(taps, win_beta)[k + half - 1]
        valid = (idx >= 0) & (idx < nr)
        idx_c = np.clip(idx, 0, nr - 1)
        out += np.where(valid, np.take_along_axis(data, idx_c, axis=1) * w, 0)
    return out


def rcmc(rd, p: RadarParams, taps=8):
    f_eta = np.fft.fftfreq(p.n_azimuth, 1.0 / p.prf)[:, None]
    r0 = p.range_axis[None, :]
    d = migration_factor(f_eta, p)
    delta_r = r0 * (1.0 / d - 1.0)                    # metres
    shift = delta_r * 2.0 / C * p.fs                  # range bins
    return sinc_interp_shift(rd, shift, taps), shift


def azimuth_matched_filter(p: RadarParams, window_beta=0.0):
    f_eta = np.fft.fftfreq(p.n_azimuth, 1.0 / p.prf)[:, None]
    r0 = p.range_axis[None, :]
    h = np.exp(1j * 4 * np.pi * r0 * p.f0 * migration_factor(f_eta, p) / C)
    if window_beta > 0:
        # window over the processed Doppler bandwidth
        band = np.abs(f_eta[:, 0]) <= p.doppler_bandwidth / 2
        w = np.zeros(p.n_azimuth)
        idx = np.nonzero(band)[0]
        order = np.argsort(f_eta[idx, 0])
        w[idx[order]] = np.kaiser(len(idx), window_beta)
        h = h * w[:, None]
    return h


@dataclass
class RDAResult:
    range_compressed: np.ndarray
    rd_before_rcmc: np.ndarray
    rd_after_rcmc: np.ndarray
    slc: np.ndarray
    rcm_shift_bins: np.ndarray


def rda_focus(raw, p: RadarParams, range_window_beta=0.0, azimuth_window_beta=0.0,
              do_rcmc=True, rcmc_taps=8) -> RDAResult:
    rc = range_compress(raw, p, range_window_beta)
    rd = np.fft.fft(rc, axis=0)
    if do_rcmc:
        rd_c, shift = rcmc(rd, p, rcmc_taps)
    else:
        rd_c, shift = rd, np.zeros(rd.shape)
    haz = azimuth_matched_filter(p, azimuth_window_beta)
    slc = np.fft.ifft(rd_c * haz, axis=0).astype(p.complex_dtype)
    return RDAResult(rc, rd, rd_c, slc, shift)
