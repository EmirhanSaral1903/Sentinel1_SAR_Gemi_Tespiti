"""Raw (unfocused) stripmap SAR echo simulation for point targets.

Demodulated baseband echo of a point target at closest-approach range R0 and zero-Doppler
time eta0 (Cumming & Wong 2005, eq. 4.38 / 6.1):

    s0(tau, eta) = A  w_r(tau - 2R(eta)/c)  w_a(eta - eta0)
                   exp(-j 4 pi f0 R(eta) / c)  exp(j pi Kr (tau - 2R(eta)/c)^2)

    R(eta) = sqrt(R0^2 + Vr^2 (eta - eta0)^2)        (zero squint, rectilinear geometry)

w_r: rectangular chirp envelope of length Tr; w_a: two-way antenna pattern
sinc^2(0.886 theta / beta_bw) truncated to the 3-dB beam (|theta| <= beta_bw/2,
beta_bw = 0.886 lambda / La) so the Doppler bandwidth stays below the PRF (no aliasing).
The default parameters are C-band (Sentinel-1 carrier) but with a short antenna and a
wide bandwidth so the range cell migration spans several range cells and RCMC matters.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C = 299792458.0


@dataclass
class RadarParams:
    f0: float = 5.405e9          # carrier (Hz)
    bandwidth: float = 150e6     # chirp bandwidth (Hz)
    pulse_len: float = 5e-6      # Tr (s)
    fs: float = 180e6            # range sampling rate (Hz)
    prf: float = 2000.0          # Hz
    vr: float = 7100.0           # effective radar velocity (m/s)
    antenna_len: float = 7.5     # La (m)
    r_ref: float = 850e3         # scene centre slant range (m)
    n_range: int = 2048
    n_azimuth: int = 2048
    complex_dtype: type = np.complex64

    @property
    def wavelength(self):
        return C / self.f0

    @property
    def kr(self):
        return self.bandwidth / self.pulse_len

    @property
    def beamwidth(self):
        return 0.886 * self.wavelength / self.antenna_len

    @property
    def doppler_bandwidth(self):
        return 2 * self.vr * self.beamwidth / self.wavelength  # = 0.886 * 2 Vr / La

    @property
    def tau0(self):
        """Fast time of the first range sample: window centred on r_ref."""
        return 2 * self.r_ref / C - self.n_range / (2 * self.fs)

    @property
    def tau(self):
        return self.tau0 + np.arange(self.n_range) / self.fs

    @property
    def eta(self):
        return (np.arange(self.n_azimuth) - self.n_azimuth / 2) / self.prf

    @property
    def range_axis(self):
        return C * self.tau / 2

    def theoretical_resolution(self):
        return dict(range_m=0.886 * C / (2 * self.bandwidth),
                    azimuth_m=0.886 * self.vr / self.doppler_bandwidth,  # ~ La/2
                    rcm_m=self.r_ref * (1 / np.sqrt(1 - (self.wavelength * self.doppler_bandwidth / 2
                                                         / (2 * self.vr)) ** 2) - 1))


@dataclass
class PointTarget:
    r0: float            # closest-approach slant range (m)
    eta0: float = 0.0    # zero-Doppler time (s)
    amplitude: complex = 1.0


def default_targets(p: RadarParams):
    return [PointTarget(p.r_ref, 0.0),
            PointTarget(p.r_ref - 120.0, -0.06, 0.8),
            PointTarget(p.r_ref + 150.0, 0.07, 0.9)]


def simulate_raw(p: RadarParams, targets=None, noise_db=None, rng=None):
    """Return the raw data matrix (n_azimuth, n_range)."""
    targets = default_targets(p) if targets is None else targets
    tau = p.tau[None, :]
    eta = p.eta[:, None]
    raw = np.zeros((p.n_azimuth, p.n_range), dtype=np.complex128)
    lam = p.wavelength
    for t in targets:
        de = eta - t.eta0
        r = np.sqrt(t.r0 ** 2 + (p.vr * de) ** 2)                        # (Na, 1)
        theta = np.arctan(p.vr * de / t.r0)
        wa = np.sinc(0.886 * theta / p.beamwidth) ** 2
        wa = np.where(np.abs(theta) <= p.beamwidth / 2, wa, 0.0)        # 3-dB beam -> Doppler band Ba < PRF
        rows = np.nonzero(wa[:, 0])[0]
        if rows.size == 0:
            continue
        td = tau - 2 * r[rows] / C                                        # (n, Nr)
        wr = np.abs(td) <= p.pulse_len / 2
        phase = -4 * np.pi * p.f0 * r[rows] / C + np.pi * p.kr * td ** 2
        raw[rows] += t.amplitude * wa[rows] * wr * np.exp(1j * phase)
    if noise_db is not None:
        rng = np.random.default_rng(rng)
        sigma = 10 ** (noise_db / 20) / np.sqrt(2)
        raw += sigma * (rng.standard_normal(raw.shape) + 1j * rng.standard_normal(raw.shape))
    return raw.astype(p.complex_dtype)
