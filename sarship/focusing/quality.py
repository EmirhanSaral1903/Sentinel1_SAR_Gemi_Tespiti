"""Point-target analysis: IRW (-3 dB width), PSLR and ISLR in range and azimuth."""
from __future__ import annotations

import numpy as np


def _upsample_2d(chip, factor):
    na, nr = chip.shape
    f = np.fft.fftshift(np.fft.fft2(chip))
    pad = np.zeros((na * factor, nr * factor), dtype=complex)
    a0 = (na * factor - na) // 2
    r0 = (nr * factor - nr) // 2
    pad[a0:a0 + na, r0:r0 + nr] = f
    return np.fft.ifft2(np.fft.ifftshift(pad)) * factor ** 2


def _cut_metrics(cut_db, spacing):
    """cut_db: profile in dB normalised to 0 at the peak (centre index = peak)."""
    k = int(np.argmax(cut_db))
    # -3 dB width
    left = k
    while left > 0 and cut_db[left] > -3.0:
        left -= 1
    right = k
    while right < len(cut_db) - 1 and cut_db[right] > -3.0:
        right += 1
    # linear interpolation of the crossing points
    def cross(i0, i1):
        y0, y1 = cut_db[i0], cut_db[i1]
        return i0 + (-3.0 - y0) / (y1 - y0) * (i1 - i0)
    irw = (cross(right - 1, right) - cross(left + 1, left)) * spacing
    # first nulls: first local minima on both sides
    l = k
    while l > 1 and cut_db[l - 1] < cut_db[l]:
        l -= 1
    r = k
    while r < len(cut_db) - 2 and cut_db[r + 1] < cut_db[r]:
        r += 1
    side = np.concatenate([cut_db[:l], cut_db[r + 1:]])
    pslr = float(side.max()) if side.size else float("nan")
    lin = 10 ** (cut_db / 10)
    main = lin[l:r + 1].sum()
    islr = float(10 * np.log10((lin.sum() - main) / main))
    return float(irw), pslr, islr


def point_target_analysis(slc, peak_rc, range_spacing, azimuth_spacing, half=16, factor=16):
    """Returns dict with IRW [m], PSLR [dB], ISLR [dB] for range and azimuth cuts."""
    a, r = peak_rc
    chip = slc[a - half:a + half, r - half:r + half]
    up = _upsample_2d(chip, factor)
    mag = np.abs(up) ** 2
    ia, ir = np.unravel_index(np.argmax(mag), mag.shape)
    db = 10 * np.log10(mag / mag[ia, ir] + 1e-30)
    rng = _cut_metrics(db[ia, :], range_spacing / factor)
    azi = _cut_metrics(db[:, ir], azimuth_spacing / factor)
    return dict(range_irw_m=rng[0], range_pslr_db=rng[1], range_islr_db=rng[2],
                azimuth_irw_m=azi[0], azimuth_pslr_db=azi[1], azimuth_islr_db=azi[2],
                upsampled_db=db)


def find_peaks(slc, n, exclusion=20):
    mag = np.abs(slc).astype(np.float64).copy()
    peaks = []
    for _ in range(n):
        a, r = np.unravel_index(np.argmax(mag), mag.shape)
        peaks.append((int(a), int(r)))
        mag[max(0, a - exclusion):a + exclusion, max(0, r - exclusion):r + exclusion] = 0
    return peaks
