"""Raw SAR simulation + Range-Doppler Algorithm focusing of point targets.

Produces a figure of every RDA stage, the effect of skipping RCMC, and a point-target
quality table (IRW / PSLR / ISLR) compared with theory:
    unweighted sinc:  IRW = 0.886 * resolution cell,  PSLR = -13.26 dB,  ISLR ~ -9.7 dB

    python scripts/demo_rda.py --out outputs/rda
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sarship.focusing import (RadarParams, default_targets, find_peaks,  # noqa: E402
                              point_target_analysis, rda_focus, simulate_raw)


def db(x, floor=-60):
    m = np.abs(x)
    return np.maximum(20 * np.log10(m / m.max() + 1e-12), floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/rda")
    ap.add_argument("--range-beta", type=float, default=0.0, help="Kaiser beta (0 = rect)")
    ap.add_argument("--azimuth-beta", type=float, default=0.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    p = RadarParams()
    th = p.theoretical_resolution()
    print("parameters: lambda=%.4f m  Kr=%.3g Hz/s  Ba=%.0f Hz  PRF=%.0f Hz" %
          (p.wavelength, p.kr, p.doppler_bandwidth, p.prf))
    print("theory: range res %.3f m, azimuth res %.3f m, RCM at band edge %.2f m (%.1f range cells)" %
          (th["range_m"], th["azimuth_m"], th["rcm_m"], th["rcm_m"] / (299792458.0 / (2 * p.fs))))

    t = time.perf_counter()
    raw = simulate_raw(p, default_targets(p))
    print(f"simulated raw {raw.shape} in {time.perf_counter() - t:.1f}s")
    t = time.perf_counter()
    res = rda_focus(raw, p, a.range_beta, a.azimuth_beta)
    print(f"RDA in {time.perf_counter() - t:.1f}s")
    no_rcmc = rda_focus(raw, p, a.range_beta, a.azimuth_beta, do_rcmc=False)

    dr = 299792458.0 / (2 * p.fs)
    da = p.vr / p.prf
    rows = []
    peaks = find_peaks(res.slc, len(default_targets(p)))
    for k, pk in enumerate(peaks):
        q = point_target_analysis(res.slc, pk, dr, da)
        q.pop("upsampled_db")
        q_n = point_target_analysis(no_rcmc.slc, find_peaks(no_rcmc.slc, 3)[k], dr, da)
        q_n.pop("upsampled_db")
        peak_gain_loss = 20 * np.log10(np.abs(no_rcmc.slc).max() / np.abs(res.slc).max())
        rows.append(dict(target=k, peak=pk, **{k2: round(v, 3) for k2, v in q.items()},
                         azimuth_irw_no_rcmc_m=round(q_n["azimuth_irw_m"], 3),
                         peak_loss_no_rcmc_db=round(float(peak_gain_loss), 2)))
    exp_r = 299792458.0 / (2 * p.bandwidth) * 0.886
    print(json.dumps(rows, indent=1))
    with open(os.path.join(a.out, "point_target_quality.json"), "w") as f:
        json.dump(dict(theory=dict(range_irw_m=exp_r, azimuth_irw_m=th["azimuth_m"],
                                   pslr_db=-13.26, islr_db=-9.7), targets=rows), f, indent=2)

    # ---- figure of the processing chain
    ext = [p.range_axis[0] - p.r_ref, p.range_axis[-1] - p.r_ref, p.eta[-1], p.eta[0]]
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    panels = [(raw.real, "raw data (real part)", False),
              (res.range_compressed, "range compressed |.| dB", True),
              (np.fft.fftshift(res.rd_before_rcmc, axes=0), "range-Doppler, before RCMC", True),
              (np.fft.fftshift(res.rd_after_rcmc, axes=0), "range-Doppler, after RCMC", True),
              (no_rcmc.slc, "focused WITHOUT RCMC", True),
              (res.slc, "focused (RDA)", True)]
    ext_rd = ext[:2] + [-p.prf / 2, p.prf / 2]
    for axx, (img, title, isdb) in zip(ax.ravel(), panels):
        e = ext_rd if "Doppler" in title else ext
        if isdb:
            axx.imshow(db(img), cmap="viridis", aspect="auto", extent=e, vmin=-50)
        else:
            axx.imshow(img, cmap="gray", aspect="auto", extent=e)
        axx.set_title(title)
        axx.set_xlabel("slant range - R_ref [m]")
        axx.set_ylabel("Doppler frequency [Hz]" if "Doppler" in title else "azimuth time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "rda_chain.png"), dpi=110)

    # ---- zoom on the centre target + cuts
    q = point_target_analysis(res.slc, peaks[0], dr, da)
    up = q["upsampled_db"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].imshow(np.maximum(up, -50), cmap="viridis", aspect="auto")
    ax[0].contour(up, levels=[-30, -20, -13.26, -3], colors="w", linewidths=0.6)
    ax[0].set_title("target 0, 16x upsampled [dB]")
    ia, ir = np.unravel_index(np.argmax(up), up.shape)
    xr = (np.arange(up.shape[1]) - ir) * dr / 16
    xa = (np.arange(up.shape[0]) - ia) * da / 16
    ax[1].plot(xr, up[ia, :])
    ax[1].set(title=f"range cut  IRW={q['range_irw_m']:.3f} m  PSLR={q['range_pslr_db']:.2f} dB",
              xlabel="m", ylim=(-50, 2))
    ax[2].plot(xa, up[:, ir])
    ax[2].set(title=f"azimuth cut IRW={q['azimuth_irw_m']:.3f} m PSLR={q['azimuth_pslr_db']:.2f} dB",
              xlabel="m", ylim=(-50, 2))
    for axx in ax[1:]:
        axx.axhline(-13.26, color="r", ls="--", lw=0.8)
        axx.axhline(-3, color="k", ls=":", lw=0.8)
        axx.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "point_target.png"), dpi=110)


if __name__ == "__main__":
    main()
