import numpy as np

from sarship.focusing import (PointTarget, RadarParams, find_peaks, point_target_analysis,
                              rda_focus, simulate_raw)
from sarship.focusing.simulate import C


def test_rda_focuses_point_targets_to_theory():
    p = RadarParams()
    targets = [PointTarget(p.r_ref, 0.0), PointTarget(p.r_ref + 100.0, 0.05, 0.7)]
    res = rda_focus(simulate_raw(p, targets), p)
    dr, da = C / (2 * p.fs), p.vr / p.prf
    peaks = find_peaks(res.slc, 2)
    # positions: range bin of R0, azimuth bin of eta0
    exp = [(int(round(t.eta0 * p.prf + p.n_azimuth / 2)),
            int(round((2 * t.r0 / C - p.tau0) * p.fs))) for t in targets]
    assert sorted(peaks) == sorted(exp)
    q = point_target_analysis(res.slc, peaks[0], dr, da)
    assert abs(q["range_irw_m"] - 0.886 * C / (2 * p.bandwidth)) < 0.03
    assert -13.8 < q["range_pslr_db"] < -12.8
    assert q["azimuth_irw_m"] < 1.25 * p.theoretical_resolution()["azimuth_m"]
    assert q["azimuth_pslr_db"] < -13.0


def test_rcmc_matters():
    p = RadarParams()
    raw = simulate_raw(p, [PointTarget(p.r_ref, 0.0)])
    good = rda_focus(raw, p)
    bad = rda_focus(raw, p, do_rcmc=False)
    assert np.abs(good.slc).max() > 2.0 * np.abs(bad.slc).max()
    assert np.abs(good.rcm_shift_bins).max() > 4
