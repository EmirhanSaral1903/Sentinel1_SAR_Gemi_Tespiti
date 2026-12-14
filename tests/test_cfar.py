import numpy as np
import pytest

from sarship.cfar import ca_cfar, k_cfar, native_available, os_cfar, theory
from sarship.simulation import gamma_clutter, k_clutter


def test_ca_single_look_closed_form():
    n, pfa = 64, 1e-4
    alpha = theory.ca_alpha(pfa, n, 1.0)
    assert np.isclose((1 + alpha / n) ** (-n), pfa, rtol=1e-8)


def test_os_general_looks_reduces_to_closed_form():
    n, k, a = 40, 30, 12.0
    closed = theory.os_pfa(a, n, k, 1.0)
    numeric = theory.os_pfa(a, n, k, 1.0 + 1e-9)
    assert np.isclose(closed, numeric, rtol=1e-4)


def test_k_ccdf_matches_single_look_closed_form():
    for nu in (0.7, 2.0, 10.0):
        for t in (1.0, 5.0, 20.0):
            assert np.isclose(theory.k_ccdf(t, nu, 1.0)[0],
                              theory.k_ccdf_single_look_closed(t, nu), rtol=1e-6)


def test_k_pdf_integrates_to_one():
    x = np.geomspace(1e-6, 200, 20000)
    for L, nu in ((1.0, 1.0), (4.4, 3.0)):
        assert np.isclose(np.trapezoid(theory.k_pdf(x, nu, L), x), 1.0, atol=2e-3)


def test_shape_estimators_recover_nu():
    rng = np.random.default_rng(0)
    for nu in (1.0, 5.0):
        x = k_clutter((800, 800), 1.0, nu, 4.4, 0, rng)
        m1, m2, ml = x.mean(), (x * x).mean(), np.log(x).mean()
        assert np.isclose(theory.k_shape_from_moments(m1, m2, 4.4), nu, rtol=0.15)
        assert np.isclose(theory.k_shape_from_logmoments(m1, ml, 4.4), nu, rtol=0.05)


@pytest.mark.parametrize("looks", [1.0, 4.4])
def test_ca_os_pfa_in_gamma_clutter(looks):
    rng = np.random.default_rng(1)
    img = gamma_clutter((700, 700), 1.0, looks, rng)
    for fn in (ca_cfar, os_cfar):
        obs, n = fn(img, pfa=1e-3, guard=3, train=6, looks=looks, min_valid_frac=1.0).empirical_pfa()
        assert 0.8e-3 < obs < 1.25e-3, (fn.__name__, obs)


def test_k_cfar_holds_pfa_where_ca_fails():
    rng = np.random.default_rng(2)
    img = k_clutter((800, 800), 1.0, 1.0, 4.4, 0, rng)
    pfa = 1e-3
    ca, _ = ca_cfar(img, pfa=pfa, looks=4.4, min_valid_frac=1.0).empirical_pfa()
    kk, _ = k_cfar(img, pfa=pfa, looks=4.4, shape_radius=30, two_pass=False,
                   min_valid_frac=1.0).empirical_pfa()
    assert ca > 10 * pfa
    assert 0.7 * pfa < kk < 1.4 * pfa


def test_land_cells_are_never_tested_or_used():
    rng = np.random.default_rng(3)
    img = gamma_clutter((200, 200), 1.0, 1.0, rng)
    img[:, :80] = 1e3                       # very bright "land"
    mask = np.ones(img.shape, bool)
    mask[:, :80] = False
    r = ca_cfar(img, pfa=1e-3, mask=mask)
    assert not r.detections[:, :80].any()
    # near-coast sea thresholds are not inflated by land
    assert np.nanmedian(r.threshold[:, 82:90]) < 20


@pytest.mark.skipif(not native_available(), reason="C++ library not built")
def test_numpy_and_cpp_backends_agree():
    rng = np.random.default_rng(4)
    img = gamma_clutter((180, 220), 1.0, 2.0, rng)
    mask = np.ones(img.shape, bool)
    mask[:40, :60] = False
    for fn in (ca_cfar, os_cfar):
        a = fn(img, pfa=1e-3, looks=2.0, mask=mask, backend="numpy")
        b = fn(img, pfa=1e-3, looks=2.0, mask=mask, backend="cpp")
        assert np.array_equal(np.isnan(a.threshold), np.isnan(b.threshold))
        ok = np.isfinite(a.threshold)
        assert np.allclose(a.threshold[ok], b.threshold[ok], rtol=1e-5)
        assert (a.detections != b.detections).sum() <= 2
