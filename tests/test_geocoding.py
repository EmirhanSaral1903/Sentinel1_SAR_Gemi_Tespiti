import numpy as np

from sarship.geocoding import ecef_to_geodetic, geodetic_to_ecef
from sarship.geocoding.ellipsoid import WGS84_A, WGS84_B
from sarship.simulation.orbit_sim import (circular_orbit, make_grd_geometry, make_slc_geometry,
                                          synthetic_orbit)


def test_geodetic_ecef_roundtrip():
    lat, lon, h = np.array([0.0, 41.0, -63.5, 89.9]), np.array([0.0, 29.0, 120.0, -45.0]), np.array([0, 100, -30, 5e3])
    la, lo, hh = ecef_to_geodetic(geodetic_to_ecef(lat, lon, h))
    assert np.allclose(la, lat, atol=1e-10) and np.allclose(lo, lon, atol=1e-10) and np.allclose(hh, h, atol=1e-6)


def test_orbit_interpolation_is_submillimetre():
    orb = synthetic_orbit()
    t = np.linspace(-95, 95, 101) + 0.123
    p, v, _ = orb.interpolate(t)
    pt, vt = circular_orbit(t)
    assert np.abs(p - pt).max() < 1e-3
    assert np.abs(v - vt).max() < 1e-5


def test_forward_solution_satisfies_range_doppler_equations():
    g = make_slc_geometry()
    lines, samples = np.array([0.0, 400.0, 999.0]), np.array([0.0, 3000.0, 8000.0])
    p = g.pixel_to_ecef(lines, samples)
    s, v, _ = g.satellite_state(lines)
    r = g.range_model.slant_range(samples)
    assert np.allclose(np.linalg.norm(p - s, axis=1), r, atol=1e-5)
    assert np.allclose(np.einsum("ij,ij->i", p - s, v) / np.linalg.norm(v, axis=1), 0, atol=1e-5)
    assert np.allclose((p[:, 0] ** 2 + p[:, 1] ** 2) / WGS84_A ** 2 + p[:, 2] ** 2 / WGS84_B ** 2, 1, atol=1e-12)
    # right-looking
    side = np.einsum("ij,ij->i", p - s, np.cross(v, s))
    assert (side > 0).all()


def test_roundtrip_slc_and_grd():
    for g, smax in ((make_slc_geometry(), 8000.0), (make_grd_geometry(), 1900.0)):
        lines = np.array([5.0, 700.3, 1500.0])
        samples = np.array([3.0, smax / 2 + 0.25, smax])
        for h in (0.0, 250.0):
            lat, lon, hh = g.pixel_to_geo(lines, samples, h)
            assert np.allclose(hh, h, atol=1e-4)
            l2, s2 = g.geo_to_pixel(lat, lon, h)
            assert np.allclose(l2, lines, atol=1e-4) and np.allclose(s2, samples, atol=1e-3)


def test_grd_pixel_spacing_is_ten_metres():
    g = make_grd_geometry(pixel_spacing=10.0)
    p = g.pixel_to_ecef(np.array([500.0, 500.0]), np.array([1000.0, 1001.0]))
    assert abs(np.linalg.norm(p[0] - p[1]) - 10.0) < 0.01


def test_azimuth_shift_sign_and_magnitude():
    g = make_grd_geometry()
    line = np.array([500.0])
    p = g.pixel_to_ecef(line, np.array([1000.0]))
    s, v, _ = g.satellite_state(line)
    u = (p - s) / np.linalg.norm(p - s)
    # target moving towards the radar at 5 m/s
    dl, vr = g.azimuth_shift_lines(p, -5.0 * u, line)
    assert np.isclose(vr[0], -5.0)
    assert dl[0] > 0                                   # appears later in azimuth time
    r = np.linalg.norm(p - s)
    shift_m = dl[0] * g.dt_az * np.linalg.norm(v) * WGS84_A / np.linalg.norm(s)
    assert 300 < shift_m < 700                         # ~ R/V * v_r ~ 100 m per m/s
