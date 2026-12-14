import numpy as np

from sarship.preprocessing import (boxcar, buffer_mask, landmask_from_backscatter, lee,
                                   radiometric_calibration, rasterize_polygons, refined_lee)
from sarship.simulation import gamma_clutter, make_scene
from sarship.utils import estimate_enl


def test_calibration_formula():
    dn = np.array([[100.0, 0.0]])
    a = np.array([[10.0, 10.0]])
    noise = np.array([[100.0, 100.0]])
    out = radiometric_calibration(dn, a, noise)
    assert np.isclose(out[0, 0], (100 ** 2 - 100) / 100)
    assert np.isnan(out[0, 1])


def test_speckle_filters_raise_enl_and_keep_mean():
    rng = np.random.default_rng(0)
    img = gamma_clutter((300, 300), 1.0, 1.0, rng)
    for f in (lambda x: boxcar(x, 7), lambda x: lee(x, 7, 1.0), lambda x: refined_lee(x, 1.0)):
        out = f(img)[10:-10, 10:-10]
        assert estimate_enl(out) > 5 * estimate_enl(img)
        assert abs(out.mean() - 1.0) < 0.05


def test_refined_lee_preserves_edges_better_than_boxcar():
    rng = np.random.default_rng(1)
    clean = np.ones((200, 200))
    clean[:, 100:] = 10.0
    img = clean * rng.gamma(4.0, 0.25, clean.shape)
    def edge_blur(x):  # mean abs error in the 3 columns either side of the edge
        return np.mean(np.abs(x[20:-20, 97:103] - clean[20:-20, 97:103]) / clean[20:-20, 97:103])
    assert edge_blur(refined_lee(img, 4.0)) < 0.6 * edge_blur(boxcar(img, 7))


def test_landmask_from_backscatter_finds_land_not_ships():
    sc = make_scene((400, 400), n_ships=8, rng=5)
    land, _ = landmask_from_backscatter(sc.intensity, min_area_px=2000)
    iou = (land & sc.land).sum() / (land | sc.land).sum()
    assert iou > 0.85
    assert not (land & sc.ship_mask).any()


def test_rasterize_polygon_with_hole():
    lat, lon = np.meshgrid(np.linspace(0, 1, 50), np.linspace(0, 1, 50), indexing="ij")
    outer = np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.1, 0.1]])
    hole = np.array([[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6], [0.4, 0.4]])
    m = rasterize_polygons(lat, lon, [[outer, hole]])
    assert m[10, 10] and not m[25, 25] and not m[2, 2]
    assert buffer_mask(m, 1).sum() > m.sum()


def test_landmask_from_backscatter_returns_empty_on_sea_only():
    sc = make_scene((400, 400), n_ships=8, with_land=False, rng=5)
    land, thr = landmask_from_backscatter(sc.intensity, min_area_px=2000)
    assert not land.any() and np.isnan(thr)
