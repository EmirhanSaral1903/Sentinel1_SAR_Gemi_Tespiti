import os
from datetime import datetime

import numpy as np
from PIL import Image

from sarship.deep import convert_ssdd, list_split, read_yolo_labels, ssdd_official_split
from sarship.io import S1GRDProduct
from sarship.simulation import make_scene
from sarship.simulation.fake_safe import write_fake_safe
from sarship.simulation.orbit_sim import make_grd_geometry


def test_fake_safe_reader_calibration_and_geometry(tmp_path):
    n = 256
    geom = make_grd_geometry(n_samples=n, n_lines=n, dt_az=1.5e-3, t0=-0.2)
    sc = make_scene((n, n), n_ships=3, with_land=False, rng=0)
    safe = write_fake_safe(str(tmp_path), sc.intensity, geom, datetime(2024, 6, 1, 5, 30), rng=1)
    p = S1GRDProduct(safe, "vv")
    assert p.shape == (n, n)
    win = (10, 200, 20, 240)
    sigma0 = p.calibrate(p.read_dn(win), win)
    ref = sc.intensity[10:200, 20:240]
    rel = np.abs(sigma0 - ref) / ref
    assert np.median(rel) < 0.02          # 16-bit quantisation + 0.1 % DN jitter
    g = p.geometry()
    lines, samples = np.array([0.0, 100.0, 255.0]), np.array([0.0, 128.0, 255.0])
    la1, lo1, _ = g.pixel_to_geo(lines, samples)
    la0, lo0, _ = geom.pixel_to_geo(lines, samples)
    assert np.allclose(la1, la0, atol=1e-7) and np.allclose(lo1, lo0, atol=1e-7)
    tla, tlo = p.tiepoints().pixel_to_geo(lines, samples)
    assert np.allclose(tla, la0, atol=1e-3)


def test_ssdd_split_rule():
    assert ssdd_official_split("000011") == "val"
    assert ssdd_official_split("000019") == "val"
    assert ssdd_official_split("000012") == "train"


def test_voc_to_yolo(tmp_path):
    src = os.path.join(tmp_path, "SSDD")
    os.makedirs(os.path.join(src, "JPEGImages"))
    os.makedirs(os.path.join(src, "Annotations"))
    for stem in ("000001", "000002"):
        Image.fromarray(np.zeros((100, 200), np.uint8)).save(os.path.join(src, "JPEGImages", stem + ".jpg"))
        with open(os.path.join(src, "Annotations", stem + ".xml"), "w") as f:
            f.write("<annotation><size><width>200</width><height>100</height></size>"
                    "<object><name>ship</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
                    "<xmax>50</xmax><ymax>40</ymax></bndbox></object></annotation>")
    out = os.path.join(tmp_path, "yolo")
    convert_ssdd(src, out)
    items = list_split(out, "val")
    assert [s for _, _, s in items] == ["000001"]
    b = read_yolo_labels(items[0][1], 200, 100)
    assert np.allclose(b, [[20, 10, 40, 50]], atol=1e-3)


def test_window_from_bbox(tmp_path):
    import pytest
    n = 256
    geom = make_grd_geometry(n_samples=n, n_lines=n, dt_az=1.5e-3, t0=-0.2)
    sc = make_scene((n, n), n_ships=2, with_land=False, rng=0)
    p = S1GRDProduct(write_fake_safe(str(tmp_path), sc.intensity, geom,
                                     datetime(2024, 6, 1, 5, 30), rng=1), "vv")
    # geographic box spanned by the pixel region rows 60..140, cols 80..200
    lat, lon, _ = geom.pixel_to_geo(np.array([60, 60, 140, 140.0]), np.array([80, 200, 80, 200.0]))
    win = p.window_from_bbox(lon.min(), lat.min(), lon.max(), lat.max())
    # the window must contain the region (a lat/lon box is larger than the skewed pixel box)
    assert win.r0 <= 60 and win.r1 >= 141 and win.c0 <= 80 and win.c1 >= 201
    assert win.r1 - win.r0 < 140 and win.c1 - win.c0 < 200   # but not the whole image
    # corner order of the arguments does not matter
    assert p.window_from_bbox(lon.max(), lat.max(), lon.min(), lat.min()) == win
    # a box far away is rejected
    with pytest.raises(ValueError):
        p.window_from_bbox(lon.min() + 5, lat.min() + 5, lon.max() + 5, lat.max() + 5)
