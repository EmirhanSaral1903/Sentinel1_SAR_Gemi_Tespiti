import os
from datetime import datetime, timedelta

import numpy as np

from sarship.ais import dead_reckon, load_ais_csv, match_detections_ais, positions_at
from sarship.evaluation import average_precision, iou_matrix, match_image, nms, pr_curve
from sarship.geocoding import geodesic_distance_approx


def test_dead_reckoning_distance_and_course():
    la, lo = dead_reckon(55.0, 11.0, 10.0, 90.0, 600.0)   # 10 kn east for 10 min
    d = geodesic_distance_approx(55.0, 11.0, la, lo)
    assert abs(d - 10 * 0.514444 * 600) < 1.0
    assert abs(la - 55.0) < 1e-3 and lo > 11.0


def test_ais_csv_interpolation(tmp_path):
    p = os.path.join(tmp_path, "ais.csv")
    t0 = datetime(2024, 6, 1, 5, 0, 0)
    with open(p, "w") as f:
        f.write("MMSI,BaseDateTime,LAT,LON,SOG,COG,Length,Width\n")
        f.write(f"1,{t0.isoformat()},55.0,11.0,10,0,100,20\n")
        f.write(f"1,{(t0 + timedelta(seconds=60)).isoformat()},55.01,11.0,10,0,100,20\n")
        f.write(f"2,{t0.isoformat()},56.0,12.0,0,0,50,10\n")
    tr = load_ais_csv(p)
    v = {x.mmsi: x for x in positions_at(tr, t0 + timedelta(seconds=30))}
    assert v["1"].method == "interp" and abs(v["1"].lat - 55.005) < 1e-6
    assert v["2"].method == "dead-reckoning" and v["2"].lat == 56.0


def test_hungarian_matching_with_gate():
    det_lat, det_lon = [55.0, 55.01, 55.5], [11.0, 11.0, 11.0]
    ais_lat, ais_lon = [55.0101, 55.0002], [11.0, 11.0]
    m = match_detections_ais(det_lat, det_lon, ais_lat, ais_lon, gate_m=100)
    pairs = sorted((i, j) for i, j, _ in m.pairs)
    assert pairs == [(0, 1), (1, 0)]
    assert m.unmatched_det == [2] and m.unmatched_ais == []


def test_iou_nms_and_ap():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    assert np.isclose(iou_matrix(gt[:1], gt[:1])[0, 0], 1.0)
    det = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]], float)
    sc = np.array([0.9, 0.8, 0.7, 0.1])
    keep = nms(det, sc, 0.5)
    assert list(keep) == [0, 2, 3]
    per = [match_image(det[keep], sc[keep], gt)]
    p, r, _ = pr_curve(per)
    assert np.isclose(average_precision(p, r), 1.0)
    per = [match_image(det[[3, 0]], np.array([0.9, 0.1]), gt)]   # FP ranked first
    p, r, _ = pr_curve(per)
    assert average_precision(p, r) < 0.5
