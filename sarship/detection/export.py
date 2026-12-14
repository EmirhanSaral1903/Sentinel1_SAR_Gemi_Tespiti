"""Write detections as CSV and GeoJSON (EPSG:4326)."""
from __future__ import annotations

import csv
import json
import math


def detections_to_csv(dets, path, extra=None):
    rows = [d.to_dict() for d in dets]
    if extra:
        for r, e in zip(rows, extra):
            r.update(e)
    if not rows:
        open(path, "w").close()
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        wr = csv.DictWriter(f, fieldnames=fields, restval="")
        wr.writeheader()
        wr.writerows(rows)


def detections_to_geojson(dets, path, extra=None):
    feats = []
    for i, d in enumerate(dets):
        if not (math.isfinite(d.lat) and math.isfinite(d.lon)):
            continue
        props = {k: v for k, v in d.to_dict().items() if k not in ("lat", "lon")}
        if extra:
            props.update(extra[i])
        feats.append({"type": "Feature",
                      "geometry": {"type": "Point", "coordinates": [d.lon, d.lat]},
                      "properties": props})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f, indent=1)
