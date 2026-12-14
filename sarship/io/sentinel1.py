"""Sentinel-1 GRD (SAFE) reader.

Reads the product annotation (timing, orbit, coordinate conversion, geolocation grid),
the calibration LUTs (sigma0 / beta0 / gamma) and thermal noise LUTs (both the pre-IPF
2.9 ``noiseVectorList`` format and the newer range + azimuth noise vectors), and the
measurement GeoTIFF (whole image or a window).

Usage
-----
>>> p = S1GRDProduct("S1A_IW_GRDH_1SDV_....SAFE", pol="vv")
>>> dn = p.read_dn(window=(0, 2000, 0, 3000))          # rows, cols
>>> sigma0 = p.calibrate(dn, window=(0, 2000, 0, 3000))  # see preprocessing.calibration
>>> geom = p.geometry()                                  # rigorous range-Doppler geocoder
"""
from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from ..geocoding import GroundRangeModel, Orbit, SARGeometry, TiePointGrid
from ..geocoding.range_doppler import C_LIGHT


def _t(s: str) -> datetime:
    return datetime.fromisoformat(s.strip().replace("Z", ""))


def _floats(s: str) -> np.ndarray:
    return np.array(s.split(), dtype=np.float64)


@dataclass
class Window:
    r0: int
    r1: int
    c0: int
    c1: int

    @classmethod
    def from_any(cls, w, shape):
        if w is None:
            return cls(0, shape[0], 0, shape[1])
        if isinstance(w, Window):
            return w
        return cls(*[int(v) for v in w])

    @property
    def shape(self):
        return (self.r1 - self.r0, self.c1 - self.c0)


def lut_on_window(lines, pixel_lists, value_lists, win: Window) -> np.ndarray:
    """Bilinearly interpolate a sparse S1 LUT (vectors at given lines) onto a window."""
    cols = np.arange(win.c0, win.c1, dtype=np.float64)
    rows = np.arange(win.r0, win.r1, dtype=np.float64)
    lines = np.asarray(lines, dtype=np.float64)
    per_line = np.stack([np.interp(cols, px, val) for px, val in zip(pixel_lists, value_lists)])
    if len(lines) == 1:
        return np.repeat(per_line, len(rows), axis=0)
    i = np.clip(np.searchsorted(lines, rows) - 1, 0, len(lines) - 2)
    w = np.clip((rows - lines[i]) / (lines[i + 1] - lines[i]), 0.0, 1.0)[:, None]
    return (1.0 - w) * per_line[i] + w * per_line[i + 1]


class S1GRDProduct:
    def __init__(self, safe_dir: str, pol: str = "vv"):
        self.safe_dir = safe_dir
        self.pol = pol.lower()
        self.annotation_file = self._find("annotation", "s1*-grd-%s-*.xml" % self.pol)
        self.calibration_file = self._find(os.path.join("annotation", "calibration"),
                                           "calibration-s1*-grd-%s-*.xml" % self.pol)
        self.noise_file = self._find(os.path.join("annotation", "calibration"),
                                     "noise-s1*-grd-%s-*.xml" % self.pol)
        tiffs = glob.glob(os.path.join(safe_dir, "measurement", "s1*-grd-%s-*.tif*" % self.pol))
        self.measurement_file = tiffs[0] if tiffs else None
        self._parse_annotation()

    def _find(self, sub, pattern):
        hits = sorted(glob.glob(os.path.join(self.safe_dir, sub, pattern)))
        if not hits:
            raise FileNotFoundError(f"{pattern} not found in {os.path.join(self.safe_dir, sub)}")
        return hits[0]

    # ------------------------------------------------------------ annotation
    def _parse_annotation(self):
        root = ET.parse(self.annotation_file).getroot()
        info = root.find("imageAnnotation/imageInformation")
        prod = root.find("generalAnnotation/productInformation")
        self.first_line_time = _t(info.findtext("productFirstLineUtcTime"))
        self.last_line_time = _t(info.findtext("productLastLineUtcTime"))
        self.azimuth_time_interval = float(info.findtext("azimuthTimeInterval"))
        self.range_pixel_spacing = float(info.findtext("rangePixelSpacing"))
        self.azimuth_pixel_spacing = float(info.findtext("azimuthPixelSpacing"))
        self.n_samples = int(info.findtext("numberOfSamples"))
        self.n_lines = int(info.findtext("numberOfLines"))
        self.slant_range_time = float(info.findtext("slantRangeTime"))
        self.incidence_mid = float(info.findtext("incidenceAngleMidSwath"))
        self.radar_frequency = float(prod.findtext("radarFrequency"))
        self.pass_direction = prod.findtext("pass")
        self.wavelength = C_LIGHT / self.radar_frequency
        self.ref_time = self.first_line_time

        orbits = root.findall("generalAnnotation/orbitList/orbit")
        self.orbit_times = np.array([self._sec(o.findtext("time")) for o in orbits])
        self.orbit_pos = np.array([[float(o.findtext(f"position/{a}")) for a in "xyz"] for o in orbits])
        self.orbit_vel = np.array([[float(o.findtext(f"velocity/{a}")) for a in "xyz"] for o in orbits])

        cc = root.findall("coordinateConversion/coordinateConversionList/coordinateConversion")
        self.cc_times = np.array([self._sec(c.findtext("azimuthTime")) for c in cc])
        self.cc_sr0 = np.array([float(c.findtext("sr0")) for c in cc])
        self.cc_gr0 = np.array([float(c.findtext("gr0")) for c in cc])
        self.cc_srgr = np.array([_floats(c.findtext("srgrCoefficients")) for c in cc])
        self.cc_grsr = np.array([_floats(c.findtext("grsrCoefficients")) for c in cc])

        gp = root.findall("geolocationGrid/geolocationGridPointList/geolocationGridPoint")
        self.gg_line = np.array([float(g.findtext("line")) for g in gp])
        self.gg_pixel = np.array([float(g.findtext("pixel")) for g in gp])
        self.gg_lat = np.array([float(g.findtext("latitude")) for g in gp])
        self.gg_lon = np.array([float(g.findtext("longitude")) for g in gp])
        self.gg_h = np.array([float(g.findtext("height")) for g in gp])
        self.gg_inc = np.array([float(g.findtext("incidenceAngle")) for g in gp])

    def _sec(self, s: str) -> float:
        return (_t(s) - self.ref_time).total_seconds() if hasattr(self, "ref_time") else 0.0

    @property
    def shape(self):
        return (self.n_lines, self.n_samples)

    def line_time(self, line):
        return np.asarray(line, dtype=np.float64) * self.azimuth_time_interval

    # ------------------------------------------------------------ geometry
    def geometry(self) -> SARGeometry:
        orbit = Orbit(self.orbit_times, self.orbit_pos, self.orbit_vel)
        rm = GroundRangeModel(self.cc_times, self.cc_gr0, self.cc_srgr, self.cc_sr0,
                              self.cc_grsr, self.range_pixel_spacing)
        return SARGeometry(orbit=orbit, t0=0.0, dt_az=self.azimuth_time_interval,
                           range_model=rm, wavelength=self.wavelength)

    def window_from_bbox(self, lon0, lat0, lon1, lat1, margin_px=0, n_edge=9) -> Window:
        """Pixel window covering a lon/lat box (rigorous inverse geocoding of points along
        the box edges, since a geographic box is not a rectangle in radar geometry).
        The result is clipped to the image; raises ValueError if the box misses the image."""
        lo0, lo1 = sorted((float(lon0), float(lon1)))
        la0, la1 = sorted((float(lat0), float(lat1)))
        s = np.linspace(0.0, 1.0, n_edge)
        lons = np.concatenate([lo0 + s * (lo1 - lo0), np.full(n_edge, lo1),
                               lo1 - s * (lo1 - lo0), np.full(n_edge, lo0)])
        lats = np.concatenate([np.full(n_edge, la0), la0 + s * (la1 - la0),
                               np.full(n_edge, la1), la1 - s * (la1 - la0)])
        line, sample = self.geometry().geo_to_pixel(lats, lons, 0.0)
        r0 = int(np.floor(line.min())) - margin_px
        r1 = int(np.ceil(line.max())) + 1 + margin_px
        c0 = int(np.floor(sample.min())) - margin_px
        c1 = int(np.ceil(sample.max())) + 1 + margin_px
        win = Window(max(r0, 0), min(r1, self.n_lines), max(c0, 0), min(c1, self.n_samples))
        if win.r0 >= win.r1 or win.c0 >= win.c1:
            raise ValueError(f"bbox ({lo0}, {la0}, {lo1}, {la1}) does not overlap the image "
                             f"(pixel extent rows {r0}..{r1}, cols {c0}..{c1}, image {self.shape})")
        return win

    def tiepoints(self) -> TiePointGrid:
        return TiePointGrid(self.gg_line, self.gg_pixel, self.gg_lat, self.gg_lon, self.gg_h)

    def incidence_angle(self, win=None) -> np.ndarray:
        win = Window.from_any(win, self.shape)
        lines = np.unique(self.gg_line)
        pix_lists, val_lists = [], []
        for ln in lines:
            m = self.gg_line == ln
            o = np.argsort(self.gg_pixel[m])
            pix_lists.append(self.gg_pixel[m][o])
            val_lists.append(self.gg_inc[m][o])
        return lut_on_window(lines, pix_lists, val_lists, win)

    # ------------------------------------------------------------ pixels
    def read_dn(self, window=None) -> np.ndarray:
        if self.measurement_file is None:
            raise FileNotFoundError("measurement GeoTIFF missing")
        win = Window.from_any(window, self.shape)
        try:
            import tifffile
            try:
                mm = tifffile.memmap(self.measurement_file, mode="r")
                return np.asarray(mm[win.r0:win.r1, win.c0:win.c1], dtype=np.float32)
            except Exception:
                img = tifffile.imread(self.measurement_file)
                return np.asarray(img[win.r0:win.r1, win.c0:win.c1], dtype=np.float32)
        except ImportError:
            import rasterio
            from rasterio.windows import Window as RW
            with rasterio.open(self.measurement_file) as ds:
                return ds.read(1, window=RW(win.c0, win.r0, win.shape[1], win.shape[0])).astype(np.float32)

    # ------------------------------------------------------------ calibration
    def calibration_lut(self, kind: str = "sigmaNought", window=None) -> np.ndarray:
        win = Window.from_any(window, self.shape)
        root = ET.parse(self.calibration_file).getroot()
        vecs = root.findall("calibrationVectorList/calibrationVector")
        lines = [int(v.findtext("line")) for v in vecs]
        pix = [_floats(v.findtext("pixel")) for v in vecs]
        val = [_floats(v.findtext(kind)) for v in vecs]
        return lut_on_window(lines, pix, val, win)

    def noise_lut(self, window=None) -> np.ndarray:
        win = Window.from_any(window, self.shape)
        root = ET.parse(self.noise_file).getroot()
        rv = root.findall("noiseRangeVectorList/noiseRangeVector")
        if rv:
            lines = [int(v.findtext("line")) for v in rv]
            pix = [_floats(v.findtext("pixel")) for v in rv]
            val = [_floats(v.findtext("noiseRangeLut")) for v in rv]
            noise = lut_on_window(lines, pix, val, win)
            az = np.ones(win.shape)
            for v in root.findall("noiseAzimuthVectorList/noiseAzimuthVector"):
                fl, ll = int(v.findtext("firstAzimuthLine")), int(v.findtext("lastAzimuthLine"))
                fr, lr = int(v.findtext("firstRangeSample")), int(v.findtext("lastRangeSample"))
                r0, r1 = max(fl, win.r0), min(ll + 1, win.r1)
                c0, c1 = max(fr, win.c0), min(lr + 1, win.c1)
                if r0 >= r1 or c0 >= c1:
                    continue
                al = _floats(v.findtext("line"))
                alut = _floats(v.findtext("noiseAzimuthLut"))
                prof = np.interp(np.arange(r0, r1), al, alut) if al.size > 1 else np.full(r1 - r0, alut[0])
                az[r0 - win.r0:r1 - win.r0, c0 - win.c0:c1 - win.c0] = prof[:, None]
            return noise * az
        ov = root.findall("noiseVectorList/noiseVector")  # IPF < 2.9
        lines = [int(v.findtext("line")) for v in ov]
        pix = [_floats(v.findtext("pixel")) for v in ov]
        val = [_floats(v.findtext("noiseLut")) for v in ov]
        return lut_on_window(lines, pix, val, win)

    def calibrate(self, dn: np.ndarray, window=None, kind="sigmaNought", denoise=True):
        from ..preprocessing.calibration import radiometric_calibration
        a = self.calibration_lut(kind, window)
        noise = self.noise_lut(window) if denoise else None
        return radiometric_calibration(dn, a, noise)
