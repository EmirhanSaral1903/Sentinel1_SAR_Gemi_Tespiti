"""Write a miniature but format-faithful Sentinel-1 GRD SAFE product from a synthetic scene.

Lets the real-data pipeline (reader, calibration, noise removal, geocoding, AIS) be tested
end-to-end without downloading a 1 GB product. Contains:
    annotation/s1a-iw-grd-vv-*.xml           (timing, orbit, coordinateConversion, geolocationGrid)
    annotation/calibration/calibration-*.xml (sigmaNought / betaNought / gamma / dn LUTs)
    annotation/calibration/noise-*.xml       (IPF >= 2.9 range + azimuth noise vectors)
    measurement/s1a-iw-grd-vv-*.tiff         (uint16 DN)
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np

from ..geocoding.range_doppler import C_LIGHT

STEM = "s1a-iw-grd-vv-20240601t053000-20240601t053002-000000-000000-001"


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")


def _vec(a, fmt="%.6e"):
    return " ".join(fmt % v for v in a)


def write_fake_safe(out_dir, sigma0, geometry, ref_time: datetime, cal_const=450.0,
                    noise_level=60.0, rng=None):
    """sigma0: (lines, samples) linear; geometry: SARGeometry with GroundRangeModel whose
    times are seconds relative to ``ref_time``. Returns the SAFE path."""
    import tifffile
    rng = np.random.default_rng(rng)
    n_lines, n_samples = sigma0.shape
    safe = os.path.join(out_dir, "S1A_IW_GRDH_1SDV_20240601T053000_FAKE.SAFE")
    os.makedirs(os.path.join(safe, "annotation", "calibration"), exist_ok=True)
    os.makedirs(os.path.join(safe, "measurement"), exist_ok=True)
    first = ref_time + timedelta(seconds=geometry.t0)
    last = first + timedelta(seconds=(n_lines - 1) * geometry.dt_az)
    rm = geometry.range_model
    orb = geometry.orbit

    # ---------------- calibration and noise LUTs
    cal_lines = np.unique(np.r_[np.arange(0, n_lines, 100), n_lines - 1])
    cal_pix = np.unique(np.r_[np.arange(0, n_samples, 40), n_samples - 1])
    A = cal_const * (1.0 + 0.1 * cal_pix / n_samples)            # mild range dependence
    noise_r = noise_level * (1.0 + 0.5 * np.cos(np.pi * cal_pix / n_samples))
    az_lines = np.arange(0, n_lines, 50)
    noise_az = 1.0 + 0.05 * np.sin(az_lines / 300.0)
    A_full = np.interp(np.arange(n_samples), cal_pix, A)[None, :]
    nr_full = np.interp(np.arange(n_samples), cal_pix, noise_r)[None, :]
    na_full = np.interp(np.arange(n_lines), az_lines, noise_az)[:, None]
    power = sigma0 * A_full ** 2 + nr_full * na_full
    dn = np.sqrt(power * rng.uniform(0.999, 1.001, power.shape))
    dn = np.clip(np.round(dn), 1, 65535).astype(np.uint16)
    tifffile.imwrite(os.path.join(safe, "measurement", STEM + ".tiff"), dn)

    def cal_vec(line):
        t = first + timedelta(seconds=line * geometry.dt_az)
        return (f"<calibrationVector><azimuthTime>{_iso(t)}</azimuthTime><line>{line}</line>"
                f"<pixel count=\"{len(cal_pix)}\">{_vec(cal_pix, '%d')}</pixel>"
                f"<sigmaNought count=\"{len(A)}\">{_vec(A)}</sigmaNought>"
                f"<betaNought count=\"{len(A)}\">{_vec(A)}</betaNought>"
                f"<gamma count=\"{len(A)}\">{_vec(A)}</gamma>"
                f"<dn count=\"{len(A)}\">{_vec(A)}</dn></calibrationVector>")
    with open(os.path.join(safe, "annotation", "calibration", "calibration-" + STEM + ".xml"), "w") as f:
        f.write("<?xml version=\"1.0\"?><calibration><calibrationVectorList count=\"%d\">%s"
                "</calibrationVectorList></calibration>" % (len(cal_lines), "".join(cal_vec(l) for l in cal_lines)))

    def noise_vec(line):
        t = first + timedelta(seconds=line * geometry.dt_az)
        return (f"<noiseRangeVector><azimuthTime>{_iso(t)}</azimuthTime><line>{line}</line>"
                f"<pixel count=\"{len(cal_pix)}\">{_vec(cal_pix, '%d')}</pixel>"
                f"<noiseRangeLut count=\"{len(noise_r)}\">{_vec(noise_r)}</noiseRangeLut></noiseRangeVector>")
    az_vec = (f"<noiseAzimuthVector><swath>IW1</swath><firstAzimuthLine>0</firstAzimuthLine>"
              f"<firstRangeSample>0</firstRangeSample><lastAzimuthLine>{n_lines - 1}</lastAzimuthLine>"
              f"<lastRangeSample>{n_samples - 1}</lastRangeSample>"
              f"<line count=\"{len(az_lines)}\">{_vec(az_lines, '%d')}</line>"
              f"<noiseAzimuthLut count=\"{len(noise_az)}\">{_vec(noise_az)}</noiseAzimuthLut></noiseAzimuthVector>")
    with open(os.path.join(safe, "annotation", "calibration", "noise-" + STEM + ".xml"), "w") as f:
        f.write("<?xml version=\"1.0\"?><noise><noiseRangeVectorList count=\"%d\">%s</noiseRangeVectorList>"
                "<noiseAzimuthVectorList count=\"1\">%s</noiseAzimuthVectorList></noise>"
                % (len(cal_lines), "".join(noise_vec(l) for l in cal_lines), az_vec))

    # ---------------- product annotation
    orbits = "".join(
        f"<orbit><time>{_iso(ref_time + timedelta(seconds=float(t)))}</time><frame>Earth Fixed</frame>"
        f"<position><x>{p[0]:.6f}</x><y>{p[1]:.6f}</y><z>{p[2]:.6f}</z></position>"
        f"<velocity><x>{v[0]:.9f}</x><y>{v[1]:.9f}</y><z>{v[2]:.9f}</z></velocity></orbit>"
        for t, p, v in zip(orb.times, orb.positions, orb.velocities))
    ccs = "".join(
        f"<coordinateConversion><azimuthTime>{_iso(ref_time + timedelta(seconds=float(t)))}</azimuthTime>"
        f"<slantRangeTime>{2 * sr0 / C_LIGHT:.12e}</slantRangeTime><sr0>{sr0:.6f}</sr0>"
        f"<srgrCoefficients count=\"{len(c1)}\">{_vec(c1, '%.15e')}</srgrCoefficients>"
        f"<gr0>{gr0:.6f}</gr0><grsrCoefficients count=\"{len(c2)}\">{_vec(c2, '%.15e')}</grsrCoefficients>"
        f"</coordinateConversion>"
        for t, sr0, c1, gr0, c2 in zip(rm.times, rm.sr0, rm.srgr, rm.gr0, rm.grsr))
    gl = np.linspace(0, n_lines - 1, 6)
    gp = np.linspace(0, n_samples - 1, 11)
    L, P = np.meshgrid(gl, gp, indexing="ij")
    lat, lon, h = geometry.pixel_to_geo(L, P)
    p_ecef = geometry.pixel_to_ecef(L, P)
    s, _, _ = geometry.satellite_state(L.ravel())
    los = (p_ecef.reshape(-1, 3) - s)
    up = p_ecef.reshape(-1, 3) / np.linalg.norm(p_ecef.reshape(-1, 3), axis=1, keepdims=True)
    inc = np.degrees(np.arccos(np.einsum("ij,ij->i", -los / np.linalg.norm(los, axis=1, keepdims=True), up)))
    grid = ""
    for k, (li, pi, la, lo, hh, ia) in enumerate(zip(L.ravel(), P.ravel(), lat.ravel(), lon.ravel(),
                                                      h.ravel(), inc)):
        t = first + timedelta(seconds=li * geometry.dt_az)
        r = rm.slant_range(pi, geometry.t0 + li * geometry.dt_az)
        grid += (f"<geolocationGridPoint><azimuthTime>{_iso(t)}</azimuthTime>"
                 f"<slantRangeTime>{2 * float(r) / C_LIGHT:.12e}</slantRangeTime><line>{int(li)}</line>"
                 f"<pixel>{int(pi)}</pixel><latitude>{la:.10f}</latitude><longitude>{lo:.10f}</longitude>"
                 f"<height>{hh:.6f}</height><incidenceAngle>{ia:.6f}</incidenceAngle>"
                 f"<elevationAngle>0</elevationAngle></geolocationGridPoint>")
    sr_first = float(rm.slant_range(0.0, geometry.t0))
    ann = (
        "<?xml version=\"1.0\"?><product><adsHeader><polarisation>VV</polarisation></adsHeader>"
        "<generalAnnotation><productInformation><pass>Descending</pass>"
        f"<radarFrequency>{C_LIGHT / geometry.wavelength:.6e}</radarFrequency></productInformation>"
        f"<orbitList count=\"{len(orb.times)}\">{orbits}</orbitList></generalAnnotation>"
        "<imageAnnotation><imageInformation>"
        f"<productFirstLineUtcTime>{_iso(first)}</productFirstLineUtcTime>"
        f"<productLastLineUtcTime>{_iso(last)}</productLastLineUtcTime>"
        f"<azimuthTimeInterval>{geometry.dt_az:.12e}</azimuthTimeInterval>"
        f"<rangePixelSpacing>{rm.pixel_spacing:.6f}</rangePixelSpacing>"
        f"<azimuthPixelSpacing>{rm.pixel_spacing:.6f}</azimuthPixelSpacing>"
        f"<numberOfSamples>{n_samples}</numberOfSamples><numberOfLines>{n_lines}</numberOfLines>"
        f"<slantRangeTime>{2 * sr_first / C_LIGHT:.12e}</slantRangeTime>"
        f"<incidenceAngleMidSwath>{float(np.median(inc)):.6f}</incidenceAngleMidSwath>"
        "</imageInformation></imageAnnotation>"
        f"<coordinateConversion><coordinateConversionList count=\"{len(rm.times)}\">{ccs}"
        "</coordinateConversionList></coordinateConversion>"
        f"<geolocationGrid><geolocationGridPointList count=\"{L.size}\">{grid}"
        "</geolocationGridPointList></geolocationGrid></product>")
    with open(os.path.join(safe, "annotation", STEM + ".xml"), "w") as f:
        f.write(ann)
    return safe
