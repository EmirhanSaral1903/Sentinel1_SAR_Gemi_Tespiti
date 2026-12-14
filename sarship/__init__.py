"""sarship: Sentinel-1 SAR ship detection toolkit.

Modules
-------
io            Sentinel-1 GRD (SAFE) reader: annotation, calibration and noise LUTs.
preprocessing Radiometric calibration, speckle filters (Boxcar, Lee, Refined Lee), land masking.
cfar          CA-, OS- and K-distribution CFAR detectors written from scratch (NumPy + C++).
detection     Clustering of detection masks into ship objects.
deep          YOLO dataset preparation (SSDD / HRSID) and inference helpers.
evaluation    ROC, FROC, PR curves, AP and object matching.
geocoding     Orbit interpolation and rigorous range-Doppler geocoding on the WGS84 ellipsoid.
ais           AIS loading, interpolation to image time and detection-AIS association.
focusing      Raw SAR point-target simulation and Range-Doppler Algorithm focusing.
simulation    Synthetic SAR sea scenes (K-distributed clutter, ships, land) with ground truth.
"""

__version__ = "0.1.0"
