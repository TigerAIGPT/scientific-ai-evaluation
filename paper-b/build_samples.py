#!/usr/bin/env python
"""Build the Paper B sample table from the Lachlan Fold Belt benchmark grids.

Frame: the Geoscience Australia AWAGS 2019 grid frame used by the source
dataset (1264 x 935 cells, 0.01 deg, EPSG:4283). Every feature raster is
sampled at master-frame cell centres by coordinate (rasters in the archive
differ by a column in places, so index-based stacking is not assumed).

Labels: a cell is positive if >= 1 porphyry occurrence point from the
source dataset's `Mineral Occurrences/porphyry.shp` falls inside it.

Outputs: data/samples.npz, data/frame_stats.json
"""
import json
import os

import numpy as np
import rasterio
import shapefile

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lachlan")  # release layout (was "../data")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

FEATURES = [
    ("dem",          "Elevation/Gravmap2019-grid-dem_geoid.tif"),
    ("mag_tmi",      "Magnetic/Magmap2019-grid-tmi-AWAGS_MAG_2019.tif"),
    ("mag_tmi_1vd",  "Magnetic/Magmap2019-grid-tmi_1vd-AWAGS_MAG_2019.tif"),
    ("mag_rtp",      "Magnetic/Magmap2019-grid-tmi_rtp-AWAGS_MAG_2019.tif"),
    ("mag_rtp_1vd",  "Magnetic/Magmap2019-grid-tmi_rtp_1vd-AWAGS_MAG_2019.tif"),
    ("mag_rtp_as",   "Magnetic/Magmap2019-grid-tmi_rtp_as-AWAGS_MAG_2019.tif"),
    ("grav_cscba",   "Gravity/Gravmap2019-grid-grv_cscba.tif"),
    ("grav_cscba_1vd", "Gravity/Gravmap2019-grid-grv_cscba_1vd.tif"),
    ("grav_cscba_tilt", "Gravity/Gravmap2019-grid-grv_cscba_tilt.tif"),
    ("grav_fa",      "Gravity/Gravmap2019-grid-grv_fa.tif"),
    ("rad_k",        "Radiometric/Radmap2019-grid-k_conc-AWAGS_RAD_2019.tif"),
    ("rad_th",       "Radiometric/Radmap2019-grid-th_conc-AWAGS_RAD_2019.tif"),
    ("rad_u",        "Radiometric/Radmap2019-grid-u_conc-AWAGS_RAD_2019.tif"),
    ("rad_thk",      "Radiometric/Radmap2019-grid-thk_ratio-AWAGS_RAD_2019.tif"),
    ("rad_uk",       "Radiometric/Radmap2019-grid-uk_ratio-AWAGS_RAD_2019.tif"),
    ("rad_uth",      "Radiometric/Radmap2019-grid-uth_ratio-AWAGS_RAD_2019.tif"),
    ("rad_u2th",     "Radiometric/Radmap2019-grid-u2th_ratio-AWAGS_RAD_2019.tif"),
    ("ast_ferric",   "Remote Sensing/Ferric_Oxide_Content.tif"),
    ("ast_aloh",     "Remote Sensing/AlOH_Group_Content.tif"),
    ("ast_silica",   "Remote Sensing/Silica_Index.tif"),
    ("ast_kaolin",   "Remote Sensing/Kaolin_Group_Index.tif"),
]
ASTER = {"ast_ferric", "ast_aloh", "ast_silica", "ast_kaolin"}
MASTER = "Magnetic/Magmap2019-grid-tmi_rtp-AWAGS_MAG_2019.tif"


def sample_raster(path, xs, ys):
    """Sample a single-band raster at coordinate arrays; nodata -> NaN.

    Vectorized: read the band once and index it with the raster's own
    inverse transform (all archive grids are north-up EPSG:4283).
    """
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(np.float64)
        inv = ~ds.transform
        nd = ds.nodata
    fx, fy = inv * (xs, ys)
    cc = np.floor(fx).astype(np.int64)
    rr = np.floor(fy).astype(np.int64)
    H, W = arr.shape
    inside = (cc >= 0) & (cc < W) & (rr >= 0) & (rr < H)
    vals = np.full(len(xs), np.nan)
    vals[inside] = arr[rr[inside], cc[inside]]
    if nd is not None:
        vals[vals == nd] = np.nan
    return vals


def main():
    with rasterio.open(os.path.join(BASE, MASTER)) as ds:
        W, H = ds.width, ds.height
        transform = ds.transform
        crs = str(ds.crs)
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    lon, lat = rasterio.transform.xy(transform, rows, cols, offset="center")
    lon = np.asarray(lon, dtype=np.float64).ravel()
    lat = np.asarray(lat, dtype=np.float64).ravel()
    rows = rows.ravel()
    cols = cols.ravel()
    print(f"master frame: {W} x {H} = {W*H} cells, crs {crs}")
    print(f"lon {lon.min():.3f}..{lon.max():.3f}  lat {lat.min():.3f}..{lat.max():.3f}")

    X = np.full((len(lon), len(FEATURES)), np.nan, dtype=np.float64)
    for j, (name, rel) in enumerate(FEATURES):
        v = sample_raster(os.path.join(BASE, rel), lon, lat)
        if name not in ASTER:
            v[v <= -9000.0] = np.nan  # float grids use -99999 / -999999 fills
        X[:, j] = v
        print(f"{name:16s} nan% = {100*np.isnan(v).mean():5.2f}")

    core_idx = [j for j, (n, _) in enumerate(FEATURES) if n not in ASTER]
    core_ok = np.all(np.isfinite(X[:, core_idx]), axis=1)
    print(f"cells with complete core (non-ASTER) stack: {core_ok.sum()} "
          f"({100*core_ok.mean():.1f}%)")
    ast_nan_frac = np.isnan(X[:, [j for j, (n, _) in enumerate(FEATURES)
                                   if n in ASTER]]).mean()
    print(f"ASTER missing fraction within core-ok cells: "
          f"{100*np.isnan(X[core_ok][:, [j for j,(n,_) in enumerate(FEATURES) if n in ASTER]]).mean():.2f}%")

    # labels
    rdr = shapefile.Reader(os.path.join(BASE, "Mineral Occurrences", "porphyry"))
    pts = np.array([s.points[0] for s in rdr.shapes()], dtype=np.float64)
    print(f"occurrence points in shapefile: {len(pts)}")
    inv = ~transform
    pcol, prow = [], []
    for px, py in pts:
        c, rr = inv * (px, py)
        pcol.append(int(np.floor(c)))
        prow.append(int(np.floor(rr)))
    pcol = np.array(pcol)
    prow = np.array(prow)
    inside = (pcol >= 0) & (pcol < W) & (prow >= 0) & (prow < H)
    print(f"points inside frame: {inside.sum()}")
    y = np.zeros(len(lon), dtype=np.uint8)
    flat_idx = prow[inside] * W + pcol[inside]
    y[flat_idx] = 1
    pos_core_ok = int((y[core_ok] == 1).sum())
    print(f"positive cells: {int(y.sum())}; positive cells with complete core stack: {pos_core_ok}")

    keep = core_ok
    np.savez_compressed(
        os.path.join(OUT_DIR, "samples.npz"),
        X=X[keep].astype(np.float32),
        y=y[keep],
        lon=lon[keep], lat=lat[keep],
        row=rows[keep], col=cols[keep],
        feature_names=np.array([n for n, _ in FEATURES]),
    )
    stats = {
        "frame": {"width": W, "height": H, "crs": crs,
                  "cell_deg": 0.01,
                  "lon_min": float(lon.min()), "lon_max": float(lon.max()),
                  "lat_min": float(lat.min()), "lat_max": float(lat.max())},
        "n_cells_total": int(len(lon)),
        "n_cells_core_complete": int(core_ok.sum()),
        "n_points_shapefile": int(len(pts)),
        "n_points_inside_frame": int(inside.sum()),
        "n_positive_cells": int(y.sum()),
        "n_positive_cells_in_sample": pos_core_ok,
        "aster_missing_frac_in_sample": float(
            np.isnan(X[core_ok][:, [j for j, (n, _) in enumerate(FEATURES)
                                     if n in ASTER]]).mean()),
        "features": [n for n, _ in FEATURES],
    }
    with open(os.path.join(OUT_DIR, "frame_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
