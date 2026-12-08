# Paper B — Data Notes

_Last updated: 2026-12-07_

## 1. Primary source attempted first: USGS Earth MRI (the dataset family cited in NIW #1 Exhibits F-4/F-6)

Exhibit F-4 of the NIW #1 filing cites one specific Earth MRI release:

- **Name**: Airborne Magnetic and Radiometric Survey, Colorado Mineral Belt, Southwest Block, 2023
- **Publisher**: U.S. Geological Survey (Geology, Geophysics, and Geochemistry Science Center); data acquired by NV5 Geospatial, Inc. / Precision GeoSurveys, Inc. / EDCON-PRJ, Inc. under USGS contract
- **DOI**: 10.5066/P1F3EHPN — https://doi.org/10.5066/P1F3EHPN
- **Landing page**: https://www.usgs.gov/data/airborne-magnetic-and-radiometric-survey-colorado-mineral-belt-southwest-block-2023
- **ScienceBase item**: 662999ccd34ea70bd5f087aa (catalog entry: https://data.usgs.gov/datacatalog/data/USGS%3A662999ccd34ea70bd5f087aa)
- **Published**: 2024-07-24. **License**: CC0 1.0 Universal (public domain).
- **Content**: flight-line and gridded magnetic + radiometric data, 28,472 line-km over a 4,719 km² irregular area, southwestern Colorado Mineral Belt (parts of Chaffee, Gunnison, Saguache, Hinsdale, Mineral, Ouray, San Miguel, San Juan, Dolores, Montezuma, La Plata Counties); flown Sep–Oct 2023, 200 m N–S line spacing, ~100 m nominal terrain clearance.
- **Files on ScienceBase** (verified from the item page, 2026-12-07): "Contractor Deliverables" zip (2.38 GB, contains the grids), contractor report PDF (4.09 MB), survey footprint + flight-line shapefiles, FGDC metadata XML. Unlike some other Earth MRI releases, the grids are **not** offered as individual GeoTIFF downloads — they are inside the 2.38 GB contractor zip.

Two further Earth MRI releases were checked as alternates:

- **Wet Mountains, Colorado, 2021** — Grauch, V.J.S., Anderson, E.D., Brown, P.J., and Allen Langhans, A.D., 2023, U.S. Geological Survey data release, https://doi.org/10.5066/P9PISI0X. Offers individual GeoTIFF grids (TMI, RTP, K, eTh, eU, ratios, ternary) and flight-line CSVs — but all hosted on ScienceBase.
- **Laramie Mountains region, Wyoming, 2024–2025** — Earth MRI-funded, USGS with Wyoming State Geological Survey (WSGS), released June 2026; grids on ScienceBase; WSGS also serves the grids through an ArcGIS MapServer (portal.wsgs.wyo.gov), but `identify` on that service returns only rendered RGB colors, not quantitative pixel values, so it cannot be used as data.

### Why the Earth MRI grids could not be used in this build (access log, 2026-12-07)

All USGS file-delivery hosts are unreachable from this workspace's network egress:

| Host | Result |
|---|---|
| www.sciencebase.gov (catalog API, item pages, file/get) | HTTP 403, "Your request was blocked." (with browser and Chrome user-agents) |
| mrdata.usgs.gov (MRDS) | HTTP 403 |
| pubs.usgs.gov | HTTP 403 |
| data.usgs.gov | HTTP 403 |
| gis.usgs.gov / webapps.usgs.gov | HTTP 403 |
| www.usgs.gov (landing pages only) | HTTP 200 — pages readable, but all file downloads route to ScienceBase |

Direct (non-proxy) egress from the workspace is unavailable (connections fail), so there is no alternate route. USGS **tabular** occurrence data (MRDS) *is* reachable through the USGS ArcGIS Online FeatureServer mirror (services.arcgis.com, "Mineral_Resources_Data_System_MRDS_Compact_Version"), but no Earth MRI grid product is mirrored there in quantitative form (checked ArcGIS Online: 138 "Earth MRI" items — inventories, footprints, story maps; the one grid service, WSGS Laramie, is render-only; the Arizona aeromagnetic ImageServer is `TilesOnly` and rejects `getSamples`).

**Conclusion**: the Earth MRI grid data is public (CC0) and downloadable in principle, but not downloadable *from this environment* in usable quantitative form after the attempts above. Per the approved plan's fallback rule, the experiment was run on a published public prospectivity benchmark instead (Section 2), and the Earth MRI substitution is documented here and in the manuscript's limitations. The evaluation protocol itself is dataset-agnostic and is written so the same comparison can be re-run on the Colorado Mineral Belt grids once a ScienceBase download route exists.

## 2. Dataset actually used: Lachlan Fold Belt porphyry Cu–Au prospectivity benchmark

- **Product**: Supplementary datasets for Heidari, E., Farahbakhsh, E., Shirmard, H., Kohlmann, F., Blevin, P., & Müller, R. D. (2025), *Machine Learning Framework for Prospectivity Mapping of Porphyry Mineralisation in New South Wales, Australia* (EarthByte, University of Sydney).
- **Record**: Zenodo record 15080948 — **DOI 10.5281/zenodo.15080948**, URL https://zenodo.org/records/15080948. **License: CC-BY-4.0** (per record metadata). Companion code: GitHub `EarthByte/MPM_Lachlan_Porphyry` v1.0.1.
- **File used**: `Datasets.zip` (245,875,074 bytes; downloaded 2026-12-07 from the record's file endpoint; 170 files, ~1.11 GB uncompressed). The companion code archive (`EarthByte/MPM_Lachlan_Porphyry-v1.0.1.zip`) was not needed.
- **Content**: a complete, published prospectivity evidential stack on one common grid frame, plus labels:
  - *Grids* (Geoscience Australia AWAGS 2019 national grids and derived products): magnetics (TMI, RTP, 1VD/0.5VD, analytic signal, enhancements, upward continuations), gravity (complete spherical Bouguer anomaly, free-air, isostatic residual, derivatives, tilt), radiometrics (K, eTh, eU concentrations and ratios, dose), a geoid DEM, and ASTER geoscience index products (ferric oxide, AlOH, silica, kaolin, etc.).
  - *Labels*: `Mineral Occurrences/porphyry.shp` — 277 porphyry occurrence records for New South Wales (GSNSW occurrence attributes: occurrence ID, deposit name, district, status, commodities), point geometry in GDA94 lon/lat.
  - *Also in the archive (not used)*: NSW geology polygons/polylines (rock units, intrusions, faults/boundaries), seismic Vs cluster boundaries, state frames.

### Grid frame, sample, and target

- **Frame**: 1264 × 935 cells at 0.01° (≈1 km), CRS EPSG:4283 (GDA94); extent lon 141.005–153.635 °E, lat 37.502–28.162 °S (the New South Wales AWAGS frame). Individual rasters differ by at most one column, so every layer was sampled at master-frame cell centres through its own inverse affine transform (no index stacking assumed).
- **Sample**: cells with a complete 17-layer core stack (magnetics + gravity + radiometrics + DEM; nodata fills −99999/−999999 removed): **741,238 cells** (62.7 % of the frame; the remainder is ocean / outside-NSW / unsurveyed). The 4 ASTER layers are missing in only 0.15 % of sampled cells and are median-imputed within each training fold.
- **Target**: a cell is positive if ≥ 1 of the 277 occurrence points falls inside it → **203 positive cells** (prevalence 0.027 %). All 277 points fall inside the frame, and all 203 positive cells have complete core data.
- **Features (21)**: `dem`; magnetics `mag_tmi`, `mag_tmi_1vd`, `mag_rtp`, `mag_rtp_1vd`, `mag_rtp_as`; gravity `grav_cscba`, `grav_cscba_1vd`, `grav_cscba_tilt`, `grav_fa`; radiometrics `rad_k`, `rad_th`, `rad_u`, `rad_thk`, `rad_uk`, `rad_uth`, `rad_u2th`; ASTER `ast_ferric`, `ast_aloh`, `ast_silica`, `ast_kaolin`. All are as-published grid products (including published derivatives/ratios); no additional feature engineering.

### Why this substitution is sound

The paper's claim is about evaluation methodology, not about any one terrane: it needs (i) genuinely spatial, autocorrelated predictors, (ii) clustered point labels, and (iii) a standard prospectivity workflow to re-evaluate. This benchmark provides all three with published provenance and an open licence, and it is itself a peer-reviewed prospectivity study whose evaluation protocol can be contrasted with spatially explicit alternatives. The manuscript states the substitution and its reason (the Section 1 access log) openly, and frames the Earth MRI case as the motivating US example rather than the experimental subject. The protocol is written to be re-runnable on the Colorado Mineral Belt grids (Section 1) once a ScienceBase download route exists.
