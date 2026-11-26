# Gamma-ray spectrometry demo datasets

Three study areas for testing the gamma-ray processing and ML geological-mapping app.

| Area | Gamma data | Geology | CRS | Extent | Points / lines |
|---|---|---|---|---|---|
| `ireland_donegal` | **Real** airborne line data (Tellus A4, 2017) | GSI 1:100k bedrock | EPSG:2157 (IRENET95 / Irish Transverse Mercator) | 40 x 40 km | 4,791 / 90 (thinned from 114,011 / 270) |
| `usgs_ironton_missouri` | **Real** airborne line data (USGS Ironton, 2016) | USGS SGMC / Missouri 1:500k | EPSG:32615 (WGS 84 / UTM 15N) | 40 x 40 km | 4,909 / 67 (thinned from 75,868 / 146 incl. 13 tie lines) |
| `curnamona_mt_painter` | **SYNTHETIC** lines sampled from gridded data | GA 1:1M surface geology | EPSG:28354 (GDA94 / MGA zone 54) | 45 x 50 km box, 678 km² irregular data outline | 4,555 / 125 (thinned from 53,986 / 249) |

Every area has the same layout:

```
<area>/raw/        original downloads (one sub-folder per source; untouched)
<area>/processed/  gamma.csv, geology.shp (= the TRUE map of the test cases), dem.tif, faults.shp (+ bonus/)
<area>/cases/      the test case: ORIGINAL map with all four error types + answer keys (see below)
<area>/project/    the ready GammaRay Studio project <area>.grs.json (= the test case)
```

## Test case (`<area>/cases/`, built by `_scripts/make_cases.py`)

The published geological map (`processed/geology.shp`) is taken as the **true map**. ONE **original (preliminary)
map** per area is derived from it with **all four error types at the same time**, as in a real preliminary map. The
refinement is run on the original map + the survey and scored against the true map
(`python/tools/benchmark_geomap.py --case combined`; results in `docs/basis/10_method_validation.md`).

| Error | Original map (`geology_original`, `faults`) | Answer key layer (`answer_key/`) | Share of the area (Ironton / Donegal / Mt Painter) |
|---|---|---|---|
| 3 — boundaries recorded incorrectly (**the most frequent error**) | contacts displaced by a smooth random field (≤ 1.7 / 2.4 / 1.7 km, correlation 4 km), units < 0.2 km² lost; also the contacts along missing or displaced faults (error 4) | `ANSWER_KEY_3_boundary_errors` (`cause`: contact displaced / fault missing or displaced) | 20 / 17 / 17 % (2 / 2 / 1 % along faults) |
| 1 — lithological contacts not confirmed | low ground (−TPI) mapped as `Q3-Q4 sediments`; the bedrock contacts below are unknown | `ANSWER_KEY_1_cover_areas` | 11 / 11 / 11 % |
| 2 — lithology recorded incorrectly (rare) | a few whole polygons carry a wrong, usually neighbouring, unit | `ANSWER_KEY_2_mislabelled_polygons` (`true_unit`, `recorded`) | 4 / 4 / 4 % |
| 4 — faults missing or displaced | ≈ 50 % of the fault traces (≥ 1 km) missing — the units are drawn continuous across them (no offset / juxtaposition within 600 m); ≈ 30 % of the others displaced by 300–600 m — the contact along the fault moves with it | `ANSWER_KEY_4_fault_errors` (`error`: missing fault / displaced fault, true position) | 71 / 58 / 29 missing, 15 / 10 / 7 displaced |
| **Original map vs true map** | **overall accuracy 0.66 / 0.68 / 0.66** (target 60–70 %) | | |

**Ground survey** (`ground_survey.shp`, visible in the project; `_scripts/make_ground_survey.py`): 50–100 field
observations from the TRUE map — `type` = lithology (unit at an outcrop), contact (`unit` | `unit_b`, strike in
`azimuth`) or fault (strike) — with 15 m GPS error. Inside the Q3–Q4 cover most outcrops show only the sediments; contacts
and faults are not observed under cover; fault points are taken from all true faults, also the missing ones. The
points are independent of the validation check points.

| Area | Points | lithology | contact | fault | outcrops in cover recording only sediments |
|---|---|---|---|---|---|
| Ironton | 80 | 54 | 15 | 11 | see cases.json |
| Donegal | 80 | 54 | 15 | 11 | see cases.json |
| Mt Painter | 60 | 41 | 11 | 8 | see cases.json |

Files: `geology_original.shp`, `faults_original.shp`, `field_checkpoints.shp` (25 stratified random points per unit
of the true map, field `lithology` — stand-in for field observations), `answer_key/*.shp` (no overlaps: the cover
hides what is below it; a mislabelled polygon is not also counted as a boundary error), `cases.json` (parameters and
statistics). All contacts are smooth vector lines.

The demo project (`Project ▸ Open demo project ▸ <area>`) shows the survey, DEM, `geology_original` and `faults`;
the true map (`geology_TRUE (reference for validation)`), the true faults, the check points and the four answer keys
are included but hidden — use them only for validation.

Common conventions for `processed/` (every layer of an area is in the same CRS):

* **gamma.csv** columns: `number,x,y,z,TC,U,Th,K,line`
  * `number` is a sequential point id (1..N), in original along-line/flight order.
  * `x,y` are projected metres (CRS in the table above).
  * `z` is the **ground elevation in metres** (not survey altitude). For the real surveys it is computed as aircraft GPS height minus radar altimeter clearance. For Curnamona it is sampled from dem.tif.
  * `TC` is the **air-absorbed dose rate in nGy/h** in all three areas. It is not raw total-count cps.
  * `U` is in ppm eU, `Th` is in ppm eTh, `K` is in %.
  * `line` is the flight-line id as a string.
  * Rows with any missing value were dropped.
  * **Thinned to about 5,000 points per area** (light demo data) with `gamma.survey.thin_survey`: every L-th
    survey line and every P-th station along the kept lines, so that the line structure is kept and the
    across- and along-line spacings stay comparable; tie lines dropped. Ironton: every 2nd line × 7th
    station (≈ 600 × 530 m); Donegal: every 3rd line × 8th station (≈ 600 × 490 m); Mt Painter: every
    2nd line × 6th station (400 × 360 m). Details: `_scripts/thinning_log.json`. The full-resolution
    data are in `raw/` and can be rebuilt with `_scripts/process_areas.py`.
  * Negative values in the real surveys are kept as delivered, since they are a normal result of spectral stripping.
* **geology.shp** is clipped to the area. Its fields are:
  * `UNIT`: unit/formation name. This is the clean unit text field.
  * `CODE`: map code.
  * `ROCKTYPE`: lithology.
  * `LITHGRP`: a simplified lithology group, recommended as the ML class label where `UNIT` has too many classes.
  * `AGE`.
* **dem.tif** is Copernicus GLO-30 DSM, reprojected (bilinear) to a 30 m grid in the area CRS. It is float32 with nodata -9999.
* **faults.shp** is a bonus layer: fault / structure lines from the same geological source.

Scripts are in `_scripts/`:
* `parse_geosoft_xyz.py` parses Geosoft XYZ.
* `process_areas.py` builds all the `processed/` folders.
* `make_cases.py` builds the test case in `cases/`; `python/tools/make_demo_projects.py` the projects.
* `process_log.json` holds per-area statistics, including the area of each geology unit.

---

## 1. ireland_donegal — Tellus A4, County Donegal (real line data)

* **Extent (ITM, EPSG:2157):** x 570000–610000, y 895000–935000. This covers the Main Donegal, Thorr, Rosses, Trawenagh Bay and Ardara granites and the Dalradian metasediments. The NW corner includes sea (Gweebarra Bay / Gweedore coast).
* **Gamma source:** GSI Tellus airborne radiometric data, block A4 (Sander Geophysics 2017; 60 m nominal clearance, 200 m line spacing, 1 Hz ≈ 70 m sampling, NNW–SSE flight lines (bearing ≈165°)).
  * Download: <https://gsi.geodata.gov.ie/downloads/Tellus/2018/RAD_A4_2017_XYZ_WEB.zip>, listed on <https://gsi.ie/data-and-maps/geophysics/>.
  * File `raw/tellus_a4_rad/RAD_A4_2017_WEB.XYZ` (281,582 points for the whole block). The channel descriptions are in `RAD_A4_2017_ReadMe.txt`.
* **Field mapping:**
  * `x,y` = `ITM_X, ITM_Y`
  * `z` = `MSLHGT − CLEAR` (ground elevation, m above MSL; median clearance 78 m)
  * `TC` = `E_DOSE` (nGy/h)
  * `U` = `C_URA_M` (ppm, micro-levelled)
  * `Th` = `C_THO` (ppm)
  * `K` = `C_POT` (%)
  * `line` = XYZ `Line` header, e.g. `4250` or `4124.10`. The `.10` suffix marks a re-flown line segment.
  * 8,458 points inside the box were dropped for missing channel values, mostly at line ends.
  * Alternatives in the raw file: `C_TOT_M` is corrected total count in cps; the `*L` channels are clipped at ≥0.
* **Geology:** GSI Bedrock Geology 1:100,000 (`IE_GSI_Bedrock_Geology_100K_IE26_ITM_MS`), joined to the GSI lexicon for `ROCKTYPE` and `AGE` (= SYSTEM).
  * Download: <https://gsi.geodata.gov.ie/downloads/Bedrock/Data/IE_GSI_Bedrock_Geology_Datasets_100K_IE26_ITM.zip>, listed on <https://gsi.ie/data-and-maps/bedrock/>.
  * There are **57 `UNIT` values** (1,113 polygons). Use **`LITHGRP` (7 classes)** for classification:

    | LITHGRP | km² |
    |---|---|
    | Granite | 620 |
    | Schist / pelite | 311 |
    | Quartzite | 218 |
    | Marble / calcareous schist | 91 |
    | Intermediate intrusive (Ardara, appinite) | 67 |
    | Psammite | 55 |
    | Other | 2 |

  * The largest units are Main Donegal Granite, Thorr Granite, Termon Fm, Ards Quartzite, Sessiagh-Clonmass Fm, and the Falcarragh pelites.
* **Bonus:** `faults.shp` has 155 fault lines from `IE_GSI_Geological_Lines_100K`.
* **DEM:** Copernicus GLO-30 tiles N54/N55 × W008/W009 (s3 bucket `copernicus-dem-30m`). It is 1334 × 1334 px at 30 m. The survey-derived `z` agrees with it to within about 1 m (IQR).
* **Licence:** CC BY 4.0. Required attribution: *"Contains Irish Public Sector Data (Geological Survey Ireland) licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) licence."*
* **Caveats:**
  * About 12 % of the points (≈14k) fall over sea or loughs, outside the geology polygons. They have z ≈ 0 and dose ≈ 1 nGy/h. Mask them out, for example by a point-in-polygon test against geology.shp.
  * The heavy peat cover in Donegal attenuates the signal, so the overall level is low (median K 0.39 %, eTh 1.5 ppm).

## 2. usgs_ironton_missouri — St. Francois Mountains, SE Missouri (real line data)

* **Extent (UTM 15N, EPSG:32615):** x 695000–735000, y 4145000–4185000. This covers the Mesoproterozoic rhyolites and granites of the St. Francois Mountains, surrounded by Cambrian sandstone and dolomites.
  * Survey coverage is complete except for a small notch in the SW corner.
* **Gamma source:** McCafferty, A.E., 2016, *Airborne magnetic and radiometric survey, Ironton, Missouri area*, USGS data release, <https://doi.org/10.5066/F7B56GT8>.
  * ScienceBase item: <https://www.sciencebase.gov/catalog/item/57681584e4b07657d19f586d>.
  * Survey details: N–S lines at 300 m spacing, E–W ties every 3 km, mean clearance 140 m.
  * Files: `raw/usgs_ironton_rad/USGS-Ironton-Missouri-Region-Airborne-Radiometrics.csv` (136,393 points for the whole survey), FGDC metadata `.xml`, and the field dictionary `DataDictionary_...csv`.
  * The 474 MB magnetic CSV was **not** downloaded.
* **Field mapping:**
  * `x,y` = `X_UTM15N_WIN, Y_UTM15N_WIN`
  * `z` = `ALT − RADAR` (ground elevation, m above geoid)
  * `TC` = `STC`, the calibrated total count expressed as dose rate in nGy/h
  * `U` = `SU` (ppm eU)
  * `Th` = `STH` (ppm eTh)
  * `K` = `SK` (%)
  * `line` = `Line`. `L…` are traverse lines and `T…` are tie lines.
  * Raw / NASVD cps channels remain in the raw CSV.
* **Geology:** USGS State Geologic Map Compilation (SGMC), Missouri. The source map is Missouri DNR / Missouri Geological Survey, 1:500,000 (Middendorf et al. 2003).
  * Download: <https://mrdata.usgs.gov/geology/state/shp/MO.zip>.
  * `UNIT` comes from `MO_units.csv` `unit_name`, joined on `UNIT_LINK`. `CODE` = `ORIG_LABEL`, `ROCKTYPE` = `rocktype1`, and `LITHGRP` = SGMC `GENERALIZE`.
  * **6 units** (258 polygons):

    | CODE | Unit | km² |
    |---|---|---|
    | `v` | St. Francois Mtns Volcanic Supergroup (rhyolite) | 478 |
    | `Cep` | Eminence/Potosi Dolomite | 365 |
    | `Ceb` | Elvins Group + Bonneterre Dolomite | 322 |
    | `i` | St. Francois Mtns Intrusive Suite (granite) | 259 |
    | `Clm` | Lamotte Sandstone | 167 |
    | `d` | Diabase dikes and sills | 8 |

* **Bonus:** `faults.shp` has 208 structure lines from `MO_structure.shp`: 205 faults, 1 anticline, and 2 other lines. The `MISC` field holds fault names.
* **DEM:** Copernicus GLO-30 tile N37 W091, 1334 × 1334 px at 30 m. The survey `z` is about 5 m higher than the DEM (median), which is consistent with radar-altimeter footprint and datum differences.
* **Licence:** USGS data are U.S. public domain; acknowledgement of the USGS is requested. SGMC: Horton, J.D., San Juan, C.A., and Stoeser, D.B., 2017, *The State Geologic Map Compilation (SGMC) geodatabase of the conterminous United States*, USGS Data Series 1052, <https://doi.org/10.3133/ds1052>.
* **Caveat:** At 1:500k the geology is coarse relative to the 300 m line spacing. Contacts are generalised, and the Precambrian units have Paleozoic inliers and outliers that the map does not resolve.

## 3. curnamona_mt_painter — Mount Painter Inlier, northern Flinders Ranges, SA (SYNTHETIC line data)

* **Extent (MGA54, EPSG:28354):** bounding box x 333007–378270, y 6650465–6700791. Data only exist inside the irregular DEEP-SEAM clip frame (678 km²), provided as `processed/survey_outline.shp`. Geology is clipped to that outline; the DEM covers the full box.
* **Gamma source (gridded, NOT line data):** The rasters `SA_RAD_K/TH/U/DOSE.tif` were copied from the local `2d_mpm/demo_data/curnamona_ree/raw/Input_Data_Layers` (the 2D-MPM reference project, since removed). That data set is the DEEP-SEAM v1.0 input, derived from the Geological Survey of South Australia (SARIG) statewide radiometric grids. The grids are GDA94 geographic with ~0.00185° (~180 × 205 m) cells. The copy is in `raw/deep_seam_input_layers_copy/`; the original folder was not modified.
* **Synthetic line generation** (`process_areas.py::curnamona`):
  * E–W lines at **200 m** spacing, with samples every **60 m** along each line.
  * The serpentine flight order alternates W→E and E→W.
  * Lines are named `L10010`, `L10020`, … (+10 per line, from south to north).
  * Values are **bilinear interpolation** of the grids. Points whose 4 neighbouring cells include a nodata (0) cell were removed (2,505).
  * **No noise was added.** The values are smooth, at grid resolution, and contain no real along-line high-frequency content, so they are not a substitute for real survey data.
* **Field mapping:**
  * `z` = Copernicus DEM ground elevation at the point
  * `TC` = `SA_RAD_DOSE` (nGy/h)
  * `U` = `SA_RAD_U`
  * `Th` = `SA_RAD_TH`
  * `K` = `SA_RAD_K` (%)
* **Geology:** Geoscience Australia *Surface Geology of Australia 1:1M* (2012), lithostratigraphy polygons. They were queried from the GA ArcGIS REST service (layer 10) for bbox 139.20–139.80 E, 30.32–29.76 S: <https://services.ga.gov.au/gis/rest/services/GA_Surface_Geology/MapServer/10/query>. Raw GeoJSON is in `raw/ga_surface_geology_1m/`.
  * `UNIT` = `name`, `CODE` = `mapsymbol`, `ROCKTYPE` = `lithology`, `AGE` = `geolhist`.
  * There are **30 units** (112 polygons). Use **`LITHGRP` (5 classes)**:

    | LITHGRP | km² |
    |---|---|
    | Felsic intrusive | 283 |
    | Metamorphic / metasomatic | 177 |
    | Arenite / siliciclastic sediment | 159 |
    | Regolith | 32 |
    | Argillaceous sediment | 26 |

  * The largest units are Radium Creek Metamorphics, Yudnamutana Subgroup, Terrapinna Granite, and Mount Neill Granite.
* **Bonus:**
  * `faults.shp` has 90 lines from GA 1M faults (layer 7).
  * `bonus/` holds the original grids reprojected to MGA54 at 100 m: `rad_K_pct`, `rad_eTh_ppm`, `rad_eU_ppm`, `rad_dose_nGyh`, `mag_TMI`, `mag_TMI_RTP`, `mag_TMI_RTP_1VD`. It also has `ree_occurrences.shp`, the 7 SA mineral-deposit REE occurrences used by DEEP-SEAM.
* **DEM:** Copernicus GLO-30 tiles S30/S31 E139, 1510 × 1678 px at 30 m.
* **Licence:** The GA geology is CC BY 4.0 (© Commonwealth of Australia, Geoscience Australia). The SARIG radiometric and magnetic grids are SA Government open data, normally CC BY 4.0 (© Government of South Australia, Department for Energy and Mining; licence not re-verified because SARIG blocks automated access). The DEEP-SEAM repository (code and packaging) is GPL-3.0.
* **Caveats:**
  1. **The line data are synthetic** and are documented as such above.
  2. **The `U` grid appears to be on the wrong scale.** Median eU is 142 ppm (range 45–1685 ppm), which is implausible even for the U-rich Mt Painter granites. A least-squares fit of dose against K, U and Th gives about 13.0·K + 2.3·Th + **0.25·U**, whereas the standard coefficients are 13.08·K + 2.69·Th + **5.43·U**. That suggests the U values are inflated by roughly 20×. They were **left unchanged**, so treat U, U/Th and U/K as relative only for this area. K, Th and dose look physically consistent.
  3. The 1:1M geology is generalised relative to the 200 m data.

---

## Copernicus DEM attribution (all areas)

Copernicus DEM GLO-30, public on AWS (`s3://copernicus-dem-30m`, <https://copernicus-dem-30m.s3.amazonaws.com/>).
© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. Free use under the Copernicus DEM licence.
Note that this is a DSM: it includes vegetation and buildings, and sea is ≈0 m.
