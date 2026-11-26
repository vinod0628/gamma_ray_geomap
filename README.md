# GammaRay Studio

Desktop application (Windows, Python 3.10 / PyQt5) for processing and interpreting **gamma-ray spectrometric survey
data** (TC, K, eU, eTh) together with DEMs and GIS data, and for **refining geological maps with machine learning**.
The final product is a detailed geological map as a polygon Shapefile, with a validation report.

* **Data view** — import CSV / SHP survey points (number, x, y, z, TC, U, Th, K, line), 2-D profiles per prospect
  line linked to the map, statistics, outlier detection and treatment.
* **Processing** — ratio / formula channels (U/Th, U/K, (Th+U)/K, F, Kd, Ud, arctan ratio, any formula), contrast
  enhancement with transfer functions (IAEA-TECDOC-1363 Fig. 7.7) and data-level transforms, DEM derivatives and
  DEM-based correction of terrain / mobile-U effects, gridding (ordinary kriging with a semivariogram workbench,
  IDW, minimum curvature, bi-directional, RBF), contour and ternary (RGB) maps.
* **Analysis** — correlation, PCA, k-means / GMM radiometric domains, radiometric signatures and separability of
  geological units, ML geological map generation (Random Forest and others, constrained fusion with the legacy map
  with accuracy safeguards — candidate units, calibrated threshold, pairwise evidence gate, MRF — area of
  applicability, minimum mapping unit, topology-preserving polygons).
* **Validation** — spatial cross-validation, check-point accuracy with 95 % confidence intervals (OA, quantity /
  allocation disagreement, area-adjusted accuracy, McNemar), map-to-map comparison (IoU, boundary F1, contact
  displacement), field validation sampling design, method self-test on the project's own data.
* **Automation** — a wizard runs the whole chain from input to validation with values suggested from the data;
  results go to `results/auto_<date-time>/`.

Accuracy of the method on real data (benchmark, limits, chosen settings): `docs/basis/10_method_validation.md`.

User manual: [`docs/manual.pdf`](docs/manual.pdf) (also *Help ▸ User manual* in the app). Methodology and literature: [`docs/basis/`](docs/basis/00_overview.md).
Demo data (Ironton USGS, Donegal Ireland, Mt Painter Australia): [`demo_data/README.md`](demo_data/README.md).

## Folders

```
python/            application source (main.py, gamma/ engine, core/, gui/, tests/, tools/, packaging/)
docs/basis/        methodology documents + research notes
demo_data/         three demo areas (raw / processed / project)
whl/               offline wheels + Python / VC++ installers (created by prepare_offline.bat)
.venv/             Python environment (created by install_env.bat)
distribute/        release build output (created by build_release.bat)
```

## Installation

| Situation | Command |
|---|---|
| PC **with** internet: prepare the offline package | `prepare_offline.bat` → downloads all wheels (Windows x64, CPython 3.10) and the Python 3.10.11 / VC++ installers into `whl\` (`--relock` re-resolves `python\requirements.txt`) |
| **Offline** PC: create the environment | copy the whole folder (with `whl\`), run `install_env.bat` (`/clean` to rebuild, `/test` to only run the checks) |
| Start from source | `run_gamma.bat [project folder]` |
| Build the stand-alone release | `build_release.bat` → `distribute\dist\GammaRayStudio\GammaRayStudio.exe` and `distribute\release\GammaRay_Studio_<version>_win64.zip` (the built exe is self-tested headless) |

Tests: `.venv\Scripts\python.exe -m pytest python\tests`.
