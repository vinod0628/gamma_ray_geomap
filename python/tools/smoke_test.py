"""Smoke test of the GammaRay Studio Python environment (run by install_env.bat).

    .venv\\Scripts\\python.exe python\\tools\\smoke_test.py

Exit code 0 when every check passes. Data-dependent checks are skipped when demo_data is not present.
"""
import os
import sys
import time
import traceback
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
from utils import geo_env  # noqa: E402

geo_env.isolate()
DATA = os.path.join(ROOT, "demo_data")
results = []


def check(name):
    def deco(fn):
        t = time.time()
        try:
            msg = fn()
            status = "SKIP" if isinstance(msg, str) and msg.startswith("SKIP") else "PASS"
            results.append((status, name, (msg or "") + f" ({time.time() - t:.1f}s)"))
        except Exception as exc:  # noqa: BLE001
            results.append(("FAIL", name, f"{type(exc).__name__}: {exc}"))
            traceback.print_exc()
        return fn
    return deco


@check("python version is 3.10")
def _():
    assert sys.version_info[:2] == (3, 10), sys.version
    return sys.version.split()[0]


@check("geospatial stack (GDAL in rasterio / pyogrio wheels, PROJ database)")
def _():
    import geopandas, pyogrio, pyproj, rasterio, shapely  # noqa: F401,E401
    from rasterio.crs import CRS
    assert CRS.from_epsg(32650).to_epsg() == 32650
    assert "UTM zone 50N" in pyproj.CRS.from_epsg(32650).name
    assert hasattr(shapely, "coverage_simplify")
    return f"rasterio {rasterio.__version__} (GDAL {rasterio.__gdal_version__}), shapely {shapely.__version__}, " \
           f"geopandas {geopandas.__version__}"


@check("scientific / ML libraries")
def _():
    import numpy as np
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    X = rng.random((300, 4))
    y = (X[:, 0] > 0.5).astype(int)
    RandomForestClassifier(20, random_state=0).fit(X, y)
    import matplotlib, scipy, skimage  # noqa: F401,E401
    return f"numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn {sklearn.__version__}"


@check("GUI toolkit (PyQt5, qtawesome)")
def _():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    import qtawesome as qta
    qta.icon("mdi6.radioactive")
    return "ok"


@check("processing chain on a synthetic survey")
def _():
    import numpy as np
    from gamma import enhance, formula, gridding, survey, terrain
    df = survey.make_demo_survey(n_lines=12, n_per_line=120)
    g = gridding.grid_for_points(df.x, df.y, 50.0)
    k = gridding.interpolate(df.x, df.y, df.K, g, "mincurv", blank=150)
    r = formula.evaluate("U/Th", df, 0.5)
    e = enhance.apply(df.K.to_numpy(), "normal")
    t = terrain.derivatives(np.ma.filled(gridding.interpolate(df.x, df.y, df.z, g, "idw"), np.nan), 50, ["twi"])
    assert k.count() > 0 and np.isfinite(r).any() and np.isfinite(e).all() and np.isfinite(t["twi"]).any()
    return f"grid {g.shape}"


@check("demo data readable")
def _():
    p = os.path.join(DATA, "usgs_ironton_missouri", "processed", "geology.shp")
    if not os.path.isfile(p):
        return "SKIP: demo data not found"
    from utils.vector_io import read_vector
    g = read_vector(p)
    return f"Ironton geology: {len(g)} polygons"


width = max(len(n) for _, n, _ in results)
print("\n" + "=" * (width + 30))
for status, name, msg in results:
    print(f"[{status}] {name:<{width}}  {msg}")
n_fail = sum(s == "FAIL" for s, _, _ in results)
print("=" * (width + 30))
print("SMOKE TEST " + ("FAILED" if n_fail else "PASSED") + f": {len(results) - n_fail}/{len(results)} ok")
sys.exit(1 if n_fail else 0)
