"""Unit tests of the GUI-free processing engine (gamma package)."""
import numpy as np
import pandas as pd
import pytest

from gamma import dem_correction as dc
from gamma import enhance, formula, gridding, maps, stats, survey, terrain, validation


# ------------------------------------------------------------------------------------------------ survey
def test_guess_roles_synonyms():
    cols = ["FID", "Easting", "Northing", "ELEV", "DOSE_nGyh", "eU_ppm", "eTh_ppm", "K_pct", "LINE_NO", "other"]
    r = survey.guess_roles(cols)
    assert r == dict(number="FID", x="Easting", y="Northing", z="ELEV", TC="DOSE_nGyh", U="eU_ppm",
                     Th="eTh_ppm", K="K_pct", line="LINE_NO")


def test_standardize_and_spacing(demo_df):
    raw = demo_df.rename(columns={"U": "eU", "Th": "eTh", "line": "LINE"})
    df = survey.standardize(raw, survey.guess_roles(raw.columns), negative="nan")
    assert list(df.columns[:9]) == list(survey.ROLES)
    assert (df["U"].dropna() >= 0).all()
    line_sp, station = survey.estimate_spacing(df)
    assert line_sp == pytest.approx(100, rel=0.05)
    assert station == pytest.approx(25, rel=0.05)
    assert survey.suggest_cell_size(df) == 25


def test_line_order_and_distance(demo_df):
    g = demo_df[demo_df.line == demo_df.line.iloc[0]].sample(frac=1, random_state=0)
    o = survey.order_along_line(g)
    d = survey.distance_along(g.loc[o, ["x", "y"]].to_numpy())
    assert np.all(np.diff(d) > 0) and d[-1] == pytest.approx(149 * 25)


# ------------------------------------------------------------------------------------------------ formula
def test_formula_ratios_and_safety(demo_df):
    r = formula.evaluate("U/Th", demo_df)
    assert np.allclose(r, demo_df.U / demo_df.Th, equal_nan=True)
    r2 = formula.evaluate("U/K", {"U": np.array([1.0, 2.0]), "K": np.array([0.05, 1.0])}, min_denominator=0.1)
    assert np.isnan(r2[0]) and r2[1] == 2.0
    f = formula.evaluate("K*U/Th", demo_df)
    assert np.isfinite(f).all()
    kd = formula.evaluate("Kd(K, Th)", demo_df)
    assert abs(np.nanmean(kd)) < 0.5
    with pytest.raises(formula.FormulaError):
        formula.evaluate("__import__('os')", demo_df)
    with pytest.raises(formula.FormulaError):
        formula.evaluate("U.__class__", demo_df)
    assert formula.variables("log10(U/`Th`)+mean(K)") == ["U", "Th", "K"]
    assert formula.safe_column_name("(Th+U)/K") == "Th_plus_U_K"


def test_arctan_ratio_range(demo_df):
    r = formula.evaluate("2.83*degrees(arctan(K/Th))", demo_df)
    assert np.nanmin(r) >= 0 and np.nanmax(r) <= 255


# ------------------------------------------------------------------------------------------------ stats
def test_summary_and_outliers(demo_df):
    t = stats.summary_table(demo_df, ["K", "U"])
    assert set(t.columns) == {"statistic", "K", "U"}
    df = demo_df.copy()
    df.loc[10, "U"] = 500.0                                     # a spike
    m, info = stats.detect(df, "U", "mad", 3.5)
    assert m[10]
    mh, _ = stats.detect(df, "U", "hampel", 3.0, window=5)
    assert mh[10]
    d2 = stats.treat(df, "U", mh, "interp")
    assert d2.loc[10, "U"] < 20 and d2.loc[10, "U_orig"] == 500.0 and d2.loc[10, "out_U"] == 1
    d3 = stats.restore(d2, "U")
    assert d3.loc[10, "U"] == 500.0 and "U_orig" not in d3
    d4 = stats.treat(df, "U", m, "remove")
    assert len(d4) == len(df) - m.sum()


# ------------------------------------------------------------------------------------------------ gridding
@pytest.mark.parametrize("method", ["kriging", "idw", "mincurv", "bidir", "rbf", "linear"])
def test_gridding_reproduces_data(demo_df, method):
    g = gridding.grid_for_points(demo_df.x, demo_df.y, 25.0)
    z = gridding.interpolate(demo_df.x, demo_df.y, demo_df.K, g, method, blank=100, lines=demo_df.line)
    v = gridding.sample_raster(z, g, demo_df.x, demo_df.y)
    err = np.nanmean(np.abs(v - demo_df.K))
    assert err < 0.2                                                   # data noise sd = 0.15
    # blanking: cells farther than the blanking distance from data are masked
    zb = gridding.interpolate(demo_df.x, demo_df.y, demo_df.K, g, method, blank=20, lines=demo_df.line)
    assert zb.count() < z.count()


def test_min_curvature_smooth_surface():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1000, 800), rng.uniform(0, 1000, 800)
    v = np.sin(x / 300) + np.cos(y / 250)
    g = gridding.grid_for_points(x, y, 20.0, margin_cells=0)
    z = gridding.interpolate(x, y, v, g, "mincurv", tension=0.3)
    gx, gy = g.cell_centers()
    truth = np.sin(gx / 300) + np.cos(gy / 250)
    assert np.nanmean(np.abs(np.ma.filled(z, np.nan) - truth)) < 0.05


# ------------------------------------------------------------------------------------------------ enhance
def test_global_transforms(demo_df):
    k = demo_df.K.to_numpy()
    eq = enhance.apply(k, "equalize")
    assert 0 < eq.min() and eq.max() < 1
    ns = enhance.apply(k, "normal")
    assert abs(ns.mean()) < 1e-6
    pw = enhance.apply(demo_df.Th.to_numpy(), "piecewise", breaks_in=[0, 5], breaks_out=[0, 1])
    assert pw.min() >= 0 and pw.max() <= 1
    x, y = enhance.transfer_curve(k, "linear", lo_pct=2.5, hi_pct=97.5)
    assert y[0] == 0 and y[-1] == 1 and np.all(np.diff(y) >= -1e-12)
    # monotone transforms keep the order of values (they cannot add information)
    for m in ("log", "boxcox", "sigmoid", "linear", "equalize"):
        out = enhance.apply(k, m)
        assert np.all(np.diff(out[np.argsort(k)]) >= -1e-9), m


def test_local_transforms_points_and_grid(demo_df):
    xy = demo_df[["x", "y"]].to_numpy()
    for m in ("contrast", "local_z", "residual", "thnorm"):
        r = enhance.apply(demo_df.K.to_numpy(), m, xy=xy, radius=200, th=demo_df.Th.to_numpy())
        assert np.isfinite(r).mean() > 0.95
    a = np.random.default_rng(0).random((40, 50))
    a[5, 5] = np.nan
    r = enhance.apply(np.ma.masked_invalid(a), "local_z", cell=10, radius=50)
    assert np.ma.is_masked(r[5, 5])


def test_noise_limited_ratio(demo_df):
    r = enhance.noise_limited_ratio(demo_df, "U", "Th", min_num=20, min_den=60)
    assert np.isfinite(r).all()
    assert np.std(r) < np.std(demo_df.U / demo_df.Th)          # accumulation smooths the noisy ratio


def test_separability():
    v = np.r_[np.zeros(50), np.ones(50)] + np.random.default_rng(0).normal(0, 0.1, 100)
    lab = np.r_[["a"] * 50, ["b"] * 50]
    assert enhance.separability(v, lab) > 100


# ------------------------------------------------------------------------------------------------ terrain
def _valley_dem(n=80, cell=25.0):
    y, x = np.mgrid[0:n, 0:n] * cell
    return 100 + 0.02 * y + 0.0005 * (x - n * cell / 2) ** 2          # valley along y, draining south


def test_terrain_derivatives():
    dem = _valley_dem()
    d = terrain.derivatives(dem, 25.0, ["slope", "twi", "tpi", "valley", "curvature"])
    mid = dem.shape[1] // 2
    assert d["twi"][40, mid] > np.nanmedian(d["twi"])                 # wet valley floor
    assert d["tpi"][40, mid] < 0                                      # low position
    assert d["valley"][40, mid] > d["valley"][40, 2]
    acc = terrain.flow_accumulation(dem, 25.0)
    assert np.nanmax(acc) > dem.size * 0.5                            # most cells drain to one outlet


def test_geometry_factor_valley_vs_ridge():
    from utils.raster_tools import Grid
    from rasterio.transform import from_origin
    n, cell = 80, 25.0
    dem = _valley_dem(n, cell)
    grid = Grid(from_origin(0, n * cell, cell, cell), None, n, n)
    xs = np.array([n * cell / 2, 3 * cell])                            # valley floor, valley side
    ys = np.array([n * cell / 2, n * cell / 2])
    ground = gridding.sample_raster(dem, grid, xs, ys)
    F = dc.geometry_factor(xs, ys, ground + 60, dem, grid, mu=0.006, radius=600)
    assert F[0] > 1.0                                                  # valley: more source in view


def test_terrain_regression_keeps_unit_levels():
    rng = np.random.default_rng(0)
    n = 2000
    unit = np.where(rng.random(n) < 0.5, "A", "B")
    twi = rng.normal(8, 2, n) + np.where(unit == "A", 2, 0)            # unit A sits in wetter terrain
    logu = np.where(unit == "A", 0.5, 0.2) + 0.03 * (twi - 8) + rng.normal(0, 0.02, n)
    df = pd.DataFrame(dict(U=10 ** logu, twi=twi, unit=unit))
    r = dc.terrain_regression(df, "U", ["twi"], unit="unit", log=True)
    slope = r["coef"].set_index("term").loc["twi", "per_unit_of_predictor"]
    assert slope == pytest.approx(0.03, abs=0.005)
    corr = pd.Series(np.log10(r["corrected"])).groupby(unit).median()
    assert corr["A"] - corr["B"] == pytest.approx(0.3, abs=0.05)       # lithological contrast preserved


def test_u_excess_and_flag(demo_df):
    e = dc.u_excess(demo_df)
    assert abs(np.nanmedian(e)) < 0.5
    f = dc.mobility_flag(e, -demo_df.z.to_numpy())
    assert set(np.unique(f)) <= {0, 1, 2}


# ------------------------------------------------------------------------------------------------ maps
def test_ternary_and_contours(demo_df):
    g = gridding.grid_for_points(demo_df.x, demo_df.y, 50.0)
    K = gridding.interpolate(demo_df.x, demo_df.y, demo_df.K, g, "idw")
    T = gridding.interpolate(demo_df.x, demo_df.y, demo_df.Th, g, "idw")
    U = gridding.interpolate(demo_df.x, demo_df.y, demo_df.U, g, "idw")
    rgb = maps.ternary(K, T, U)
    assert rgb.shape == g.shape + (3,) and np.nanmax(rgb) <= 1
    lev = maps.contour_levels(K, interval=0.5)
    lines = maps.contour_lines(K, g, lev)
    polys = maps.contour_polygons(K, g, lev)
    assert len(lines) > 0 and len(polys) > 0 and polys.geometry.is_valid.all()
    legend = maps.ternary_legend_image()
    assert legend.min() >= 0 and legend.max() <= 1


# ------------------------------------------------------------------------------------------------ validation
def test_metrics_and_disagreement():
    yt = ["a"] * 50 + ["b"] * 50
    yp = ["a"] * 45 + ["b"] * 5 + ["b"] * 40 + ["a"] * 10
    s, per, cm = validation.metrics(yt, yp)
    assert s["overall_accuracy"] == pytest.approx(0.85)
    assert s["quantity_disagreement"] + s["allocation_disagreement"] == pytest.approx(0.15)
    assert s["quantity_disagreement"] == pytest.approx(0.05)
    assert per.set_index("unit").loc["a", "producers_accuracy"] == pytest.approx(0.9)


def test_spatial_folds_are_blocked():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 10000, 3000), rng.uniform(0, 10000, 3000)
    f = validation.spatial_folds(x, y, 2000, k=5)
    assert set(np.unique(f)) == set(range(5))
    bx, by = ((x - x.min()) // 2000).astype(int), ((y - y.min()) // 2000).astype(int)
    for b in set(zip(bx, by)):                                         # one fold per block
        sel = (bx == b[0]) & (by == b[1])
        assert len(np.unique(f[sel])) == 1


def test_compare_rasters_boundary():
    ref = np.zeros((50, 50), int)
    ref[:, 25:] = 1
    pred = np.zeros((50, 50), int)
    pred[:, 27:] = 1                                                   # contact shifted by 2 cells
    r = validation.compare_rasters(pred, ref, ["a", "b"], cell=10, tolerance=25)
    assert r["summary"]["boundary_f1"] == 1.0
    r2 = validation.compare_rasters(pred, ref, ["a", "b"], cell=10, tolerance=10)
    assert r2["summary"]["boundary_f1"] < 1.0
    assert r["summary"]["contact_displacement_hd95"] == pytest.approx(20)


def test_area_adjusted_olofsson_example():
    # Olofsson et al. (2014) worked example (sample counts, rows = map strata) — overall accuracy ≈ 0.947
    cm = pd.DataFrame([[66, 0, 5, 4], [0, 55, 8, 12], [1, 0, 153, 11], [2, 1, 9, 313]],
                      index=["df", "gf", "f", "nf"], columns=["df", "gf", "f", "nf"])
    areas = {"df": 200000, "gf": 150000, "f": 3200000, "nf": 6450000}
    s, per = validation.area_adjusted(cm, areas)
    assert s["overall_accuracy"] == pytest.approx(0.947, abs=0.002)


def test_variogram_fit_recovers_parameters():
    rng = np.random.default_rng(3)
    # Gaussian random field with an exponential covariance (range 600 m practical) + nugget noise
    n = 1500
    x, y = rng.uniform(0, 5000, n), rng.uniform(0, 5000, n)
    from scipy.spatial.distance import cdist
    C = 1.0 * np.exp(-3 * cdist(np.c_[x, y], np.c_[x, y]) / 600.0)
    v = np.linalg.cholesky(C + 1e-8 * np.eye(n)) @ rng.normal(size=n) + rng.normal(0, np.sqrt(0.2), n)
    lags, gam, cnt = gridding.experimental_variogram(x, y, v, n_lags=20, max_dist=2000)
    vg = gridding.fit_variogram(lags, gam, cnt, "exponential")
    assert vg["nugget"] == pytest.approx(0.2, abs=0.15)
    assert vg["sill"] == pytest.approx(1.2, rel=0.35)
    assert 300 < vg["range"] < 1200


def test_kriging_smooths_noise_and_cross_validation():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 2000, 1500), rng.uniform(0, 2000, 1500)
    truth = lambda a, b: np.sin(a / 300) + np.cos(b / 250)              # noqa: E731
    v = truth(x, y) + rng.normal(0, 0.3, x.size)
    g = gridding.grid_for_points(x, y, 40.0, margin_cells=0)
    zk, sd = gridding.kriging(x, y, v, g, return_std=True)
    gx, gy = g.cell_centers()
    err_k = np.nanmean(np.abs(zk - truth(gx, gy)))
    zn = gridding.interpolate(x, y, v, g, "nearest")
    err_n = np.nanmean(np.abs(np.ma.filled(zn, np.nan) - truth(gx, gy)))
    assert err_k < 0.7 * err_n                                         # kriging filters the noise
    assert np.nanmin(sd) > 0
    cv = gridding.cross_validate(x, y, v, "kriging", cell=None, decluster=False)
    assert abs(cv["mean_error"]) < 0.05 and 0.4 < cv["msse"] < 2.0 and cv["r"] > 0.8
    cvi = gridding.cross_validate(x, y, v, "idw", decluster=False)
    assert cvi["rmse"] > 0


def test_anisotropic_coordinates():
    u, w = gridding.anisotropic_coords(np.array([0.0, 100.0]), np.array([100.0, 0.0]), angle=0, ratio=0.5)
    assert u[0] == pytest.approx(100) and w[1] == pytest.approx(200)  # across-strike distances doubled


def test_wilson_and_sample_size():
    lo, hi = validation.wilson_interval(85, 100)
    assert 0.76 < lo < 0.79 and 0.90 < hi < 0.92
    # Olofsson et al. (2014) example: W = .02/.015/.32/.645, U = .7/.6/.9/.95, SE(OA) = 0.01 -> n = 641
    areas = {"a": 0.02, "b": 0.015, "c": 0.32, "d": 0.645}
    ua = {"a": 0.7, "b": 0.6, "c": 0.9, "d": 0.95}
    assert validation.sample_size(areas, ua, 0.01) == 641


def test_sample_design_and_displacement():
    import geopandas as gpd
    from shapely.geometry import box
    g = gpd.GeoDataFrame(dict(unit=["A", "B"], changed=[0, 1]),
                         geometry=[box(0, 0, 9000, 5000), box(9000, 0, 10000, 5000)], crs="EPSG:32650")
    pts, alloc, n = validation.sample_design(g, "unit", target_se=0.03, min_per_unit=15, changed_field="changed")
    assert (alloc.set_index("unit").loc["B", "points"]) >= 15
    assert {"point_id", "map_unit", "stratum", "observed"} <= set(pts.columns)
    arr = np.zeros((100, 100), int)
    arr[:, 50:] = 1
    d = validation.displace_classes(arr, 10.0, shift_m=200, corr_m=500, seed=1)
    moved = np.mean(d != arr)
    assert 0 < moved < 0.3


def test_thin_survey_keeps_line_structure(demo_df):
    t, info = survey.thin_survey(demo_df, target=600)
    assert 450 <= len(t) <= 800
    assert info["line_step"] >= 1 and info["station_step"] >= 1
    ls, st = survey.estimate_spacing(t)
    assert ls == pytest.approx(100 * info["line_step"], rel=0.05)          # whole lines kept, regular spacing
    assert 0.4 < (info["line_spacing_after"] / info["station_spacing_after"]) < 2.5
    assert list(t["number"]) == list(range(1, len(t) + 1))
