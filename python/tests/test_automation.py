"""Automated workflow engine (gamma/automation.py) and the accuracy options of the ML pipeline."""
import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from gamma import automation as auto
from gamma import survey
from gamma.mapping import pipeline
from utils.raster_tools import Grid


@pytest.fixture(scope="module")
def case():
    df = survey.make_demo_survey(n_lines=20, n_per_line=200, spacing=100, step=20, seed=2)
    # legacy map with the contacts of make_demo_survey shifted by ~150 m
    geo = gpd.GeoDataFrame(dict(UNIT=["low", "high", "mid"]),
                           geometry=[box(-100, -100, 1150, 2100), box(1150, -100, 2800, 2100),
                                     box(2800, -100, 4100, 2100)], crs="EPSG:32650")
    n, cell = 120, 40.0
    y, x = np.mgrid[0:n, 0:n]
    dem = 300 + 40 * np.sin(x * cell / 600.0)
    from rasterio.crs import CRS
    dgrid = Grid(from_origin(-200, 2200, cell, cell), CRS.from_epsg(32650), n, n)
    return df, geo, (np.ma.asarray(dem), dgrid)


def test_suggestions(case):
    df, geo, _dem = case
    assert auto.noise_level(df, "K") == pytest.approx(0.15, rel=0.35)      # synthetic noise σ = 0.15
    qc = auto.suggest_qc(df, ["K", "Th", "U"])
    assert set(qc["per_channel"]) == {"K", "Th", "U"} and qc["action"] in ("interp", "flag")
    md = auto.suggest_min_denominators(qc)
    assert md["K"] > 0 and md["Th"] > md["K"]
    g = auto.suggest_grid(df)
    assert g["line_spacing"] == pytest.approx(100, rel=0.05) and g["cell"] == 25
    assert auto.suggest_unit_field(geo) == "UNIT"
    M, poor = auto.unit_separability(df.assign(u=np.where(df.x < 1300, "a", "b")), "u", ["K", "Th", "U"])
    assert M.loc["a", "b"] > 1.5 and not poor


def test_run_workflow(case):
    df, geo, dem = case
    pts = gpd.GeoDataFrame(dict(lith=["low", "high", "mid", "low", "high"]),
                           geometry=gpd.points_from_xy([300, 2000, 3600, 600, 2200], [500, 600, 700, 1500, 1200]),
                           crs="EPSG:32650")
    cfg = auto.AutoConfig(unit_field="UNIT", cell=100, n_estimators=40, terrain_correct=["U"],
                          context_scales=(5,), checkpoint_field="lith")
    out = auto.run(cfg, df, "EPSG:32650", geo, dem, checkpoints=pts)
    assert {"geomap", "training_points"} <= set(out["vectors"])
    assert "grid_K" in out["rasters"] and "grid_lTh_K" in out["rasters"] and "dem_twi" in out["rasters"]
    assert {"U_dc", "U_excess", "legacy_unit"} <= set(out["survey"].columns)
    s = out["summary"]
    assert s["points_refined_overall_accuracy"] >= s["points_legacy_overall_accuracy"]
    assert "04_variograms" in out["tables"] and len(out["vectors"]["geomap"][0]) >= 3


def test_pipeline_accuracy_options():
    rng = np.random.default_rng(0)
    n, cell = 100, 50.0
    grid = Grid(from_origin(0, n * cell, cell, cell), None, n, n)
    gx, gy = grid.cell_centers()
    truth = (gx > 2500 + 250 * np.sin(gy / 1200)).astype(int)
    K = np.where(truth == 1, 2.5, 1.0) + rng.normal(0, 0.3, gx.shape)
    feats = dict(K=np.ma.asarray(K), Th=np.ma.asarray(np.where(truth == 1, 14, 6) + rng.normal(0, 2, gx.shape)))
    legacy = gpd.GeoDataFrame(dict(unit=["A", "B"]), geometry=[box(0, 0, 2500, n * cell), box(2500, 0, n * cell,
                                                                                               n * cell)])
    # cell-exact synthetic features (no gridding smear) and a ≤ 250 m contact shift: the minimum change width
    # (1.25 × line spacing on real gridded data) is switched off to test the refinement mechanism itself
    base = dict(unit_field="unit", n_estimators=60, map_scale=0, data_resolution_m=200, cv_folds=3,
                min_change_width_m=-1.0)
    r = pipeline.run(feats, grid, legacy, pipeline.Params(**base, auto_threshold=True, candidate_radius_m=600,
                                                          pair_lr_min=5.0, mrf_beta=1.0,
                                                          contact_zone_m=600, context_scales=(5,),
                                                          proba_smooth_m=60))
    assert 0.3 <= r.summary["p_min_calibrated"] <= 0.95
    assert np.mean(r.classes == truth) > np.mean(r.legacy == truth)
    assert r.summary["mmu_m2"] == pytest.approx(400 ** 2)                    # (2 × line spacing)² when scale unknown
    e = pipeline.run(feats, grid, legacy, pipeline.Params(**{**base, "n_estimators": 30}, model="ens",
                                                          label_cleaning=True))
    assert len(e.polygons) >= 2
