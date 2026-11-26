"""ML geological-map pipeline: a synthetic legacy map whose contact is displaced from the 'true' radiometric
contact — the refined map must move the boundary towards the truth."""
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from gamma import validation
from gamma.mapping import pipeline
from utils.raster_tools import Grid


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    n, cell = 120, 50.0
    grid = Grid(from_origin(0, n * cell, cell, cell), None, n, n)
    gx, gy = grid.cell_centers()
    true_contact = 3000 + 300 * np.sin(gy / 1500)                       # sinuous true contact
    unit_b = gx > true_contact
    K = np.where(unit_b, 2.5, 1.0) + rng.normal(0, 0.25, gx.shape)
    Th = np.where(unit_b, 14, 6) + rng.normal(0, 1.5, gx.shape)
    U = np.where(unit_b, 3.0, 1.5) + rng.normal(0, 0.5, gx.shape)
    feats = {k: np.ma.asarray(v) for k, v in dict(K=K, Th=Th, U=U).items()}
    legacy = gpd.GeoDataFrame(dict(unit=["A", "B"]), geometry=[box(0, 0, 3000, n * cell),
                                                               box(3000, 0, n * cell, n * cell)])
    return feats, grid, legacy, unit_b


def test_pipeline_refines_contact(synthetic):
    feats, grid, legacy, unit_b = synthetic
    p = pipeline.Params(unit_field="unit", n_estimators=80, map_scale=25000, cv_folds=3, mmu_m2=50000,
                        min_change_width_m=-1.0)        # cell-exact synthetic features: no gridding smear
    res = pipeline.run(feats, grid, legacy, p)
    truth = unit_b.astype(int)
    acc_new = np.mean(res.classes == truth)
    acc_old = np.mean(res.legacy == truth)
    assert acc_new > acc_old + 0.02                                     # refined map closer to the truth
    assert res.summary["cv_random_overall_accuracy"] >= res.summary["cv_spatial_overall_accuracy"] - 0.02
    polys = res.polygons
    assert polys.geometry.is_valid.all()
    assert {"unit", "area_ha", "prob", "entropy", "legacy", "changed"} <= set(polys.columns)
    # coverage: polygons tile the grid without gaps or overlaps
    total = polys.geometry.area.sum()
    assert total == pytest.approx(grid.width * grid.height * 50 * 50, rel=0.01)
    assert polys.geometry.union_all().area == pytest.approx(total, rel=0.01)


def test_constrained_fusion_keeps_legacy_when_unsure(synthetic):
    feats, grid, legacy, unit_b = synthetic
    noisy = {k: np.ma.asarray(np.random.default_rng(1).normal(size=grid.shape)) for k in feats}
    p = pipeline.Params(unit_field="unit", n_estimators=40, map_scale=25000, cv_folds=3, fusion="constrained",
                        p_min=0.9, margin_min=0.5)
    res = pipeline.run(noisy, grid, legacy, p)
    assert res.summary["changed_fraction"] < 0.05                       # pure-noise features change nothing


def test_rasterize_classes_order(synthetic):
    _f, grid, legacy, _u = synthetic
    arr, labels = validation.rasterize_classes(legacy, "unit", grid, labels=["B"])
    assert labels == ["B", "A"] and arr[0, 0] == 1 and arr[0, -1] == 0


def test_missing_features_keep_legacy_units(synthetic):
    """Cells whose features are undefined (e.g. a ratio below its minimum denominator) keep the legacy unit —
    the refined map must never get NoData holes inside the mapped area."""
    feats, grid, legacy, _unit_b = synthetic
    f = {k: v.copy() for k, v in feats.items()}
    f["K"] = np.ma.array(f["K"], mask=False)
    f["K"][40:60, 10:110] = np.ma.masked                                    # a band without data
    for mrf in (0.0, 1.0):
        p = pipeline.Params(unit_field="unit", n_estimators=40, map_scale=25000, cv_folds=3, mrf_beta=mrf)
        res = pipeline.run(f, grid, legacy, p)
        assert (res.classes >= 0).all()
        band = res.classes[45:55, 20:100]
        assert np.array_equal(band, res.legacy[45:55, 20:100]) or np.mean(band == res.legacy[45:55, 20:100]) > 0.98


def test_cover_units_resolved_from_survey(synthetic):
    """Part of unit B is mapped as Quaternary cover in the original map: the bedrock below must be recovered where
    the data are clear, never predicted as cover elsewhere, and the cover kept where the model is not confident."""
    feats, grid, legacy, unit_b = synthetic
    import geopandas as gpd
    from shapely.geometry import box
    q = gpd.GeoDataFrame(dict(unit=["Q3-Q4 sediments"]), geometry=[box(4000, 1000, 5500, 3500)])
    base = legacy.copy()
    base["geometry"] = [g.difference(q.geometry[0]) for g in base.geometry]
    orig = gpd.GeoDataFrame(pd.concat([base, q], ignore_index=True))
    assert pipeline.detect_cover_units(orig["unit"]) == ["Q3-Q4 sediments"]
    p = pipeline.Params(unit_field="unit", n_estimators=60, map_scale=25000, cv_folds=3, auto_threshold=True,
                        candidate_radius_m=-1, pair_lr_min=5.0, mrf_beta=1.0, cover_units=("Q3-Q4 sediments",))
    res = pipeline.run(feats, grid, orig, p)
    qcode = res.labels.index("Q3-Q4 sediments")
    cov = res.legacy == qcode
    resolved = cov & (res.classes != qcode)
    assert res.summary["cover_resolved_fraction"] > 0.5
    bcode = res.labels.index("B")
    assert np.mean(res.classes[resolved] == np.where(unit_b, bcode, res.labels.index("A"))[resolved]) > 0.9
    assert not np.any((res.classes == qcode) & ~cov)                    # cover is never invented elsewhere
    assert "under_cov" in res.polygons.columns
