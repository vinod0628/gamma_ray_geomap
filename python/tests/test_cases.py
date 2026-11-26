"""Test cases of the refinement (cover, mislabelled polygons, displaced contacts, missing faults), fault evidence,
lineament detection and alteration mapping — small synthetic data."""
import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from gamma import alteration as alt, lineaments as lin, scenarios as sc
from gamma.mapping import audit, pipeline
from utils.raster_tools import Grid

N, CELL = 100, 50.0


@pytest.fixture(scope="module")
def blocks():
    """4 × 4 blocks of 1250 m, unit = "ABCD"[(i + 2j) % 4] — four separate polygons per unit, no two polygons of the
    same unit touching (not even diagonally) — with distinct signatures; two intra-unit faults at x = 625 / 3125."""
    rng = np.random.default_rng(3)
    grid = Grid(from_origin(0, N * CELL, CELL, CELL), None, N, N)
    gx, gy = grid.cell_centers()
    sig = {"A": (1.0, 6, 1.0), "B": (2.5, 14, 3.0), "C": (0.4, 3, 0.6), "D": (1.8, 9, 4.0)}
    polys, units = [], []
    for j in range(4):
        for i in range(4):
            polys.append(box(i * 1250, j * 1250, (i + 1) * 1250, (j + 1) * 1250))
            units.append("ABCD"[(i + 2 * j) % 4])
    truth = gpd.GeoDataFrame(dict(unit=units), geometry=polys)
    code = ((gx // 1250).astype(int) + 2 * (gy // 1250).astype(int)) % 4
    lab = np.array(list("ABCD"))[code]
    K = np.vectorize(lambda u: sig[u][0])(lab) + rng.normal(0, 0.15, gx.shape)
    Th = np.vectorize(lambda u: sig[u][1])(lab) + rng.normal(0, 1.0, gx.shape)
    U = np.vectorize(lambda u: sig[u][2])(lab) + rng.normal(0, 0.3, gx.shape)
    feats = {k: np.ma.asarray(v) for k, v in dict(K=K, Th=Th, U=U).items()}
    faults = gpd.GeoDataFrame(geometry=[LineString([(625, 200), (625, 4800)]), LineString([(3125, 300), (3125, 4700)])])
    return feats, grid, truth, code, faults


def test_scenarios_make_four_cases(blocks):
    feats, grid, truth, code, faults = blocks
    g1, i1 = sc.make_original(truth, "unit", grid, "cover", seed=1, fraction=0.2)
    assert "Q3-Q4 sediments" in set(g1["unit"])
    cov = g1[g1["unit"] == "Q3-Q4 sediments"].geometry.area.sum() / g1.geometry.area.sum()
    assert 0.1 < cov < 0.3
    assert g1.geometry.area.sum() == pytest.approx(truth.geometry.area.sum(), rel=0.01)
    g2, i2 = sc.make_original(truth, "unit", grid, "mislabel", seed=1, fraction=0.3)    # polygons = 6.25 % each
    assert i2["polygons_relabelled"] >= 1 and len(i2["key"]) == i2["polygons_relabelled"]
    assert (i2["key"]["true_unit"] != i2["key"]["recorded"]).all()
    g3, i3 = sc.make_original(truth, "unit", grid, "boundaries", seed=1, shift_m=300.0)
    assert set(g3["unit"]) <= set(truth["unit"])
    (kept, missing), i4 = sc.make_original(truth, "unit", grid, "faults", seed=2, faults=faults, fraction=0.5)
    assert len(kept) + len(missing) == len(faults)



def test_combined_original_map(blocks):
    """One original map with all four error types; answer keys without overlap; smooth (non-staircase) contacts."""
    feats, grid, truth, code, faults = blocks
    g, f_orig, keys, info = sc.make_combined(truth, "unit", grid, faults=faults, seed=1, shift_m=300.0,
                                             mislabel_fraction=0.15, cover_fraction=0.15, min_unit_m2=5e4)
    assert "Q3-Q4 sediments" in set(g["unit"])
    assert g.geometry.area.sum() == pytest.approx(truth.geometry.area.sum(), rel=0.02)
    assert {"cover", "mislabel", "boundaries", "faults"} <= set(keys)
    assert len(f_orig) + int((keys["faults"]["error"] == "missing fault").sum()) == len(faults)
    assert 0.3 < info["original_oa"] < 0.95
    if len(keys["mislabel"]):
        assert keys["mislabel"].geometry.intersection(keys["cover"].geometry.union_all()).area.sum() < 1.0
    # smooth contacts: not only axis-parallel segments (a raster staircase would be)
    import shapely
    xy = shapely.get_coordinates(g[g["unit"] == "Q3-Q4 sediments"].geometry.boundary)
    dx, dy = np.diff(xy[:, 0]), np.diff(xy[:, 1])
    oblique = (np.abs(dx) > 1e-6) & (np.abs(dy) > 1e-6)
    assert oblique.mean() > 0.5


def test_fault_features_and_barrier(blocks):
    feats, grid, truth, code, faults = blocks
    d, line = pipeline.fault_rasters(faults, grid, 1000.0)
    assert line.any() and d.max() == pytest.approx(1000.0) and d[line].max() == 0
    p = pipeline.Params(unit_field="unit", n_estimators=40, map_scale=25000, cv_folds=3, faults=faults,
                        mrf_beta=1.0)
    res = pipeline.run(feats, grid, truth, p)
    assert "fault_dist" in set(res.tables["feature_importance"]["feature"])
    assert any("faults:" in m for m in res.messages)
    # MRF votes do not cross a barrier: a column of B next to a barrier keeps its label
    P = np.full((10, 10, 2), 0.5)
    P[:, :5, 0], P[:, :5, 1] = 0.9, 0.1
    P[:, 5:, 0], P[:, 5:, 1] = 0.9, 0.1
    P[:, 5, 0], P[:, 5, 1] = 0.45, 0.55                               # a thin strip with weak evidence for class 1
    bar = np.zeros((10, 10), bool)
    bar[:, 4] = bar[:, 6] = True                                      # ... bounded by two faults
    free = pipeline.mrf_icm(P, np.ones((10, 10), bool), beta=2.0)
    held = pipeline.mrf_icm(P, np.ones((10, 10), bool), beta=2.0, barrier=bar)
    assert (held[:, 5] == 1).all() and (free[:, 5] == 0).any()


def test_polygon_audit_finds_mislabelled_polygon(blocks):
    feats, grid, truth, code, faults = blocks
    wrong = truth.copy()
    wrong.loc[0, "unit"] = "B"                                        # an 'A' polygon recorded as its neighbour B
    from gamma import validation as val
    X3, _ = pipeline.stack_features(feats)
    valid = np.isfinite(X3).all(-1)
    leg, labels = val.rasterize_classes(wrong, "unit", grid)
    inner = pipeline.inner_labels(leg, 2.0)
    r = audit.polygon_audit(X3, valid, leg, labels, inner, n_estimators=60, cell=CELL, n_groups=3, min_train=20,
                            radius_m=3000.0, apply=True)
    t = r["table"]
    top = t.iloc[0]
    assert top["recorded"] == "B" and top["suggested"] == "A" and top["tier"] in ("strong", "suspect")
    assert r["flagged"]                                               # strong tier relabelled with apply=True
    fixed = r["corrected"]
    assert np.mean(fixed[code == 0] == labels.index("A")) > 0.9       # the polygon is back to A
    # report-only (default): the audit lists suspects but changes nothing
    r0 = audit.polygon_audit(X3, valid, leg, labels, inner, n_estimators=60, cell=CELL, n_groups=3, min_train=20)
    assert not r0["flagged"] and r0["suspects"] and np.array_equal(r0["corrected"], leg)


def test_pipeline_audit_report_only(blocks):
    feats, grid, truth, code, faults = blocks
    wrong = truth.copy()
    wrong.loc[0, "unit"] = "B"
    p = pipeline.Params(unit_field="unit", n_estimators=40, map_scale=25000, cv_folds=3, polygon_audit=True)
    res = pipeline.run(feats, grid, wrong, p)
    assert res.audit is not None and len(res.audit) >= 1
    assert {"rank", "recorded", "suggested", "score", "tier"} <= set(res.audit.columns)
    assert "polygon_audit" in res.tables


def test_lineaments_and_scores(blocks):
    feats, grid, truth, code, faults = blocks
    det, E = lin.detect(feats, grid, min_length_m=800, geology=truth, unit_field="unit", faults=faults)
    assert len(det) and set(det["kind"]) <= set(lin.KINDS)
    assert ((det["azimuth"] >= 0) & (det["azimuth"] < 180)).all()
    # the unit contacts at x = 2500 and y = 2500 are long straight contacts
    ref = gpd.GeoDataFrame(geometry=[LineString([(2500, 0), (2500, 5000)]), LineString([(0, 2500), (5000, 2500)])])
    s = lin.evaluate(det, ref, grid.bounds, 150.0, n_random=3)
    assert s["recall"] > 0.6 and s["lift_recall"] > 1.5
    perfect = lin.fault_scores(ref, ref, 100.0)
    assert perfect["recall"] == pytest.approx(1.0) and perfect["precision"] == pytest.approx(1.0)
    assert lin.expressed_share(ref, truth, "unit", grid, 150.0) > 0.9
    assert lin.expressed_share(faults, truth, "unit", grid, 150.0) < 0.35     # only where they cross contacts


def test_alteration_unit_normalised_and_self_test(blocks):
    feats, grid, truth, code, faults = blocks
    K = np.ma.filled(feats["K"], np.nan).copy()
    d, _ = pipeline.fault_rasters(faults.iloc[[0]], grid, 2000.0)
    halo = d <= 200
    K[halo] *= 2.0                                                     # potassic halo along the first fault
    r = alt.run(K, feats["Th"], feats["U"], grid, truth, "unit", "potassic", z_min=2.0, faults=faults)
    det = r["anomaly"] == 0
    assert np.mean(det[halo]) > 0.5 and np.mean(det[~halo]) < 0.05
    assert r["summary"]["enrichment_near_faults"] > 2
    assert len(r["polygons"]) and "host" in r["polygons"].columns
    # unit-normalised: unit B (naturally K-rich) is not flagged as altered
    assert np.mean(det[(code == 1) & ~halo]) < 0.05
    st = alt.self_test(feats["K"], feats["Th"], feats["U"], grid, truth, "unit", faults, gains=(0.25, 1.0))
    assert st["recall"].iloc[-1] >= st["recall"].iloc[0]


def test_recommended_settings_do_no_harm_on_a_perfect_map(blocks):
    """The recommended settings (legacy evidence + safeguards + minimum change width) keep a correct map."""
    feats, grid, truth, code, faults = blocks
    p = pipeline.recommended(unit_field="unit", n_estimators=60, cv_folds=3, map_scale=25000, polygon_audit=False)
    res = pipeline.run(feats, grid, truth, p)
    assert res.summary["changed_fraction"] < 0.02
    assert "min_change_width_m" in res.summary
    assert pipeline.RECOMMENDED["legacy_evidence"] and pipeline.RECOMMENDED["min_change_width_m"] == 0.0


def test_evidence_generate_and_select(blocks):
    """Generated ratios are finite where defined; layers unrelated to the units (noise) are rejected, and adding
    them does not raise the spatially cross-validated accuracy."""
    from scipy import ndimage
    from gamma import validation as val
    from gamma.mapping import evidence as ev
    feats, grid, truth, code, faults = blocks
    gen = ev.generate(feats["K"], feats["Th"], feats["U"])
    assert {"lTh_K", "F", "Kd", "PC1", "pK"} <= set(gen)
    assert np.isfinite(gen["lTh_K"]).mean() > 0.9
    rng = np.random.default_rng(5)
    layers = dict(gen)
    layers["noise_white"] = rng.normal(size=grid.shape)
    sm = ndimage.gaussian_filter(rng.normal(size=grid.shape), 8)
    layers["noise_field"] = sm / sm.std()
    leg, labels = val.rasterize_classes(truth, "unit", grid)
    inner = pipeline.inner_labels(leg, 2)
    sel, tab = ev.select(layers, inner, inner >= 0, max_per_class=400)
    assert "noise_white" not in sel and "noise_field" not in sel
    st = dict(zip(tab["layer"], tab["status"]))
    assert st["noise_white"].startswith("rejected")
    assert tab.set_index("layer").loc["noise_white", "eps2"] < 0.05
    acc_sel = ev.cv_accuracy(layers, inner, inner >= 0, sel, max_per_class=400)
    acc_noise = ev.cv_accuracy(layers, inner, inner >= 0, sel + ["noise_white", "noise_field"], max_per_class=400)
    assert acc_noise <= acc_sel + 0.01


def test_ground_survey_evidence(blocks):
    """Ground survey: generated points have the three types; lithology points fix the observed unit and open a
    contradicted polygon so that a mislabelled block is corrected; fault points add fault segments."""
    feats, grid, truth, code, faults = blocks
    g = sc.ground_survey(truth, "unit", grid, faults=faults, n=40, seed=2)
    assert set(g["type"]) <= set(sc.GROUND_TYPES) and len(g) >= 35
    assert (g.loc[g["type"] == "contact", "unit"] != g.loc[g["type"] == "contact", "unit_b"]).all()
    # original map: one block recorded with a wrong unit; two field points inside it record the true unit
    wrong = truth.copy()
    i = 5
    true_u = wrong.at[i, "unit"]
    wrong.at[i, "unit"] = "A" if true_u != "A" else "B"
    cx, cy = wrong.geometry[i].centroid.x, wrong.geometry[i].centroid.y
    import geopandas as gpd
    from shapely.geometry import Point
    pts = gpd.GeoDataFrame(dict(type=["lithology", "lithology", "fault"], unit=[true_u, true_u, ""],
                                unit_b=["", "", ""], azimuth=[np.nan, np.nan, 90.0]),
                           geometry=[Point(cx - 200, cy), Point(cx + 200, cy + 150), Point(2500, 2500)])
    base = dict(unit_field="unit", n_estimators=60, map_scale=25000, cv_folds=3, min_change_width_m=-1.0,
                polygon_audit=False)
    r0 = pipeline.run(feats, grid, wrong, pipeline.Params(**base))
    r1 = pipeline.run(feats, grid, wrong, pipeline.Params(**base, ground=pts, ground_open_m=1500))
    from gamma import validation as val
    t, labels = val.rasterize_classes(truth, "unit", grid)
    blk = val.rasterize_classes(truth.iloc[[i]], "unit", grid)[0] >= 0

    def acc(res):
        lut = np.array([labels.index(l) for l in res.labels])
        return np.mean(lut[res.classes[blk]] == t[blk])
    assert acc(r1) >= acc(r0)
    assert acc(r1) > 0.5
    assert any("ground survey" in m for m in r1.messages)
    assert r1.labels == r0.labels                     # the internal 'opened' class is not in the result


def test_refine_faults_from_ground_points():
    """Fault points: on a mapped fault → confirmed; 500 m beside it with the same strike → the fault is relocated
    through the point; far away → a new segment; the pipeline returns the refined fault map."""
    import geopandas as gpd
    from shapely.geometry import LineString, Point
    from gamma.mapping import ground as gs
    faults = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (0, 4000)]), LineString([(3000, 0), (3000, 4000)])])
    pts = gpd.GeoDataFrame(dict(type=["fault", "fault", "fault"], unit=["", "", ""], unit_b=["", "", ""],
                                azimuth=[0.0, 2.0, 90.0]),
                           geometry=[Point(20, 1000), Point(3500, 2000), Point(8000, 8000)])
    out, n = gs.refine_faults(pts, faults, None)
    assert n == dict(added=1, relocated=1, confirmed=1)
    st = list(out["status"])
    assert st.count("original") == 1 and st.count("relocated (ground survey)") == 1
    assert st.count("added (ground survey)") == 1
    moved = out[out["status"] == "relocated (ground survey)"].geometry.iloc[0]
    assert abs(moved.coords[0][0] - 3500) < 1e-6                    # shifted 500 m onto the observed trace
    assert out[out["status"] == "original"]["confirmed"].iloc[0] == 1


def test_contacts_snapped_to_faults():
    """A fault separating two units becomes their contact exactly; a fault inside one unit changes nothing."""
    import geopandas as gpd
    import shapely
    from shapely.geometry import LineString, Point, Polygon, box
    from gamma.mapping.smooth import snap_to_faults
    ys = np.linspace(0, 4000, 41)
    wavy = [(1000 + 150 * np.sin(y / 400), y) for y in ys]                 # smoothed contact around x = 1000
    a = Polygon([(0, 0)] + wavy + [(0, 4000)])
    b = box(0, 0, 3000, 4000).difference(a)
    polys = gpd.GeoDataFrame(dict(unit=["A", "B"]), geometry=[a, b])
    faults = gpd.GeoDataFrame(geometry=[LineString([(1000, 300), (1000, 3700)]),      # the A | B contact
                                        LineString([(2200, 500), (2200, 3500)])])     # inside B
    out, km = snap_to_faults(polys, faults, "unit", tol_m=250.0)
    assert km > 3000
    def unit_at(x, y):
        hit = out[out.contains(Point(x, y))]
        return hit["unit"].iloc[0] if len(hit) else None
    for y in (600, 1200, 1900, 2600, 3300):
        assert unit_at(990, y) == "A" and unit_at(1010, y) == "B"
    assert unit_at(2190, 2000) == "B" and unit_at(2210, 2000) == "B"           # internal fault: untouched
    assert abs(out.geometry.area.sum() - 3000 * 4000) < 1.0                    # no gaps / overlaps
    assert out.geometry.union_all().area == pytest.approx(3000 * 4000, rel=1e-6)
