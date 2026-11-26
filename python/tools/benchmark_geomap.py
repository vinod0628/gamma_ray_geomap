"""Benchmark / validation of the ML geological-map refinement on the demo areas.

Design (docs/basis/10_method_validation.md): for each area the published geological map is taken as the TRUTH;
a coarse LEGACY map is simulated from it (modal filter = displaced, smoothed contacts; sieve = small units and
inliers removed). The refinement is trained on the legacy map only and then scored against the truth:

* all cells: overall / balanced accuracy, macro-F1, mean IoU, boundary F1 (tolerance 250 m), contact HD95;
* independent check points: stratified random sample of the truth (40 per unit) — accuracy of the refined and the
  legacy map at the same points, McNemar test;
* the same scores for the legacy map = the baseline the refinement must beat.

    .venv\\Scripts\\python.exe python\\tools\\benchmark_geomap.py [--areas a b] [--variants v1 v2] [--out table.csv]

Features are cached (kriged channels, log-ratios, DEM derivatives) in %TEMP%\\grs_benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from utils import geo_env  # noqa: E402

geo_env.isolate()
ROOT = HERE.parent
CACHE = Path(tempfile.gettempdir()) / "grs_benchmark"

AREAS = {          # area: (truth field, cell size)
    "usgs_ironton_missouri": ("UNIT", 150.0),
    "ireland_donegal": ("LITHGRP", 150.0),
    "curnamona_mt_painter": ("LITHGRP", 150.0),
}
# simulated legacy map: contacts displaced by a smooth random field (up to 600 m, correlation 6 km), light
# smoothing, small units removed (< 1.5 km²) — positional errors + missing detail of a smaller-scale map
LEGACY = dict(smooth_window=5, mmu_cells=150, shift_m=600.0, corr_m=6000.0)
BASE = dict(n_estimators=200, map_scale=500_000, target_scale=125_000, cv_folds=3, max_per_class=2000)

RADIO = ["K", "Th", "U", "TC", "lTh_K", "lU_Th", "lU_K"]
TERRAIN = ["dem", "slope", "tpi", "twi", "valley"]

VARIANTS = {
    # = pipeline.RECOMMENDED as used by the GUI: map scale unknown, line spacing from the survey ("ls")
    "recommended": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0, mrf_beta=2.0,
                        map_scale=0, target_scale=0, data_resolution_m="ls", smooth_contacts=True),
    # evidence layers: all generated gamma products (+ terrain), with / without irrelevant layers and the evidence test
    "rec_gen": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                    map_scale=0, target_scale=0, data_resolution_m="ls", features="GEN"),
    "rec_gen_noise": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                          map_scale=0, target_scale=0, data_resolution_m="ls", features="GEN+NOISE"),
    "rec_gen_noise_select": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0,
                                 mrf_beta=1.0, map_scale=0, target_scale=0, data_resolution_m="ls",
                                 features="GEN+NOISE", feature_selection=True),
    "rec_select": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                       map_scale=0, target_scale=0, data_resolution_m="ls", feature_selection=True),
    "rec_ground": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0, mrf_beta=2.0,
                       map_scale=0, target_scale=0, data_resolution_m="ls", ground=True),
    "recommended_raster_polys": dict(model="rf", legacy_evidence=True, auto_threshold=True, pair_lr_min=5.0,
                                     mrf_beta=1.0, map_scale=0, target_scale=0, data_resolution_m="ls",
                                     smooth_contacts=False),
    "rf": dict(model="rf"),
    "rf_radio_only": dict(model="rf", features=RADIO),
    "rf_model_only": dict(model="rf", fusion="none"),
    "rf_prior": dict(model="rf", fusion="prior"),
    "et": dict(model="et"),
    "hgb": dict(model="hgb"),
    "ens": dict(model="ens"),
    "rf_ctx": dict(model="rf", context_scales=(5, 11, 21)),
    "rf_smooth": dict(model="rf", proba_smooth_m=150.0),
    "rf_ctx_smooth": dict(model="rf", context_scales=(5, 11, 21), proba_smooth_m=150.0),
    "rf_clean": dict(model="rf", label_cleaning=True),
    "rf_lenient": dict(model="rf", p_min=0.4, margin_min=0.05),
    "hgb_ctx_smooth": dict(model="hgb", context_scales=(5, 11, 21), proba_smooth_m=150.0),
    "rf_ctx_smooth_cal": dict(model="rf", context_scales=(5, 11, 21), proba_smooth_m=150.0, auto_threshold=True),
    "rf_ctx_smooth_zone": dict(model="rf", context_scales=(5, 11, 21), proba_smooth_m=150.0, contact_zone_m=1000.0),
    "rf_cand": dict(model="rf", candidate_radius_m=1000.0),
    "rf_cand_cal": dict(model="rf", candidate_radius_m=1000.0, auto_threshold=True),
    "rf_ctx_cand_cal": dict(model="rf", context_scales=(5, 11, 21), candidate_radius_m=1000.0, auto_threshold=True),
    "rf_ctx_cand_cal_zone": dict(model="rf", context_scales=(5, 11, 21), candidate_radius_m=1000.0,
                                 auto_threshold=True, contact_zone_m=1000.0),
    "rf_prior_ctx": dict(model="rf", fusion="prior", context_scales=(5, 11, 21)),
    "rf_prior_ctx_cand": dict(model="rf", fusion="prior", context_scales=(5, 11, 21), candidate_radius_m=1000.0),
    "rf_ss": dict(model="rf", scale_space=(1, 2, 4, 8)),
    "rf_ss_mrf": dict(model="rf", scale_space=(1, 2, 4, 8), mrf_beta=1.0),
    "rf_cand_cal_mrf": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, mrf_beta=1.0),
    "rf_ss_cand_cal_mrf": dict(model="rf", scale_space=(1, 2, 4, 8), candidate_radius_m=1200.0, auto_threshold=True,
                               mrf_beta=1.0),
    "rf_prior_ss_mrf": dict(model="rf", fusion="prior", scale_space=(1, 2, 4, 8), mrf_beta=1.0),
    "rf_prior_ss_cand_mrf": dict(model="rf", fusion="prior", scale_space=(1, 2, 4, 8), candidate_radius_m=1200.0,
                                 mrf_beta=1.0),
    "et_ss_cand_cal_mrf": dict(model="et", scale_space=(1, 2, 4, 8), candidate_radius_m=1200.0,
                               auto_threshold=True, mrf_beta=1.0),
    "rf_cand_cal_lr": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0),
    "rf_cand_cal_lr_mrf": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0,
                               mrf_beta=1.0),
    "safe_clean": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                       label_cleaning=True),
    "audit_apply": dict(model="rf", polygon_audit=True, audit_apply=True, candidate_radius_m=1200.0,
                        auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0),
    "audit_safe": dict(model="rf", polygon_audit=True, candidate_radius_m=1200.0, auto_threshold=True,
                       pair_lr_min=5.0, mrf_beta=1.0),
    "safe_nofeat": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                        fault_feature=False),
    "rf_ss_cand_cal_lr_mrf": dict(model="rf", scale_space=(1, 2, 4, 8), candidate_radius_m=1200.0,
                                  auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0),
    "rf_buf_cand_cal_lr_mrf": dict(model="rf", buffer_m=600.0, candidate_radius_m=1200.0, auto_threshold=True,
                                   pair_lr_min=5.0, mrf_beta=1.0),
    "rf_buf_ss_cand_cal_lr_mrf": dict(model="rf", buffer_m=600.0, scale_space=(1, 2, 4, 8),
                                      candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0),
    "rf_prior_buf_cand_lr_mrf": dict(model="rf", fusion="prior", buffer_m=600.0, candidate_radius_m=1200.0,
                                     pair_lr_min=5.0, mrf_beta=1.0),
    # legacy map as evidence inside the model (augmented with displaced copies)
    "ev_mrf": dict(model="rf", legacy_evidence=True, fusion="none", mrf_beta=1.0),
    "ev_safe": dict(model="rf", legacy_evidence=True, candidate_radius_m=1200.0, auto_threshold=True,
                    pair_lr_min=5.0, mrf_beta=1.0),
    "ev_strict": dict(model="rf", legacy_evidence=True, candidate_radius_m=1200.0, auto_threshold=True,
                      target_precision=0.97, pair_lr_min=10.0, mrf_beta=1.0),
    "ev_zone": dict(model="rf", legacy_evidence=True, candidate_radius_m=1200.0, auto_threshold=True,
                    pair_lr_min=5.0, mrf_beta=1.0, contact_zone_m=1000.0, p_interior=0.95),
    "safe_open2": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                       min_change_width_m=750.0),
    "ev_open2": dict(model="rf", legacy_evidence=True, candidate_radius_m=1200.0, auto_threshold=True,
                     pair_lr_min=5.0, mrf_beta=1.0, min_change_width_m=750.0),
    "ev_open3": dict(model="rf", legacy_evidence=True, candidate_radius_m=1200.0, auto_threshold=True,
                     pair_lr_min=5.0, mrf_beta=1.0, min_change_width_m=1050.0),
    "safe_noopen": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0,
                        min_change_width_m=-1.0),
    "safe_strict": dict(model="rf", candidate_radius_m=1200.0, auto_threshold=True, target_precision=0.97,
                        pair_lr_min=10.0, mrf_beta=1.0),
    "ev_shift_mrf": dict(model="rf", legacy_evidence=True, evidence_shift_m="shift", fusion="none", mrf_beta=1.0),
    # positional-error-aware settings (buffer = expected displacement, candidate radius = 2 × displacement)
    "pe_cand_cal_lr_mrf": dict(model="rf", buffer_m="shift", candidate_radius_m="2shift", auto_threshold=True,
                               pair_lr_min=5.0, mrf_beta=1.0),
    "pe_ss_cand_cal_lr_mrf": dict(model="rf", buffer_m="shift", scale_space=(1, 2, 4, 8),
                                  candidate_radius_m="2shift", auto_threshold=True, pair_lr_min=5.0, mrf_beta=1.0),
    "pe_prior_cand_mrf": dict(model="rf", fusion="prior", buffer_m="shift", prior_sigma_m="shift",
                              candidate_radius_m="2shift", mrf_beta=1.0),
    "rf_ctx_smooth_cal_zone": dict(model="rf", context_scales=(5, 11, 21), proba_smooth_m=150.0, auto_threshold=True,
                                   contact_zone_m=1000.0),
    "ens_ctx_smooth": dict(model="ens", context_scales=(5, 11, 21), proba_smooth_m=150.0),
}


# demo test cases (demo_data/<area>/cases/, built by demo_data/_scripts/make_cases.py): the original map is read
# from the case folder instead of being simulated here
CASE = {"name": None, "faults": "none"}

FULL = {"usgs_ironton_missouri": 75.0, "ireland_donegal": 50.0}     # detailed-survey mode: cell ≈ ¼ line spacing
FULL_DIR = Path(tempfile.gettempdir()) / "grs_full"


def prepare(area: str, field: str, cell: float):
    """(features dict, grid, truth GeoDataFrame) — cached."""
    from gamma import formula, gridding, survey, terrain
    from utils.raster_tools import Grid, align_to_grid, read_raster
    from utils.vector_io import read_vector
    from rasterio.transform import Affine
    from rasterio.crs import CRS
    proc = ROOT / "demo_data" / area / "processed"
    truth = read_vector(str(proc / "geology.shp"))
    full = os.environ.get("GRS_BENCH_FULL") == "1"
    cdir = CACHE / f"{area}_{int(cell)}{'_full' if full else ''}"
    if (cdir / "features.npz").exists():
        z = np.load(cdir / "features.npz")
        meta = json.loads((cdir / "grid.json").read_text())
        grid = Grid(Affine(*meta["transform"][:6]), CRS.from_wkt(meta["crs"]), meta["width"], meta["height"])
        return {k: np.ma.masked_invalid(z[k]) for k in z.files}, grid, truth
    t0 = time.time()
    src = (FULL_DIR / area / "gamma.csv") if full else (proc / "gamma.csv")
    df, _ = survey.read_survey_file(str(src))
    df = survey.standardize(df, survey.guess_roles(df.columns))
    line_sp, _st = survey.estimate_spacing(df)
    grid = gridding.grid_for_points(df.x, df.y, cell, crs=truth.crs)
    feats = {}
    for c in ("K", "Th", "U", "TC"):
        feats[c] = gridding.interpolate(df.x, df.y, df[c], grid, "kriging", blank=line_sp * 1.2)
        print(f"   {area}: kriged {c} ({time.time() - t0:.0f}s)", flush=True)
    data = {k: np.ma.filled(v.astype(float), np.nan) for k, v in feats.items()}
    feats["lTh_K"] = formula.evaluate("log10(Th/K)", data, 0.05)
    feats["lU_Th"] = formula.evaluate("log10(U/Th)", data, 0.3)
    feats["lU_K"] = formula.evaluate("log10(U/K)", data, 0.05)
    dem, dg, _ = read_raster(str(proc / "dem.tif"))
    demg = np.ma.filled(align_to_grid(dem, dg, grid, "average"), np.nan)
    feats["dem"] = demg
    feats.update(terrain.derivatives(demg, cell, ["slope", "tpi", "twi", "valley"]))
    mask = np.isfinite(data["K"])
    out = {k: np.where(mask, np.ma.filled(np.ma.asarray(v, float), np.nan), np.nan) for k, v in feats.items()}
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cdir / "features.npz", **out)
    (cdir / "grid.json").write_text(json.dumps(dict(transform=list(grid.transform), crs=grid.crs.to_wkt(),
                                                    width=grid.width, height=grid.height)))
    print(f"   {area}: features ready ({time.time() - t0:.0f}s)", flush=True)
    return {k: np.ma.masked_invalid(v) for k, v in out.items()}, grid, truth


def evaluate_area(area: str, variants, seed: int = 0):
    from gamma import validation as val
    from gamma.mapping import pipeline
    field, cell = AREAS[area]
    feats, grid, truth = prepare(area, field, cell)
    from utils.vector_io import read_vector
    truth_arr, labels = val.rasterize_classes(truth, field, grid)
    cover = float(LEGACY.get("cover_fraction", 0.0))
    key_mask = None
    combined = CASE["name"] == "combined"         # one original map with all four error types (make_cases.py)
    cdir = ROOT / "demo_data" / area / "cases" / ("" if combined else str(CASE["name"]))
    bnd_mask = None
    if CASE["name"]:
        if CASE["name"].startswith("case4"):
            legacy_gdf = truth.copy()
        else:
            legacy_gdf = read_vector(str(cdir / "geology_original.shp"))
        legacy_gdf[field] = legacy_gdf[field].astype(str)
        legacy_arr, labels = val.rasterize_classes(legacy_gdf, field, grid, labels)
        cover = 1.0 if val.COVER_LABEL in labels else 0.0
        if cover:
            labels.remove(val.COVER_LABEL)
            labels.append(val.COVER_LABEL)
            legacy_arr, labels = val.rasterize_classes(legacy_gdf, field, grid, labels)
        from utils.raster_tools import rasterize_vector
        for kf in ("relabelled_polygons.shp", "2_mislabelled_polygons.shp"):
            if (cdir / "answer_key" / kf).exists():
                key_mask = rasterize_vector(read_vector(str(cdir / "answer_key" / kf)), grid, fill=0).astype(bool)
        if (cdir / "answer_key" / "3_boundary_errors.shp").exists():
            bnd_mask = rasterize_vector(read_vector(str(cdir / "answer_key" / "3_boundary_errors.shp")), grid,
                                        fill=0).astype(bool)
    else:
        lowness = -np.ma.filled(feats["tpi"], np.nan) if (cover > 0 and "tpi" in feats) else None
        legacy_gdf, legacy_arr, _ = val.generalize_map(truth, field, grid, cover_lowness=lowness, **LEGACY)
        if cover > 0:
            labels = list(labels) + [val.COVER_LABEL]      # cover never occurs in the truth -> counted as wrong
    faults = None
    if CASE["faults"] != "none":
        fp = ROOT / "demo_data" / area / "processed" / "faults.shp"
        if CASE["faults"] == "original" and (cdir / "faults_original.shp").exists():
            fp = cdir / "faults_original.shp"
        faults = read_vector(str(fp)) if fp.exists() else None
    valid = np.isfinite(np.ma.filled(feats["K"], np.nan))
    evalmask = (truth_arr >= 0) & (legacy_arr >= 0) & valid
    band = val.contact_band(truth_arr, cell, 1000.0) & evalmask          # cells within 1 km of a true contact
    cov_mask = evalmask & (legacy_arr == len(labels) - 1) if cover > 0 else np.zeros_like(evalmask)
    if key_mask is not None:
        key_mask &= evalmask
    if bnd_mask is not None:
        bnd_mask &= evalmask
    any_err = evalmask & ~(evalmask & (cov_mask | (key_mask if key_mask is not None else False)
                                       | (bnd_mask if bnd_mask is not None else False)))   # no-harm zone
    pts = val.stratified_points(truth, field, n_per_unit=40, seed=seed + 7)
    if (ROOT / "demo_data" / area / "cases" / "field_checkpoints.shp").exists() and combined:
        pts = read_vector(str(ROOT / "demo_data" / area / "cases" / "field_checkpoints.shp")).rename(
            columns={"lithology": field})                  # the project's own check points (25 per unit)
    from gamma import survey as _gs
    line_sp = float(_gs.estimate_spacing(pd.read_csv(ROOT / "demo_data" / area / "processed" / "gamma.csv"))[0])
    rows = []

    def score(name, arr, gdf, secs=np.nan, arr_labels=None):
        if arr_labels is not None:                        # recode to the truth's unit order (by name)
            lut = np.array([labels.index(l) if l in labels else -1 for l in arr_labels] + [-1])
            arr = lut[np.where(arr >= 0, arr, len(arr_labels))]
        a = np.where(evalmask, arr, -1)
        t = np.where(evalmask, truth_arr, -1)
        changed = evalmask & (arr != legacy_arr)
        gains = int((changed & (arr == truth_arr)).sum())
        losses = int((changed & (legacy_arr == truth_arr)).sum())
        cmp = val.compare_rasters(a, t, labels, cell, tolerance=250.0)["summary"]
        r = dict(area=area, variant=name, oa=cmp["overall_accuracy"], balanced=cmp["balanced_accuracy"],
                 macro_f1=cmp["macro_f1"], mean_iou=cmp["mean_iou"], boundary_f1=cmp["boundary_f1"],
                 hd95=cmp["contact_displacement_hd95"], quantity=cmp["quantity_disagreement"],
                 allocation=cmp["allocation_disagreement"], seconds=secs,
                 band_oa=float(np.mean(arr[band] == truth_arr[band])), gains=gains, losses=losses)
        if cov_mask.any():
            res_ = cov_mask & (arr != len(labels) - 1)
            r.update(cover_share=float(cov_mask.mean() / max(evalmask.mean(), 1e-9)),
                     cover_resolved=float(res_.sum() / cov_mask.sum()),
                     cover_precision=float(np.mean(arr[res_] == truth_arr[res_])) if res_.any() else np.nan,
                     cover_oa=float(np.mean(arr[cov_mask] == truth_arr[cov_mask])),
                     outside_cover_oa=float(np.mean(arr[evalmask & ~cov_mask] == truth_arr[evalmask & ~cov_mask])))
        if key_mask is not None and key_mask.any():
            r.update(key_share=float(key_mask.sum() / evalmask.sum()),
                     key_oa=float(np.mean(arr[key_mask] == truth_arr[key_mask])),
                     outside_key_oa=float(np.mean(arr[evalmask & ~key_mask] == truth_arr[evalmask & ~key_mask])))
        if bnd_mask is not None and bnd_mask.any():
            r.update(boundary_share=float(bnd_mask.sum() / evalmask.sum()),
                     boundary_oa=float(np.mean(arr[bnd_mask] == truth_arr[bnd_mask])))
        if combined:
            r["correct_zone_oa"] = float(np.mean(arr[any_err] == truth_arr[any_err]))
        if gdf is not None:
            pv = val.point_validation(pts, field, {"map": (gdf, field), "legacy": (legacy_gdf, field)})
            r["points_oa"] = pv["map"]["summary"]["overall_accuracy"]
            r["points_oa_legacy"] = pv["legacy"]["summary"]["overall_accuracy"]
            r["mcnemar_p"] = pv["mcnemar"]["p_value"]
        return r

    base_row = score("LEGACY (baseline)", legacy_arr, legacy_gdf)
    rows.append(base_row)
    print(f"  {area}: legacy OA {base_row['oa']:.3f}  band {base_row['band_oa']:.3f}  bF1 {base_row['boundary_f1']:.3f}  "
          f"points {base_row['points_oa']:.3f}", flush=True)
    from gamma.mapping import evidence as _ev
    gen = _ev.generate(feats["K"], feats["Th"], feats["U"], feats.get("TC"))
    loc = _ev.local_contrast(feats["K"], feats["Th"], feats["U"], cell)
    feats = dict(feats)
    for k_, v_ in gen.items():
        feats.setdefault(k_, v_)
    # irrelevant layers (no relation to the geology): white noise and smooth random fields (correlation 3 km)
    from scipy import ndimage as _nd
    rng_ = np.random.default_rng(seed + 99)
    vmask = np.isfinite(np.ma.filled(np.ma.asarray(feats["K"], float), np.nan))
    for i_ in range(2):
        feats[f"noise_white{i_ + 1}"] = np.where(vmask, rng_.normal(size=vmask.shape), np.nan)
        f_ = _nd.gaussian_filter(rng_.normal(size=vmask.shape), 3000.0 / cell)
        feats[f"noise_field{i_ + 1}"] = np.where(vmask, f_ / f_.std(), np.nan)
    for k_, v_ in loc.items():
        feats.setdefault(k_, v_)
    ground_gdf = None
    gp = ROOT / "demo_data" / area / "cases" / "ground_survey.shp"
    if gp.exists():                                  # ground points come from the TRUE map: also valid for no-harm
        ground_gdf = read_vector(str(gp))
    GEN = list(gen) + TERRAIN
    LOCAL = list(loc)
    NOISE = ["noise_white1", "noise_white2", "noise_field1", "noise_field2"]
    for v in variants:
        cfg = dict(VARIANTS[v])
        names = cfg.pop("features", RADIO + TERRAIN)
        if names == "BASE":
            names = RADIO + TERRAIN
        elif names == "GEN":
            names = GEN
        elif names == "BASE+LOCAL":
            names = RADIO + TERRAIN + LOCAL
        elif names == "GEN+LOCAL":
            names = GEN + LOCAL
        elif names == "GEN+NOISE":
            names = GEN + NOISE
        sh = LEGACY.get("shift_m", 600.0)
        cfg = {k: (2 * sh if val == "2shift" else sh if val == "shift" else line_sp if val == "ls" else val)
               for k, val in cfg.items()}
        if cover > 0:
            cfg["cover_units"] = (val.COVER_LABEL,)
        f = {k: feats[k] for k in names if k in feats}
        use_ground = bool(cfg.pop("ground", False))
        prm = pipeline.Params(unit_field=field, seed=seed, faults=faults, **{**BASE, **cfg},
                              ground=ground_gdf if use_ground else None)
        t0 = time.time()
        try:
            res = pipeline.run(f, grid, legacy_gdf, prm)
        except Exception as exc:  # noqa: BLE001
            print(f"  {v}: FAILED {exc}", flush=True)
            continue
        secs = time.time() - t0
        gdf = res.polygons.rename(columns={"unit": field})
        r = score(v, res.classes, gdf, secs, arr_labels=res.labels)
        r["cv_spatial_oa"] = res.summary.get("cv_spatial_overall_accuracy")
        r["cv_random_oa"] = res.summary.get("cv_random_overall_accuracy")
        r["changed"] = res.summary.get("changed_fraction")
        if res.audit is not None and key_mask is not None:
            from utils.raster_tools import rasterize_vector as _rv
            hit = []
            for g in res.audit.geometry:
                m = _rv(__import__("geopandas").GeoDataFrame(geometry=[g], crs=res.audit.crs), grid, fill=0) > 0
                hit.append(bool(key_mask[m].mean() > 0.5) if m.any() else False)
            hit = np.asarray(hit)
            strong = (res.audit["tier"] == "strong").to_numpy()
            r.update(suspects=len(hit), suspects_true=int(hit.sum()), strong=int(strong.sum()),
                     strong_true=int((hit & strong).sum()))
            print(f"  {v:22s} AUDIT: {len(hit)} suspects, {int(hit.sum())} truly mislabelled; strong tier "
                  f"{int(strong.sum())} ({int((hit & strong).sum())} true)", flush=True)
        if "evidence_layers" in res.tables:
            et = res.tables["evidence_layers"]
            r["evidence_selected"] = ",".join(et.loc[et["status"].str.startswith(("selected", "kept")), "layer"])
            print(f"  {v:22s} EVIDENCE selected: {r['evidence_selected']}", flush=True)
            print(f"  {v:22s} EVIDENCE rejected noise: "
                  f"{[n for n in NOISE if n in set(et['layer']) and n not in r['evidence_selected'].split(',')]}",
                  flush=True)
        r["n_features_in"] = len(f)
        if res.faults is not None and len(res.faults) and (ROOT / "demo_data" / area / "processed" / "faults.shp").exists():
            tf = read_vector(str(ROOT / "demo_data" / area / "processed" / "faults.shp"))
            def _fault_scores(fl, tol=300.0):
                tl = tf.geometry.union_all()
                ml = fl.geometry.union_all()
                rec = tl.intersection(ml.buffer(tol)).length / max(tl.length, 1e-9)
                pre = ml.intersection(tl.buffer(tol)).length / max(ml.length, 1e-9)
                return rec, pre
            if faults is not None and len(faults):
                r["fault_recall_orig"], r["fault_precision_orig"] = _fault_scores(faults)
            r["fault_recall"], r["fault_precision"] = _fault_scores(res.faults)
            print(f"  {v:22s} FAULTS (true length within 300 m): recall "
                  f"{r.get('fault_recall_orig', float('nan')):.3f} -> {r['fault_recall']:.3f}, precision "
                  f"{r.get('fault_precision_orig', float('nan')):.3f} -> {r['fault_precision']:.3f}", flush=True)
        rows.append(r)
        if "cover_resolved" in r:
            print(f"  {v:22s} COVER: resolved {r['cover_resolved']:.2f}, precision {r['cover_precision']:.3f}, "
                  f"cover OA {r['cover_oa']:.3f} (legacy 0), outside OA {r['outside_cover_oa']:.3f} "
                  f"(legacy {base_row['outside_cover_oa']:.3f})", flush=True)
        if combined:
            print(f"  {v:22s} BOUNDARY ERRORS: OA {r.get('boundary_oa', np.nan):.3f} (legacy "
                  f"{base_row.get('boundary_oa', np.nan):.3f});  CORRECT PART OF THE MAP: OA "
                  f"{r['correct_zone_oa']:.3f} (legacy {base_row['correct_zone_oa']:.3f})", flush=True)
        if "key_oa" in r:
            print(f"  {v:22s} MISLABELLED: OA inside {r['key_oa']:.3f} (legacy {base_row['key_oa']:.3f}), "
                  f"outside {r['outside_key_oa']:.3f} (legacy {base_row['outside_key_oa']:.3f})", flush=True)
        print(f"  {v:22s} OA {r['oa']:.3f} (Δ {r['oa'] - base_row['oa']:+.3f})  band {r['band_oa']:.3f} "
              f"(Δ {r['band_oa'] - base_row['band_oa']:+.3f})  gain/loss {r['gains']}/{r['losses']}  "
              f"bF1 {r['boundary_f1']:.3f}  "
              f"IoU {r['mean_iou']:.3f}  points {r['points_oa']:.3f} vs {r['points_oa_legacy']:.3f} "
              f"(p {r['mcnemar_p']:.3g})  {secs:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--areas", nargs="*", default=list(AREAS))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full", action="store_true",
                    help="detailed-survey mode: full-resolution surveys from %%TEMP%%\grs_full (see docs 10)")
    ap.add_argument("--cover", type=float, default=0.0,
                    help="share of the map relabelled as Q3-Q4 sediments in the simulated preliminary map")
    ap.add_argument("--shift", type=float, nargs="*", default=None,
                    help="legacy contact displacement(s) in m (sensitivity run); default: LEGACY['shift_m']")
    ap.add_argument("--case", default=None,
                    help="demo test case: 'combined' = demo_data/<area>/cases (all four error types in one map)")
    ap.add_argument("--faults", default="none", choices=["none", "true", "original"],
                    help="fault traces used as evidence: none, the true fault map, or the case's original map")
    ap.add_argument("--out", default=str(CACHE / "benchmark.csv"))
    a = ap.parse_args()
    CASE.update(name=a.case, faults=a.faults)
    if a.full:
        os.environ["GRS_BENCH_FULL"] = "1"
        for k, c in FULL.items():
            AREAS[k] = (AREAS[k][0], c)
        a.areas = [x for x in a.areas if x in FULL]
        LEGACY.update(smooth_window=9, mmu_cells=400)          # preliminary map: units < ~1 km² missing
    LEGACY["cover_fraction"] = a.cover
    rows = []
    for shift in (a.shift or [LEGACY["shift_m"]]):
        LEGACY["shift_m"] = float(shift)
        for area in a.areas:
            print(f"== {area}  " + (f"(case {a.case}, faults: {a.faults})" if a.case else
                                       f"(legacy contacts displaced up to {shift:.0f} m)"), flush=True)
            rr = evaluate_area(area, a.variants, a.seed)
            for r in rr:
                r["shift_m"] = float(shift)
                r["case"], r["faults"] = a.case, a.faults
            rows += rr
            pd.DataFrame(rows).to_csv(a.out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"\nwritten {a.out}")


if __name__ == "__main__":
    main()
