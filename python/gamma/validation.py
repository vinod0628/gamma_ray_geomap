"""Accuracy assessment of classified (geological) maps — docs/basis/07_validation.md.

* :func:`confusion` / :func:`metrics`  — confusion matrix (rows = reference, columns = predicted), overall accuracy,
  balanced accuracy, macro-F1, per-class producer's (recall) / user's (precision) accuracy and F1, Cohen's κ
  (reported for comparison only — Pontius & Millones 2011) and quantity / allocation disagreement.
* :func:`spatial_folds`              — spatial block cross-validation folds (Roberts et al. 2017): square blocks
  of a given size are assigned to folds at random, so test samples are spatially separated from training samples.
* :func:`area_adjusted`              — area-weighted (stratified) accuracy with standard errors and the
  error-adjusted class areas (Olofsson et al. 2014) from a sample of reference points stratified by map class.
* :func:`compare_rasters`            — map-to-map comparison on a grid: per-unit IoU (Jaccard), boundary
  precision / recall / F1 within a distance tolerance and the 95th percentile contact displacement (HD95).
* :func:`mcnemar`                    — are two maps significantly different in accuracy at the same check points?
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def confusion(y_true, y_pred, labels: Optional[Sequence] = None) -> pd.DataFrame:
    yt = np.asarray(y_true, dtype=object).astype(str)
    yp = np.asarray(y_pred, dtype=object).astype(str)
    if labels is None:
        labels = sorted(set(yt) | set(yp))
    labels = [str(l) for l in labels]
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), np.int64)
    for a, b in zip(yt, yp):
        if a in idx and b in idx:
            m[idx[a], idx[b]] += 1
    return pd.DataFrame(m, index=pd.Index(labels, name="reference"), columns=pd.Index(labels, name="predicted"))


def metrics_from_matrix(cm: pd.DataFrame) -> Tuple[Dict[str, float], pd.DataFrame]:
    m = cm.to_numpy(float)
    n = m.sum()
    if n == 0:
        return dict(n=0), pd.DataFrame()
    diag = np.diag(m)
    rows, cols = m.sum(axis=1), m.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pa = diag / rows                                       # producer's accuracy (recall)
        ua = diag / cols                                       # user's accuracy (precision)
        f1 = 2 * pa * ua / (pa + ua)
    oa = diag.sum() / n
    pe = (rows * cols).sum() / n ** 2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else np.nan
    p = m / n
    quantity = 0.5 * np.abs(p.sum(axis=0) - p.sum(axis=1)).sum()
    allocation = (1 - oa) - quantity
    present = rows > 0
    out = dict(n=int(n), overall_accuracy=float(oa), balanced_accuracy=float(np.nanmean(pa[present])),
               macro_f1=float(np.nanmean(np.where(present, f1, np.nan))), kappa=float(kappa),
               quantity_disagreement=float(quantity), allocation_disagreement=float(allocation))
    per = pd.DataFrame(dict(unit=cm.index, reference_n=rows.astype(int), predicted_n=cols.astype(int),
                            correct=diag.astype(int), producers_accuracy=pa, users_accuracy=ua, f1=f1))
    return out, per


def metrics(y_true, y_pred, labels=None):
    cm = confusion(y_true, y_pred, labels)
    s, per = metrics_from_matrix(cm)
    return s, per, cm


def spatial_folds(x, y, block: float, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number (0 … k−1) of every sample: square blocks of side ``block`` randomly assigned to folds,
    balanced by the number of samples per fold."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    bx = np.floor((x - np.nanmin(x)) / block).astype(np.int64)
    by = np.floor((y - np.nanmin(y)) / block).astype(np.int64)
    key = bx * 1_000_003 + by
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq.size)
    load = np.zeros(k)
    fold_of_block = np.zeros(uniq.size, int)
    for b in order[np.argsort(-counts[order], kind="stable")]:      # largest blocks first, to the lightest fold
        f = int(np.argmin(load))
        fold_of_block[b] = f
        load[f] += counts[b]
    return fold_of_block[inv]


def random_folds(n: int, k: int = 5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n) % k)


def area_adjusted(cm_counts: pd.DataFrame, map_area: Dict[str, float]) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Olofsson et al. (2014) estimators. ``cm_counts``: rows = MAP class (strata), columns = REFERENCE class
    (sample counts); ``map_area``: mapped area of each class. Returns overall accuracy ± SE and per class user's /
    producer's accuracy and the error-adjusted area ± 95 % CI."""
    labels = list(cm_counts.index)
    n = cm_counts.to_numpy(float)
    A = np.array([float(map_area.get(l, 0.0)) for l in labels])
    W = A / A.sum() if A.sum() > 0 else np.zeros_like(A)
    ni = n.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = W[:, None] * n / ni[:, None]
    p = np.nan_to_num(p)
    oa = np.trace(p)
    ua = np.diag(p) / p.sum(axis=1)
    pa = np.diag(p) / p.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        var_oa = np.nansum(W ** 2 * ua * (1 - ua) / (ni - 1))
        area_adj = p.sum(axis=0) * A.sum()
        se_p = np.sqrt(np.nansum((W[:, None] ** 2) * (n / ni[:, None]) * (1 - n / ni[:, None]) / (ni[:, None] - 1),
                                 axis=0))
    per = pd.DataFrame(dict(unit=labels, map_area=A, users_accuracy=ua, producers_accuracy=pa,
                            adjusted_area=area_adj, adjusted_area_ci95=1.96 * se_p * A.sum()))
    return dict(overall_accuracy=float(oa), overall_accuracy_se=float(np.sqrt(var_oa))), per


def mcnemar(correct_a, correct_b) -> Dict[str, float]:
    """McNemar test (with continuity correction) for paired correctness of two maps at the same points."""
    from scipy.stats import chi2
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    if n01 + n10 == 0:
        return dict(only_a_correct=n01, only_b_correct=n10, chi2=0.0, p_value=1.0)
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return dict(only_a_correct=n01, only_b_correct=n10, chi2=float(stat), p_value=float(chi2.sf(stat, 1)))


# ------------------------------------------------------------------------------------------- map comparison
def _boundaries(cls: np.ndarray) -> np.ndarray:
    a = cls
    b = np.zeros(a.shape, bool)
    valid = a >= 0
    b[:, 1:] |= (a[:, 1:] != a[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    b[1:, :] |= (a[1:, :] != a[:-1, :]) & valid[1:, :] & valid[:-1, :]
    return b


def boundary_scores(pred: np.ndarray, ref: np.ndarray, cell: float, tolerance: float) -> Dict[str, float]:
    """Boundary precision / recall / F1 within ``tolerance`` (map units) and contact displacement statistics."""
    from scipy import ndimage
    bp, br = _boundaries(pred), _boundaries(ref)
    both = (pred >= 0) & (ref >= 0)
    bp &= both
    br &= both
    if not bp.any() or not br.any():
        return dict(boundary_precision=np.nan, boundary_recall=np.nan, boundary_f1=np.nan)
    d_to_ref = ndimage.distance_transform_edt(~br) * cell
    d_to_pred = ndimage.distance_transform_edt(~bp) * cell
    dp = d_to_ref[bp]
    dr = d_to_pred[br]
    prec = float(np.mean(dp <= tolerance))
    rec = float(np.mean(dr <= tolerance))
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return dict(boundary_precision=prec, boundary_recall=rec, boundary_f1=f1,
                contact_displacement_mean=float(np.mean(np.concatenate([dp, dr]))),
                contact_displacement_hd95=float(max(np.percentile(dp, 95), np.percentile(dr, 95))))


def compare_rasters(pred: np.ndarray, ref: np.ndarray, labels: Sequence[str], cell: float,
                    tolerance: Optional[float] = None) -> Dict:
    """Compare two class rasters (codes 0 … n−1 into ``labels``, −1 = NoData)."""
    ok = (pred >= 0) & (ref >= 0)
    lab = np.asarray(labels, dtype=object)
    s, per, cm = metrics(lab[ref[ok]], lab[pred[ok]], labels=list(labels))
    ious = []
    for i, l in enumerate(labels):
        a, b = (pred == i) & ok, (ref == i) & ok
        u = np.sum(a | b)
        ious.append(np.sum(a & b) / u if u else np.nan)
    per["iou"] = ious
    s["mean_iou"] = float(np.nanmean(ious))
    s.update(boundary_scores(pred, ref, cell, tolerance if tolerance else 2 * cell))
    s["tolerance"] = float(tolerance if tolerance else 2 * cell)
    return dict(summary=s, per_class=per, confusion=cm)


def rasterize_classes(gdf, field: str, grid, labels: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
    """Polygons -> class codes (−1 outside) on ``grid``; ``labels`` fixes the code order (others appended)."""
    from rasterio.features import rasterize
    vals = gdf[field].astype(str).to_numpy()
    labels = list(labels) if labels is not None else []
    for v in sorted(set(vals)):
        if v not in labels:
            labels.append(v)
    code = {l: i for i, l in enumerate(labels)}
    shapes = ((g, code[v]) for g, v in zip(gdf.geometry, vals) if g is not None and not g.is_empty)
    arr = rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=-1, dtype="int32")
    return arr, labels


def sample_polygons(points_gdf, polys_gdf, field: str) -> np.ndarray:
    """Value of ``field`` of the polygon containing each point (None outside)."""
    import geopandas as gpd
    pts = points_gdf[[points_gdf.geometry.name]].copy()
    if polys_gdf.crs is not None and pts.crs is not None and polys_gdf.crs != pts.crs:
        polys_gdf = polys_gdf.to_crs(pts.crs)
    j = gpd.sjoin(pts, polys_gdf[[field, polys_gdf.geometry.name]], how="left", predicate="within")
    j = j[~j.index.duplicated(keep="first")]
    return j[field].reindex(pts.index).to_numpy(dtype=object)


def point_validation(points_gdf, point_field: str, maps: Dict[str, Tuple[object, str]],
                     alias: Optional[Dict[str, str]] = None) -> Dict:
    """Validate one or more polygon maps against independent check points (field observations).

    ``maps``: name -> (GeoDataFrame, unit field). ``alias``: optional mapping of point lithology names to map
    unit names. Returns per-map summary / per-class tables / confusion and a McNemar test between the first two
    maps (e.g. refined vs legacy)."""
    ref = points_gdf[point_field].astype(str).str.strip().to_numpy(dtype=object)
    if alias:
        ref = np.array([alias.get(r, r) for r in ref], dtype=object)
    out, correct = {}, {}
    for name, (gdf, field) in maps.items():
        pred = sample_polygons(points_gdf, gdf, field)
        has = np.array([p is not None and p == p for p in pred])
        pred_s = np.array([str(p).strip() if h else "" for p, h in zip(pred, has)], dtype=object)
        labels = sorted(set(ref[has]) | set(pred_s[has]))
        s, per, cm = metrics(ref[has], pred_s[has], labels)
        k = int(np.trace(cm.to_numpy()))
        s["overall_accuracy_ci95_low"], s["overall_accuracy_ci95_high"] = wilson_interval(k, int(has.sum()))
        s["points_outside_map"] = int((~has).sum())
        lower = {l.lower() for l in gdf[field].astype(str)}
        s["reference_units_not_in_map"] = ", ".join(sorted({r for r in ref if r.lower() not in lower}))[:300]
        out[name] = dict(summary=s, per_class=per, confusion=cm)
        correct[name] = np.where(has, ref == pred_s, False)
    names = list(maps)
    if len(names) >= 2:
        out["mcnemar"] = mcnemar(correct[names[0]], correct[names[1]])
        out["mcnemar"]["maps"] = f"{names[0]} vs {names[1]}"
    return out


def summary_frame(summary: Dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame([(k, v) for k, v in summary.items()], columns=["metric", "value"])


# ------------------------------------------------------------------------------------------- experiments
def displace_classes(arr: np.ndarray, cell: float, shift_m: float, corr_m: float = 5000.0, seed: int = 0
                     ) -> np.ndarray:
    """Class raster resampled through a smooth random displacement field (amplitude ``shift_m``, correlation length
    ``corr_m``): every contact moves by up to ~shift_m — simulates the positional errors of a legacy map."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    h, w = arr.shape
    sig = max(1.0, corr_m / cell / 2)
    fields = []
    for _ in range(2):
        f = ndimage.gaussian_filter(rng.normal(size=(h, w)), sig, mode="reflect")
        f = f / (np.abs(f).max() or 1.0)
        fields.append(f * shift_m / cell)
    rr, cc = np.indices((h, w)).astype(float)
    r2 = np.clip(np.round(rr + fields[0]), 0, h - 1).astype(int)
    c2 = np.clip(np.round(cc + fields[1]), 0, w - 1).astype(int)
    out = arr[r2, c2]
    return np.where(arr >= 0, out, -1)


def contact_band(arr: np.ndarray, cell: float, width_m: float) -> np.ndarray:
    """True for cells within ``width_m`` of a contact of the class raster ``arr``."""
    from scipy import ndimage
    b = _boundaries(arr)
    return ndimage.distance_transform_edt(~b) * cell <= width_m


COVER_LABEL = "Q3-Q4 sediments"


def cover_patches(valid: np.ndarray, cell: float, fraction: float, corr_m: float = 3000.0, lowness=None,
                  low_weight: float = 1.0, min_cells: int = 50, seed: int = 0) -> np.ndarray:
    """Boolean mask of simulated Quaternary cover: a smooth random field (correlation ``corr_m``) plus a preference
    for low ground (``lowness``: e.g. −TPI or a valley index, any scale), thresholded so that ``fraction`` of the
    valid cells are covered; patches smaller than ``min_cells`` are removed."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.normal(size=valid.shape), max(1.0, corr_m / cell / 2), mode="reflect")
    f = (f - f[valid].mean()) / (f[valid].std() or 1.0)
    if lowness is not None:
        lw = np.asarray(lowness, float)
        ok = np.isfinite(lw) & valid
        if ok.any():
            z = np.where(ok, (lw - np.nanmean(lw[ok])) / (np.nanstd(lw[ok]) or 1.0), 0.0)
            f = f + low_weight * ndimage.gaussian_filter(z, 2.0)
    thr = np.quantile(f[valid], 1 - fraction) if valid.any() else np.inf
    cov = valid & (f >= thr)
    lab, n = ndimage.label(cov)
    if n:
        sizes = ndimage.sum(cov, lab, index=np.arange(1, n + 1))
        cov &= np.isin(lab, np.flatnonzero(sizes >= min_cells) + 1)
    return cov


def generalize_map(gdf, field: str, grid, smooth_window: int = 9, mmu_cells: int = 200, simplify: float = 0.0,
                   shift_m: float = 0.0, corr_m: float = 5000.0, seed: int = 0, cover_fraction: float = 0.0,
                   cover_lowness=None, cover_label: str = COVER_LABEL):
    """Simulate a smaller-scale (coarser) version of a geological map: rasterise on ``grid``, modal filter
    (``smooth_window`` cells — smooths and displaces contacts), sieve patches smaller than ``mmu_cells`` (small
    units / inliers disappear), polygonise, simplify. Used to test whether the ML refinement recovers detail that a
    coarse legacy map lacks (doc 07, method validation)."""
    from gamma.mapping.pipeline import majority_filter, sieve, to_polygons
    arr, labels = rasterize_classes(gdf, field, grid)
    if shift_m > 0:
        arr = displace_classes(arr, grid.res[0], shift_m, corr_m, seed)
    out = majority_filter(arr, len(labels), smooth_window)
    out = sieve(out, mmu_cells)
    if cover_fraction > 0:                       # bedrock hidden under mapped Quaternary sediments
        labels = list(labels) + [cover_label]
        cov = cover_patches(out >= 0, grid.res[0], cover_fraction, lowness=cover_lowness,
                            min_cells=max(10, mmu_cells // 2), seed=seed + 17)
        out = np.where(cov, len(labels) - 1, out)
    polys = to_polygons(out, grid, labels, simplify or 0.25 * grid.res[0])
    polys = polys.rename(columns={"unit": field})
    # the raster of the legacy POLYGONS (what a user of the map — and the refinement — actually sees)
    arr2, lab2 = rasterize_classes(polys, field, grid)
    lut = np.array([labels.index(l) if l in labels else -1 for l in lab2] + [-1])
    out = lut[np.where(arr2 >= 0, arr2, len(lab2))]
    return polys, out, labels


def stratified_points(gdf, field: str, n_per_unit: int = 50, seed: int = 0, min_area_frac: float = 0.0):
    """Random check points stratified by unit (equal number per unit, uniformly inside its polygons)."""
    import geopandas as gpd
    from shapely.geometry import Point
    rng = np.random.default_rng(seed)
    rows = []
    total = gdf.geometry.area.sum()
    for unit, g in gdf.groupby(field):
        geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
        if geom.is_empty or geom.area < min_area_frac * total:
            continue
        x0, y0, x1, y1 = geom.bounds
        got, tries = 0, 0
        from shapely.prepared import prep
        pg = prep(geom)
        while got < n_per_unit and tries < 200:
            xs = rng.uniform(x0, x1, 4 * n_per_unit)
            ys = rng.uniform(y0, y1, 4 * n_per_unit)
            for x, y in zip(xs, ys):
                if pg.contains(Point(x, y)):
                    rows.append((unit, x, y))
                    got += 1
                    if got >= n_per_unit:
                        break
            tries += 1
    df = pd.DataFrame(rows, columns=[field, "x", "y"])
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs=gdf.crs)


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95 % Wilson score interval of a proportion k / n (better than ±1.96·SE for small n or extreme p)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def sample_size(map_area: Dict[str, float], expected_ua: Dict[str, float] = None, target_se: float = 0.02) -> int:
    """Total sample size for a stratified random sample that estimates overall accuracy with standard error
    ``target_se`` (Olofsson et al. 2014, eq. 13: n = (Σ W_i S_i / S(Ô))², S_i = √(U_i (1 − U_i)))."""
    labels = list(map_area)
    A = np.array([map_area[l] for l in labels], float)
    W = A / A.sum()
    U = np.array([(expected_ua or {}).get(l, 0.8) for l in labels], float)
    S = np.sqrt(U * (1 - U))
    return int(np.ceil((np.sum(W * S) / target_se) ** 2))


def sample_design(gdf, field: str, target_se: float = 0.02, expected_ua: float = 0.8, min_per_unit: int = 20,
                  changed_field: Optional[str] = None, changed_share: float = 0.25, seed: int = 0):
    """Stratified random check-point design for the field validation of a map.

    Returns (points GeoDataFrame with stratum / id / x / y, allocation table). Total n from :func:`sample_size`,
    allocated proportionally to the mapped area with at least ``min_per_unit`` per unit (Olofsson et al. 2014
    recommend extra points for small strata); optionally ``changed_share`` of the points placed in polygons flagged
    in ``changed_field`` (the map revisions — analysed as a separate stratum)."""
    import geopandas as gpd
    areas = gdf.assign(_a=gdf.geometry.area).groupby(field)["_a"].sum().to_dict()
    n = sample_size(areas, {k: expected_ua for k in areas}, target_se)
    tot = sum(areas.values())
    alloc = {k: max(min_per_unit, int(round(n * a / tot))) for k, a in areas.items()}
    parts, rows = [], []
    for i, (unit, k) in enumerate(alloc.items()):
        sub = gdf[gdf[field] == unit]
        pts = stratified_points(sub, field, n_per_unit=k, seed=seed + i)
        pts["stratum"] = str(unit)
        parts.append(pts)
        rows.append(dict(unit=unit, area_km2=areas[unit] / 1e6, weight=areas[unit] / tot, points=len(pts)))
    if changed_field and changed_field in gdf.columns:
        ch = gdf[gdf[changed_field].astype(int) == 1]
        if len(ch):
            k = int(round(changed_share * n))
            cp = stratified_points(ch.assign(_c="changed"), "_c", n_per_unit=k, seed=seed + 99)
            cp = cp.rename(columns={"_c": field})
            cp[field] = sample_polygons(cp, gdf, field)
            cp["stratum"] = "changed polygons"
            parts.append(cp)
            rows.append(dict(unit="changed polygons (extra)", area_km2=ch.geometry.area.sum() / 1e6, weight=np.nan,
                             points=len(cp)))
    out = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=gdf.crs)
    out = out.rename(columns={field: "map_unit"})
    out.insert(0, "point_id", np.arange(1, len(out) + 1))
    out["observed"] = ""                                  # to be filled in the field
    return out, pd.DataFrame(rows), n


def self_test(features: Dict[str, np.ndarray], grid, geology, field: str, params, shift_m: float = 500.0,
              mmu_cells: int = 100, smooth_window: int = 5, n_points: int = 30, seed: int = 0, progress=None) -> Dict:
    """Method self-test on the user's own data: the legacy map is taken as the truth, a degraded version (contacts
    displaced up to ``shift_m``, small units removed) is refined with ``params`` and both are scored against the
    truth (all cells, 1 km contact band, independent stratified check points, McNemar). Tells how much the
    refinement can be trusted in this area before it is applied to the real legacy map."""
    from dataclasses import replace
    from gamma.mapping import pipeline
    cell = grid.res[0]
    truth_arr, labels = rasterize_classes(geology, field, grid)
    leg_gdf, leg_arr, _ = generalize_map(geology, field, grid, smooth_window=smooth_window, mmu_cells=mmu_cells,
                                         shift_m=shift_m, seed=seed)
    leg_gdf = leg_gdf[[field, leg_gdf.geometry.name]]
    res = pipeline.run(features, grid, leg_gdf, replace(params, unit_field=field), progress=progress)
    lut = np.array([labels.index(l) if l in labels else -1 for l in res.labels] + [-1])
    ref = lut[np.where(res.classes >= 0, res.classes, len(res.labels))]
    valid = np.isfinite(np.ma.filled(np.ma.asarray(next(iter(features.values())), float), np.nan))
    m = (truth_arr >= 0) & (leg_arr >= 0) & valid
    band = contact_band(truth_arr, cell, 1000.0) & m
    rows = []
    pts = stratified_points(geology, field, n_per_unit=n_points, seed=seed + 7)
    refined_gdf = res.polygons.rename(columns={"unit": field})
    pv = point_validation(pts, field, {"refined": (refined_gdf, field), "degraded legacy": (leg_gdf, field)})
    for name, arr in (("degraded legacy", leg_arr), ("refined", ref)):
        a = np.where(m, arr, -1)
        t = np.where(m, truth_arr, -1)
        s = compare_rasters(a, t, labels, cell, tolerance=max(2 * cell, 250.0))["summary"]
        rows.append(dict(map=name, cells_oa=s["overall_accuracy"], contact_band_oa=float(np.mean(arr[band] ==
                                                                                                truth_arr[band])),
                         balanced_accuracy=s["balanced_accuracy"], mean_iou=s["mean_iou"],
                         boundary_f1=s["boundary_f1"], points_oa=pv[name]["summary"]["overall_accuracy"]))
    changed = m & (ref != leg_arr)
    summary = dict(changed_cells=int(changed.sum()), gains=int((changed & (ref == truth_arr)).sum()),
                   losses=int((changed & (leg_arr == truth_arr)).sum()),
                   mcnemar_p=pv["mcnemar"]["p_value"], shift_m=shift_m)
    summary["net_gain_pct_of_changes"] = 100.0 * (summary["gains"] - summary["losses"]) / max(1, summary["changed_cells"])
    return dict(table=pd.DataFrame(rows), summary=summary, refined=res, degraded=leg_gdf, truth_points=pts)
