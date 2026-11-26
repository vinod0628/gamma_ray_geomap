"""Lineament / fault detection — case 4 'missing faults'.

Faults show in airborne radiometrics as straight breaks: offsets of units with different K / eTh / eU, alteration
or depletion along the fault zone (linear highs / lows); in the DEM as straight valleys or scarps; and in the
geological map as long STRAIGHT contacts (a fault juxtaposing two units is drawn as a contact even when the fault
itself is not mapped). Two candidate sources:

* ``survey``  — edge strength of the smoothed grids (Sobel gradient, normalised by the 98th percentile, maximum over
                the grids) → Canny hysteresis edges → probabilistic Hough segments;
* ``contacts`` — the contacts of the (original or refined) geological map → probabilistic Hough segments: only long
                straight runs of contact survive.

Segments near a MAPPED fault are labelled 'mapped fault'; the others are candidates — 'straight contact' (contact
source, or survey edge on a contact) or 'survey lineament' (survey edge away from contacts).

Scores are computed on rasters (distance transforms), which is fast and needs little memory: recall = share of the
reference fault length within ``tol_m`` of a detected segment, precision = share of the detected length within
``tol_m`` of a reference fault, both compared with randomly placed segments of the same lengths (chance level).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage

from utils.raster_tools import Grid

KINDS = ("mapped fault", "straight contact", "survey lineament")


def edge_strength(grids: Dict[str, np.ndarray], sigma_cells: float = 1.5) -> np.ndarray:
    out = None
    for _n, a in grids.items():
        arr = np.ma.filled(np.ma.asarray(a, float), np.nan)
        ok = np.isfinite(arr)
        if not ok.any():
            continue
        idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        filled = arr[tuple(idx)]
        sm = ndimage.gaussian_filter(filled, sigma_cells)
        g = np.hypot(ndimage.sobel(sm, 0), ndimage.sobel(sm, 1))
        g = g / (np.percentile(g[ok], 98) or 1.0)
        g[~ok] = 0
        out = g if out is None else np.maximum(out, g)
    if out is None:
        raise ValueError("no valid grid")
    return np.clip(out, 0, 3)


# ------------------------------------------------------------------------------------------- rasters
def line_raster(gdf, grid: Grid) -> np.ndarray:
    """Boolean raster of the cells touched by the lines (or polygon boundaries) of ``gdf``."""
    from rasterio.features import rasterize
    if gdf is None or not len(gdf):
        return np.zeros(grid.shape, bool)
    g = gdf.to_crs(grid.crs) if (gdf.crs is not None and grid.crs is not None and gdf.crs != grid.crs) else gdf
    geoms = [x for x in g.geometry if x is not None and not x.is_empty]
    if geoms and geoms[0].geom_type in ("Polygon", "MultiPolygon"):
        geoms = [x.boundary for x in geoms]
    if not geoms:
        return np.zeros(grid.shape, bool)
    return rasterize([(x, 1) for x in geoms], out_shape=grid.shape, transform=grid.transform, fill=0,
                     all_touched=True, dtype="uint8").astype(bool)


def contact_raster(polys, field: str, grid: Grid) -> np.ndarray:
    """Cells on a contact between two different units (the outer edge of the map is not a contact)."""
    from gamma import validation as val
    arr, _ = val.rasterize_classes(polys, field, grid)
    b = np.zeros(arr.shape, bool)
    for a1, a2, s1, s2 in ((arr[:, 1:], arr[:, :-1], np.s_[:, 1:], np.s_[:, :-1]),
                           (arr[1:, :], arr[:-1, :], np.s_[1:, :], np.s_[:-1, :])):
        d = (a1 != a2) & (a1 >= 0) & (a2 >= 0)
        b[s1] |= d
        b[s2] |= d
    return b


def _sample_line(line, grid: Grid, step: float):
    n = max(2, int(line.length / step) + 1)
    pts = [line.interpolate(t, normalized=True) for t in np.linspace(0, 1, n)]
    inv = ~grid.transform
    rc = [inv * (p.x, p.y) for p in pts]
    c = np.clip(np.floor([q[0] for q in rc]).astype(int), 0, grid.width - 1)
    r = np.clip(np.floor([q[1] for q in rc]).astype(int), 0, grid.height - 1)
    return r, c


def _hough(mask: np.ndarray, grid: Grid, min_length_m: float, max_gap_m: float, seed: int, threshold: int = 8):
    from shapely.geometry import LineString
    from skimage.transform import probabilistic_hough_line
    cell = grid.res[0]
    segs = probabilistic_hough_line(mask, threshold=threshold, line_length=max(3, int(min_length_m / cell)),
                                    line_gap=max(1, int(max_gap_m / cell)), rng=seed)
    t = grid.transform
    out = []
    for (c0, r0), (c1, r1) in segs:
        out.append(LineString([t * (c0 + 0.5, r0 + 0.5), t * (c1 + 0.5, r1 + 0.5)]))
    return out


# ------------------------------------------------------------------------------------------- detection
def detect(grids: Optional[Dict[str, np.ndarray]], grid: Grid, sigma_cells: float = 1.5,
           min_length_m: float = 1000.0, max_gap_m: float = 200.0, low_pct: float = 70, high_pct: float = 90,
           geology=None, unit_field: Optional[str] = None, use_contacts: bool = True, faults=None,
           tol_m: float = 300.0, seed: int = 0):
    """Lineaments from the survey grids and/or the straight contacts of ``geology``.

    Returns (GeoDataFrame: geometry, source, kind, strength, length_m, azimuth; edge-strength grid or None)."""
    import geopandas as gpd
    from skimage.feature import canny
    cell = grid.res[0]
    lines, source, strength = [], [], []
    E = None
    if grids:
        E = edge_strength(grids, sigma_cells)
        valid = E > 0
        lo, hi = np.percentile(E[valid], [low_pct, high_pct])
        edges = canny(E, sigma=0.8, low_threshold=lo, high_threshold=hi, mask=valid)
        for ln in _hough(edges, grid, min_length_m, max_gap_m, seed):
            r, c = _sample_line(ln, grid, cell)
            lines.append(ln)
            source.append("survey")
            strength.append(float(E[r, c].mean()))
    con = None
    if geology is not None and unit_field and len(geology):
        con = contact_raster(geology, unit_field, grid)
        if use_contacts:
            # straight runs only: longer minimum length and a small gap (contacts are continuous)
            for ln in _hough(con, grid, max(min_length_m, 1500.0), max(cell, max_gap_m / 2), seed + 1,
                             threshold=10):
                lines.append(ln)
                source.append("contacts")
                strength.append(np.nan)
    gdf = gpd.GeoDataFrame(dict(source=source, strength=strength), geometry=lines, crs=grid.crs)
    if not len(gdf):
        for k in ("kind", "length_m", "azimuth"):
            gdf[k] = []
        return gdf, E
    gdf = _dedupe(gdf, tol=max(cell, max_gap_m / 2))
    gdf["length_m"] = gdf.geometry.length.round(1)
    gdf["azimuth"] = [_azimuth(g) for g in gdf.geometry]
    d_con = ndimage.distance_transform_edt(~con) * cell if con is not None and con.any() else None
    fl = line_raster(faults, grid) if faults is not None else None
    d_flt = ndimage.distance_transform_edt(~fl) * cell if fl is not None and fl.any() else None
    kinds, on_contact = [], []
    for g, src in zip(gdf.geometry, gdf["source"]):
        r, c = _sample_line(g, grid, cell)
        sc = float(np.mean(d_con[r, c] <= tol_m)) if d_con is not None else 0.0
        sf = float(np.mean(d_flt[r, c] <= tol_m)) if d_flt is not None else 0.0
        on_contact.append(round(sc, 2))
        if sf >= 0.6:
            kinds.append("mapped fault")
        elif src == "contacts" or sc >= 0.6:
            kinds.append("straight contact")
        else:
            kinds.append("survey lineament")
    gdf["on_contact"] = on_contact
    gdf["kind"] = kinds
    srt = gdf["strength"].fillna(0) + gdf["length_m"] / max(gdf["length_m"].max(), 1)
    return gdf.iloc[np.argsort(-srt.to_numpy())].reset_index(drop=True), E


def _azimuth(line) -> float:
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    return float((np.degrees(np.arctan2(x1 - x0, y1 - y0)) + 180) % 180)


def _dedupe(gdf, tol: float):
    """Drop segments lying (almost) entirely within ``tol`` of a longer segment (survey segments first)."""
    import shapely
    geoms = gdf.geometry.to_numpy()
    order = np.lexsort((-gdf.geometry.length.to_numpy(), (gdf["source"] != "survey").to_numpy()))
    tree_geoms, kept = [], []
    for i in order:
        g = geoms[i]
        dup = False
        for j in kept:
            if shapely.distance(g, geoms[j]) > tol:
                continue
            if g.difference(geoms[j].buffer(tol)).length < 0.2 * g.length:
                dup = True
                break
        if not dup:
            kept.append(i)
    _ = tree_geoms
    return gdf.iloc[sorted(kept)].reset_index(drop=True)


# ------------------------------------------------------------------------------------------- scores
def _score_grid(a, b, tol_m: float) -> Grid:
    x0 = min(a.total_bounds[0], b.total_bounds[0]) - tol_m
    y0 = min(a.total_bounds[1], b.total_bounds[1]) - tol_m
    x1 = max(a.total_bounds[2], b.total_bounds[2]) + tol_m
    y1 = max(a.total_bounds[3], b.total_bounds[3]) + tol_m
    cell = max(tol_m / 4.0, np.sqrt((x1 - x0) * (y1 - y0) / 4e6))     # ≤ 4 M cells
    return Grid.from_bounds(x0, y0, x1, y1, cell, crs=a.crs)


def fault_scores(detected, reference, tol_m: float = 300.0, grid: Optional[Grid] = None) -> Dict[str, float]:
    """Length-based recall / precision / F1 of detected lineaments against reference faults (raster method)."""
    if detected is None or not len(detected) or reference is None or not len(reference):
        return dict(recall=0.0, precision=0.0, f1=0.0, reference_km=0.0, detected_km=0.0, tolerance_m=tol_m)
    g = grid or _score_grid(detected, reference, tol_m)
    D = line_raster(detected, g)
    R = line_raster(reference, g)
    cell = g.res[0]
    dD = ndimage.distance_transform_edt(~D) * cell
    dR = ndimage.distance_transform_edt(~R) * cell
    rec = float(np.mean(dD[R] <= tol_m)) if R.any() else 0.0
    prec = float(np.mean(dR[D] <= tol_m)) if D.any() else 0.0
    f1 = 2 * rec * prec / (rec + prec) if rec + prec > 0 else 0.0
    return dict(recall=rec, precision=prec, f1=f1, reference_km=float(reference.geometry.length.sum() / 1000),
                detected_km=float(detected.geometry.length.sum() / 1000), tolerance_m=tol_m)


def random_segments(like, bounds, seed: int = 0, n_rep: int = 1):
    """Random segments with the lengths of ``like`` inside ``bounds`` (chance level of the scores)."""
    import geopandas as gpd
    from shapely.geometry import LineString
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = bounds
    out = []
    for _ in range(n_rep):
        for l in like.geometry.length.to_numpy():
            cx, cy, a = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, np.pi)
            dx, dy = l / 2 * np.sin(a), l / 2 * np.cos(a)
            out.append(LineString([(cx - dx, cy - dy), (cx + dx, cy + dy)]))
    return gpd.GeoDataFrame(geometry=out, crs=like.crs)


def evaluate(detected, reference, bounds, tol_m: float = 300.0, n_random: int = 5, seed: int = 0) -> Dict:
    """Scores, the chance level (mean of ``n_random`` random layouts) and the lift (score / chance)."""
    s = fault_scores(detected, reference, tol_m)
    if not len(detected):
        return dict(s, recall_chance=0.0, precision_chance=0.0, lift_recall=np.nan, lift_precision=np.nan)
    rr = [fault_scores(random_segments(detected, bounds, seed + i), reference, tol_m) for i in range(n_random)]
    rc = float(np.mean([r["recall"] for r in rr]))
    pc = float(np.mean([r["precision"] for r in rr]))
    s.update(recall_chance=rc, precision_chance=pc, lift_recall=s["recall"] / rc if rc else np.nan,
             lift_precision=s["precision"] / pc if pc else np.nan)
    return s


def expressed_share(faults, geology, unit_field: str, grid: Grid, tol_m: float = 300.0) -> float:
    """Share of the fault length within ``tol_m`` of a contact of ``geology`` (faults that juxtapose different
    units; faults inside one unit cannot be seen in the map and only in the survey if the fault zone is altered)."""
    F = line_raster(faults, grid)
    if not F.any():
        return np.nan
    C = contact_raster(geology, unit_field, grid)
    d = ndimage.distance_transform_edt(~C) * grid.res[0]
    return float(np.mean(d[F] <= tol_m))


def per_fault_recall(detected, reference, tol_m: float = 300.0) -> pd.DataFrame:
    rows = []
    for i, g in enumerate(reference.geometry):
        ref = reference.iloc[[i]]
        r = fault_scores(detected, ref, tol_m)["recall"] if len(detected) else 0.0
        rows.append(dict(fault=i, length_km=g.length / 1000, recall=r))
    return pd.DataFrame(rows)


def rose(ax, gdf, bins: int = 18, color: str = "#3d8bfd"):
    """Length-weighted rose diagram of lineament azimuths on a polar matplotlib axis (0–180°, mirrored)."""
    az = np.radians(np.concatenate([gdf["azimuth"].to_numpy(), gdf["azimuth"].to_numpy() + 180]))
    w = np.concatenate([gdf["length_m"].to_numpy(), gdf["length_m"].to_numpy()])
    h, e = np.histogram(az, bins=2 * bins, range=(0, 2 * np.pi), weights=w)
    ax.bar(e[:-1], h, width=np.diff(e), align="edge", color=color, edgecolor="white", alpha=0.85)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticklabels([])
