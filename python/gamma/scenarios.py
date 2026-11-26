"""Simulated 'original' geological maps derived from a true (reference) map — test cases for the refinement.

The published map is taken as the truth; an original (preliminary) map with a known type of error is derived from
it, the refinement is run on the original map + survey, and the result is scored against the truth
(docs/basis/10_method_validation.md, tools/benchmark_geomap.py, demo_data/scenarios/).

* ``cover``        case 1 — lithological contacts not confirmed (hidden) by sediments: ≈ ``fraction`` of the map,
                   preferably low ground, is mapped as "Q3-Q4 sediments" and the bedrock contacts below are unknown
* ``mislabel``     case 2 — lithology recorded incorrectly: whole polygons (≈ ``fraction`` of the area) carry a
                   wrong unit, preferably a neighbouring unit (the usual mapping confusion)
* ``boundaries``   case 3 — boundaries recorded incorrectly: every contact displaced by a smooth random field
                   (up to ``shift_m``), small units lost
* ``faults``       case 4 — missing faults: a share of the fault lines is removed from the fault map
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage
import pandas as pd

from gamma import validation as val

CASES = {"cover": "Case 1 — lithological contacts not confirmed (hidden by Q3–Q4 sediments)",
         "mislabel": "Case 2 — lithology recorded incorrectly in some areas",
         "boundaries": "Case 3 — boundaries between lithologies recorded incorrectly",
         "faults": "Case 4 — missing faults"}
CASE_DIRS = {"cover": "case1_cover", "mislabel": "case2_mislabel", "boundaries": "case3_boundaries",
             "faults": "case4_faults"}


def mislabel_polygons(gdf, field: str, fraction: float = 0.15, min_area_m2: float = 2.5e5, seed: int = 0):
    """Copy of ``gdf`` in which polygons covering ≈ ``fraction`` of the area are assigned a wrong unit (a unit that
    touches the polygon when possible). Returns (map, list of changed polygon indices)."""
    rng = np.random.default_rng(seed)
    g = gdf.reset_index(drop=True).copy()
    g["_area"] = g.geometry.area
    total = g["_area"].sum()
    cand = g.index[g["_area"] >= min_area_m2].to_numpy()
    rng.shuffle(cand)
    units = g[field].astype(str).unique().tolist()
    sindex = g.sindex
    changed, done = [], 0.0
    for i in cand:
        if done >= fraction * total:
            break
        if g.at[i, "_area"] > 0.25 * fraction * total:        # one huge polygon would dominate the case
            continue
        own = str(g.at[i, field])
        nb = [str(g.at[j, field]) for j in sindex.query(g.geometry[i], predicate="touches") if j != i]
        nb = [u for u in nb if u != own]
        choices = nb if nb else [u for u in units if u != own]
        if not choices:
            continue
        new = choices[int(rng.integers(len(choices)))]
        changed.append(dict(true_unit=own, recorded=new, area_ha=round(g.at[i, "_area"] / 1e4, 1),
                            geometry=g.geometry[i]))
        g.at[i, field] = new
        done += g.at[i, "_area"]
    g = g.drop(columns="_area")
    # merge touching polygons of the same unit (the original map would not show the internal boundary)
    g = g.dissolve(by=field, as_index=False).explode(index_parts=False).reset_index(drop=True)
    import geopandas as gpd
    key = gpd.GeoDataFrame(changed, geometry="geometry", crs=gdf.crs) if changed else         gpd.GeoDataFrame(dict(true_unit=[], recorded=[], area_ha=[]), geometry=[], crs=gdf.crs)
    return g, key


def cover_original(truth, field: str, grid, fraction: float = 0.2, lowness=None, seed: int = 0,
                   corr_m: float = 3000.0, min_area_m2: float = 2.0e5):
    """Case 1: the true map with ≈ ``fraction`` of its area (preferably low ground — ``lowness`` on ``grid``, e.g.
    −TPI) covered by "Q3-Q4 sediments". Contacts outside the cover stay exactly as in the true map (vector overlay).
    Returns (original map, cover polygons)."""
    import geopandas as gpd
    from gamma.mapping.smooth import smooth_polygons
    arr, _lab = val.rasterize_classes(truth, field, grid)
    cell = grid.res[0]
    cov = val.cover_patches(arr >= 0, cell, fraction, corr_m=corr_m, lowness=lowness,
                            min_cells=max(10, int(min_area_m2 / cell ** 2)), seed=seed + 17)
    cp = smooth_polygons(np.where(cov, 0, -1).astype(np.int32), grid, [val.COVER_LABEL], 0.75 * cell)
    cp = cp.rename(columns={"unit": field})[[field, cp.geometry.name]]
    cp["geometry"] = cp.geometry.buffer(0)
    t = truth[[field, truth.geometry.name]].copy()
    t[field] = t[field].astype(str)
    rest = gpd.overlay(t, cp[[cp.geometry.name]], how="difference", keep_geom_type=True)
    out = pd.concat([rest, cp], ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry=out.geometry.name, crs=truth.crs).explode(index_parts=False)
    out = out[out.geometry.area > 1.0].reset_index(drop=True)
    return out, cp


def drop_faults(faults, fraction: float = 0.5, min_length_m: float = 1000.0, seed: int = 0):
    """(faults kept in the original map, faults removed = the 'missing' faults to be found)."""
    rng = np.random.default_rng(seed)
    f = faults.reset_index(drop=True).copy()
    f = f[f.geometry.length >= min_length_m] if min_length_m else f
    pick = rng.random(len(f)) < fraction
    return f[~pick].reset_index(drop=True), f[pick].reset_index(drop=True)


def make_original(truth, field: str, grid, case: str, seed: int = 0, faults=None, lowness=None,
                  **kw) -> Tuple[object, Dict]:
    """Original map for one case. Returns (original polygons — or faults for case 3, info dict)."""
    info: Dict = dict(case=case)
    if case == "mislabel":
        g, key = mislabel_polygons(truth[[field, truth.geometry.name]], field, kw.get("fraction", 0.15), seed=seed)
        info.update(polygons_relabelled=len(key), relabelled_km2=float(key.geometry.area.sum() / 1e6), key=key)
        return g, info
    if case == "boundaries":
        g, _a, _l = val.generalize_map(truth, field, grid, smooth_window=kw.get("smooth_window", 3),
                                       mmu_cells=kw.get("mmu_cells", 20), shift_m=kw.get("shift_m", 500.0),
                                       corr_m=kw.get("corr_m", 4000.0), seed=seed)
        info.update(shift_m=kw.get("shift_m", 500.0))
        return g[[field, g.geometry.name]], info
    if case == "cover":
        g, cp = cover_original(truth, field, grid, kw.get("fraction", 0.2), lowness, seed=seed)
        info.update(cover_fraction=kw.get("fraction", 0.2), cover_km2=float(cp.geometry.area.sum() / 1e6), key=cp)
        return g, info
    if case == "faults":
        if faults is None or not len(faults):
            raise ValueError("case 3 needs the true fault map")
        kept, missing = drop_faults(faults, kw.get("fraction", 0.5), seed=seed)
        info.update(faults_kept=len(kept), faults_missing=len(missing),
                    missing_length_km=float(missing.geometry.length.sum() / 1000))
        return (kept, missing), info
    raise ValueError(f"unknown case {case}")


# ============================================================================================ combined test case
COMBINED_KEYS = {"cover": "1_cover_areas", "mislabel": "2_mislabelled_polygons",
                 "boundaries": "3_boundary_errors", "faults": "4_fault_errors"}


def _mask_polygons(mask: np.ndarray, grid, label: str):
    from gamma.mapping.smooth import smooth_polygons
    g = smooth_polygons(np.where(mask, 0, -1).astype(np.int32), grid, [label], simplify=0.75 * grid.res[0])
    g = g[["unit", g.geometry.name]].rename(columns={"unit": "error"})
    g["area_ha"] = np.round(g.geometry.area / 1e4, 1)
    return g.reset_index(drop=True)


def _mirror_band(arr: np.ndarray, grid, line, width_m: float, side: int, band=None):
    """Cells within ``width_m`` of ``line`` on ``side`` (+1 = left of the line direction, −1 = right) take the label
    of their mirror point across the line: the units are drawn continuous across a fault the mapper did not see (no
    juxtaposition / offset). Returns the mask of cells whose label changed."""
    import shapely
    x0, y0, x1, y1 = line.bounds
    t = grid.transform
    cell = float(grid.res[0])
    c0 = max(0, int((x0 - width_m - t.c) / cell))
    c1 = min(grid.width, int((x1 + width_m - t.c) / cell) + 1)
    r0 = max(0, int((t.f - (y1 + width_m)) / cell))
    r1 = min(grid.height, int((t.f - (y0 - width_m)) / cell) + 1)
    if c1 <= c0 or r1 <= r0:
        return np.zeros(arr.shape, bool)
    cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    px, py = t.c + (cc + 0.5) * cell, t.f - (rr + 0.5) * cell
    pts = shapely.points(px.ravel(), py.ravel())
    loc = shapely.line_locate_point(line, pts)
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, loc))
    q2 = shapely.get_coordinates(shapely.line_interpolate_point(line, np.minimum(loc + 1.0, line.length)))
    p_ = np.column_stack([px.ravel(), py.ravel()])
    tx, ty = q2[:, 0] - q[:, 0], q2[:, 1] - q[:, 1]
    cross = tx * (p_[:, 1] - q[:, 1]) - ty * (p_[:, 0] - q[:, 0])
    dist = np.hypot(p_[:, 0] - q[:, 0], p_[:, 1] - q[:, 1])
    sel = (loc > 0) & (loc < line.length) & (dist <= width_m) & (np.sign(cross) == side) & (dist > 0.5 * cell)
    m = 2 * q - p_                                                       # mirror point across the fault
    mc = np.floor((m[:, 0] - t.c) / cell).astype(int)
    mr = np.floor((t.f - m[:, 1]) / cell).astype(int)
    sel &= (mc >= 0) & (mc < grid.width) & (mr >= 0) & (mr < grid.height)
    ri, ci = rr.ravel()[sel], cc.ravel()[sel]
    src = arr[mr[sel], mc[sel]].copy()
    ok = (src >= 0) & (arr[ri, ci] >= 0)
    if band is not None:
        ok &= band[ri, ci]
    out = np.zeros(arr.shape, bool)
    out[ri[ok], ci[ok]] = arr[ri[ok], ci[ok]] != src[ok]
    arr[ri[ok], ci[ok]] = src[ok]
    return out


def make_combined(truth, field: str, grid, faults=None, lowness=None, seed: int = 0, shift_m: float = 1200.0,
                  corr_m: float = 4000.0, mislabel_fraction: float = 0.04, cover_fraction: float = 0.12,
                  fault_fraction: float = 0.5, fault_shift_fraction: float = 0.3, fault_shift_m=(300.0, 600.0),
                  fault_band_m: float = 600.0, min_unit_m2: float = 2.0e5):
    """ONE original map with all four error types at the same time (as a real preliminary map):

    3 boundaries displaced (smooth random field ≤ ``shift_m``, units < ``min_unit_m2`` lost) — the most frequent
      error of a preliminary map;
    4 faults: ≈ ``fault_fraction`` of the traces missing — the mapper drew the units continuous across them (cells
      within ``fault_band_m`` on one side take the mirrored labels: no juxtaposition / offset); ≈
      ``fault_shift_fraction`` of the remaining traces displaced by ``fault_shift_m`` — the contact along the fault
      moves with it. Both are displaced boundaries in the geological map, too;
    2 a few whole polygons recorded with a wrong (neighbouring) unit (≈ ``mislabel_fraction`` of the area);
    1 low ground covered by "Q3-Q4 sediments" (≈ ``cover_fraction``).

    Contacts are smooth (no raster staircase). Answer keys, one per error type and without overlaps (the cover hides
    what is below it; a mislabelled polygon is not also a boundary error): ``keys`` = cover, mislabel, boundaries
    (field ``cause``: contact displaced / fault missing or displaced), faults (missing traces and the TRUE position
    of the displaced ones). Returns (original map, faults of the original map or None, keys, info).
    """
    import geopandas as gpd
    import pandas as pd_
    from shapely import affinity
    from gamma.mapping.pipeline import majority_filter, sieve
    from gamma.mapping.smooth import smooth_polygons
    rng = np.random.default_rng(seed + 5)
    cell = float(grid.res[0])
    t = truth[[field, truth.geometry.name]].copy()
    t[field] = t[field].astype(str)
    arr, labels = val.rasterize_classes(t, field, grid)
    # 3 — displaced boundaries
    d = val.displace_classes(arr, cell, shift_m, corr_m, seed + 3)
    d = majority_filter(d, len(labels), 3)
    d = sieve(d, max(1, int(round(min_unit_m2 / cell ** 2))))
    d = np.where(arr >= 0, d, -1).astype(np.int32)
    # 4 — missing / displaced faults and their effect on the contacts
    out_faults, fault_key = None, None
    fault_cells = np.zeros(arr.shape, bool)
    if faults is not None and len(faults):
        f = faults[[faults.geometry.name]].explode(index_parts=False).reset_index(drop=True)
        f = f[f.geometry.geom_type == "LineString"]
        kept, missing = drop_faults(f, fault_fraction, seed=seed + 4)
        for g_ in missing.geometry:
            fault_cells |= _mirror_band(d, grid, g_, fault_band_m, int(rng.choice([-1, 1])))
        shifted, true_pos = [], []
        for g_ in kept.geometry:
            if rng.random() >= fault_shift_fraction:
                shifted.append(g_)
                continue
            (xa, ya), (xb, yb) = g_.coords[0], g_.coords[-1]
            L = max(np.hypot(xb - xa, yb - ya), 1e-6)
            nx, ny = -(yb - ya) / L, (xb - xa) / L                       # unit normal (left of the chord)
            sgn = int(rng.choice([-1, 1]))
            mag = float(rng.uniform(*fault_shift_m))
            shifted.append(affinity.translate(g_, sgn * mag * nx, sgn * mag * ny))
            true_pos.append(g_)
            # cells between the true and the mapped trace: the contact along the fault moves with the trace
            fault_cells |= _mirror_band(d, grid, g_, mag, sgn)
        out_faults = gpd.GeoDataFrame(geometry=shifted, crs=faults.crs)
        fk = [dict(error="missing fault", geometry=g_) for g_ in missing.geometry] + \
             [dict(error="displaced fault (true position)", geometry=g_) for g_ in true_pos]
        fault_key = gpd.GeoDataFrame(fk, geometry="geometry", crs=faults.crs) if fk else \
            gpd.GeoDataFrame(dict(error=[]), geometry=[], crs=faults.crs)
    g = smooth_polygons(d, grid, labels, simplify=0.75 * cell)
    g = g.rename(columns={"unit": field})[[field, g.geometry.name]]
    # 2 — mislabelled polygons (few)
    g2, key2 = mislabel_polygons(g, field, mislabel_fraction, seed=seed + 2)
    # 1 — Q3–Q4 cover on low ground
    g3, cover = cover_original(g2, field, grid, cover_fraction, lowness, seed=seed + 1)
    cover = cover[[cover.geometry.name]].copy()
    cover["error"] = "contacts hidden by Q3-Q4 sediments"
    cover["area_ha"] = np.round(cover.geometry.area / 1e4, 1)
    # answer keys without overlaps
    cov_r = val.rasterize_classes(cover.assign(_c="c"), "_c", grid)[0] >= 0
    if len(key2):
        key2 = gpd.overlay(key2, cover[[cover.geometry.name]], how="difference", keep_geom_type=True)
        key2 = key2[key2.geometry.area > 0.05 * cell ** 2].reset_index(drop=True)
        key2["area_ha"] = np.round(key2.geometry.area / 1e4, 1)
    mis_r = (val.rasterize_classes(key2.assign(_c="m"), "_c", grid)[0] >= 0) if len(key2) else np.zeros_like(cov_r)
    o_arr, _ = val.rasterize_classes(g3, field, grid, labels)
    bnd = (arr >= 0) & (o_arr >= 0) & (o_arr != arr) & ~cov_r & ~mis_r
    near_fault = ndimage.binary_dilation(fault_cells, iterations=2)
    parts = []
    for m, cause in ((bnd & ~near_fault, "contact displaced"), (bnd & near_fault, "fault missing or displaced")):
        if m.any():
            k3 = _mask_polygons(m, grid, "boundary displaced")
            k3["cause"] = cause
            parts.append(k3)
    key3 = gpd.GeoDataFrame(pd_.concat(parts, ignore_index=True), geometry="geometry", crs=grid.crs) if parts \
        else _mask_polygons(bnd, grid, "boundary displaced")
    keys = dict(cover=cover, mislabel=key2, boundaries=key3)
    if fault_key is not None:
        keys["faults"] = fault_key
    info = dict(shift_m=shift_m, mislabel_fraction=mislabel_fraction, cover_fraction=cover_fraction,
                cover_km2=float(cover.geometry.area.sum() / 1e6), polygons_relabelled=int(len(key2)),
                relabelled_km2=float(key2.geometry.area.sum() / 1e6) if len(key2) else 0.0,
                boundary_error_km2=float(key3.geometry.area.sum() / 1e6))
    if fault_key is not None:
        info.update(faults_kept=int(len(out_faults)),
                    faults_missing=int((fault_key["error"] == "missing fault").sum()),
                    faults_displaced=int((fault_key["error"] != "missing fault").sum()),
                    fault_key_length_km=float(fault_key.geometry.length.sum() / 1000))
    ok = arr >= 0
    info["original_oa"] = float(np.mean(o_arr[ok] == arr[ok]))
    for k, m in (("cover", cov_r), ("mislabel", mis_r), ("boundaries", bnd)):
        info[f"share_{k}"] = float(np.mean(m[ok]))
    info["share_boundaries_fault_related"] = float(np.mean((bnd & near_fault)[ok]))
    return g3, out_faults, keys, info


# ============================================================================================ ground survey
GROUND_TYPES = ("lithology", "contact", "fault")


def ground_survey(truth, field: str, grid, faults=None, cover=None, n: int = 80, share=(0.68, 0.19, 0.13),
                  cover_bedrock_p: float = 0.3, gps_sd_m: float = 15.0, seed: int = 0):
    """Simulated field (ground) survey — ``n`` points from the TRUE map, as a geologist would record them:

    * ``lithology`` — the unit at an outcrop (``unit``); inside mapped Q3–Q4 cover only ``cover_bedrock_p`` of the
      points see bedrock (pit / stream cut), the others record "Q3-Q4 sediments";
    * ``contact``   — a point on a contact between ``unit`` and ``unit_b`` with its strike (``azimuth``, 0–180°);
      not under cover;
    * ``fault``     — a point on a fault trace with its strike (``azimuth``); any true fault, also those missing from
      the original fault map; not under cover.

    GPS error ``gps_sd_m``. Fields: id, type, unit, unit_b, azimuth. Independent of the validation check points."""
    import geopandas as gpd
    import shapely
    from shapely.geometry import Point
    rng = np.random.default_rng(seed)
    cell = float(grid.res[0])
    t = truth[[field, truth.geometry.name]].copy()
    t[field] = t[field].astype(str)
    arr, labels = val.rasterize_classes(t, field, grid)
    cov = np.zeros(arr.shape, bool)
    if cover is not None and len(cover):
        cov = val.rasterize_classes(cover.assign(_c="c"), "_c", grid)[0] >= 0
    gx, gy = grid.cell_centers()
    n_lith = int(round(n * share[0]))
    n_con = int(round(n * share[1]))
    n_flt = n - n_lith - n_con
    rows = []
    # lithology points: uniform over the mapped area
    ok = np.flatnonzero((arr >= 0).ravel())
    for k in rng.choice(ok, min(n_lith, ok.size), replace=False):
        r, c = divmod(int(k), grid.width)
        unit = labels[arr[r, c]]
        if cov[r, c] and rng.random() > cover_bedrock_p:
            unit = val.COVER_LABEL
        x = gx[r, c] + rng.uniform(-0.5, 0.5) * cell
        y = gy[r, c] + rng.uniform(-0.5, 0.5) * cell
        rows.append(dict(type="lithology", unit=unit, unit_b="", azimuth=np.nan, x=x, y=y))
    # contact points: cells whose right / lower neighbour is another unit, outside the cover
    right = np.zeros(arr.shape, bool)
    right[:, :-1] = (arr[:, :-1] >= 0) & (arr[:, 1:] >= 0) & (arr[:, :-1] != arr[:, 1:])
    down = np.zeros(arr.shape, bool)
    down[:-1, :] = (arr[:-1, :] >= 0) & (arr[1:, :] >= 0) & (arr[:-1, :] != arr[1:, :])
    cand = np.flatnonzero(((right | down) & ~cov).ravel())
    if cand.size:
        for k in rng.choice(cand, min(n_con, cand.size), replace=False):
            r, c = divmod(int(k), grid.width)
            r2, c2 = (r, c + 1) if right[r, c] else (r + 1, c)
            a, b = arr[r, c], arr[r2, c2]
            # strike from the gradient of the smoothed unit indicator (contact = iso-line)
            win = (slice(max(0, r - 4), r + 5), slice(max(0, c - 4), c + 5))
            ind = (arr[win] == a).astype(float)
            gyy, gxx = np.gradient(ndimage.gaussian_filter(ind, 1.5))
            rr, cc = r - win[0].start, c - win[1].start
            dx, dy = gxx[rr, cc], -gyy[rr, cc]                     # map coordinates: y up
            az = (np.degrees(np.arctan2(dx, dy)) + 90.0) % 180.0       # strike ⟂ gradient
            rows.append(dict(type="contact", unit=labels[a], unit_b=labels[b], azimuth=round(float(az), 0),
                             x=(gx[r, c] + gx[r2, c2]) / 2, y=(gy[r, c] + gy[r2, c2]) / 2))
    # fault points: on true fault traces, outside the cover
    if faults is not None and len(faults) and n_flt > 0:
        f = faults[[faults.geometry.name]].explode(index_parts=False)
        f = f[f.geometry.geom_type == "LineString"]
        lines = list(f.geometry)
        L = np.array([g.length for g in lines])
        tries = 0
        got = 0
        inv = ~grid.transform
        while got < n_flt and tries < 50 * n_flt and L.sum() > 0:
            tries += 1
            g = lines[int(rng.choice(len(lines), p=L / L.sum()))]
            d = rng.uniform(0, g.length)
            p0, p1 = g.interpolate(max(0.0, d - 50)), g.interpolate(min(g.length, d + 50))
            pt = g.interpolate(d)
            col, row = inv * (pt.x, pt.y)
            r, c = int(row), int(col)
            if not (0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]) or arr[r, c] < 0 or cov[r, c]:
                continue
            az = (np.degrees(np.arctan2(p1.x - p0.x, p1.y - p0.y))) % 180.0
            rows.append(dict(type="fault", unit=labels[arr[r, c]], unit_b="", azimuth=round(float(az), 0),
                             x=pt.x, y=pt.y))
            got += 1
    out = gpd.GeoDataFrame(rows)
    out["x"] = out["x"] + rng.normal(0, gps_sd_m, len(out))
    out["y"] = out["y"] + rng.normal(0, gps_sd_m, len(out))
    out = gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["x"], out["y"]), crs=truth.crs)
    out.insert(0, "id", np.arange(1, len(out) + 1))
    return out[["id", "type", "unit", "unit_b", "azimuth", "geometry"]]
