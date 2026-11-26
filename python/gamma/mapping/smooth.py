"""Cartographic output of the refined map: smooth, curved geological contacts.

A class raster vectorised cell by cell gives staircase contacts (the cell size of the survey grid, e.g. 150 m) —
geologically meaningless. The output map is therefore rebuilt in two steps:

1. **Fine label raster** (``fine_classes``, cell = grid cell / factor, default ¼):
   * where the refinement kept the original unit, the **original map** is rasterised at the fine cell — its own
     (smooth) contacts are kept;
   * inside the changed areas the new boundaries are the 0.5 iso-lines of Gaussian-smoothed, bilinearly upsampled
     class indicators (argmax) — smoothly curved, rounded at the scale of one survey cell.
2. **Shared-edge smoothing** (``smooth_coverage``): the polygons are cut into their shared edges (each contact
   exists once), every edge is simplified slightly and smoothed by Chaikin corner cutting (end nodes fixed, free
   rings smoothed cyclically), and the faces are rebuilt by polygonising the smoothed network. Neighbouring polygons
   keep sharing exactly the same line: no gaps or overlaps.

The accuracy rasters (classes, changed, entropy …) are not affected — only the vector product.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy import ndimage

MAX_FINE_CELLS = 6_000_000


def refine_factor(shape: Tuple[int, int], factor: int = 4) -> int:
    """Upsampling factor, reduced so that the fine raster stays below MAX_FINE_CELLS (RAM)."""
    h, w = shape
    f = int(max(1, factor))
    while f > 1 and h * w * f * f > MAX_FINE_CELLS:
        f -= 1
    return f


def _upsample(a: np.ndarray, f: int) -> np.ndarray:
    """Bilinear upsampling by an integer factor with cell centres aligned (separable, float32)."""
    a = np.asarray(a, np.float32)
    if f == 1:
        return a
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        x = (np.arange(n * f, dtype=np.float32) + 0.5) / f - 0.5
        x = np.clip(x, 0, n - 1)
        i0 = np.floor(x).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        w = (x - i0).astype(np.float32)
        if axis == 0:
            out = out[i0] * (1 - w)[:, None] + out[i1] * w[:, None]
        else:
            out = out[:, i0] * (1 - w)[None, :] + out[:, i1] * w[None, :]
    return out


def fine_grid(grid, f: int):
    from utils.raster_tools import Grid
    t = grid.transform
    from affine import Affine
    return Grid(Affine(t.a / f, t.b, t.c, t.d, t.e / f, t.f), grid.crs, grid.width * f, grid.height * f)


def fine_classes(final: np.ndarray, legacy: np.ndarray, geology, unit_field: str, labels: Sequence[str], grid,
                 factor: int = 4, sigma_cells: float = 0.7, min_cells: int = 0, return_zone: bool = False):
    """-> (fine label raster, fine grid). ``final`` / ``legacy`` are the coarse class rasters (−1 = NoData)."""
    from gamma import validation as val
    f = refine_factor(final.shape, factor)
    fg = fine_grid(grid, f)
    valid = final >= 0
    changed = valid & (final != legacy)
    # original map at the fine cell (its own contacts)
    leg_fine, _ = val.rasterize_classes(geology, unit_field, fg, labels=list(labels))
    leg_fine = np.where(leg_fine < len(labels), leg_fine, -1)
    valid_f = _upsample(valid, f) >= 0.5
    chg_f = _upsample(ndimage.gaussian_filter(changed.astype(np.float32), sigma_cells, mode="nearest"), f) >= 0.5
    # smooth class indicators -> argmax (only where needed)
    need = chg_f | (valid_f & (leg_fine < 0))
    best = np.full(fg.shape, -1.0, np.float32)
    cls = np.full(fg.shape, -1, np.int32)
    for c in np.unique(final[valid]):
        ind = _upsample(ndimage.gaussian_filter((final == c).astype(np.float32), sigma_cells, mode="nearest"), f)
        upd = need & (ind > best)
        best[upd] = ind[upd]
        cls[upd] = c
        del ind
    out = np.where(need, cls, leg_fine).astype(np.int32)
    out[~valid_f] = -1
    if min_cells is None or min_cells <= 0:
        min_cells = f * f                          # specks smaller than one survey cell
    if min_cells > 1 and need.any():               # specks only in the rebuilt (changed) zone
        from gamma.mapping.pipeline import sieve
        out = np.where(need, sieve(out, int(min_cells)), out).astype(np.int32)
    if return_zone:
        return out, fg, need
    return out, fg


# ------------------------------------------------------------------------------------------ edge smoothing
def _chaikin(xy: np.ndarray, iterations: int, closed: bool) -> np.ndarray:
    for _ in range(iterations):
        if closed:
            p = xy[:-1]
            q = np.roll(p, -1, axis=0)
            new = np.empty((2 * len(p), 2))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            xy = np.vstack([new, new[:1]])
        else:
            if len(xy) < 3:
                return xy
            p, q = xy[:-1], xy[1:]
            new = np.empty((2 * len(p), 2))
            new[0::2] = 0.75 * p + 0.25 * q
            new[1::2] = 0.25 * p + 0.75 * q
            xy = np.vstack([xy[:1], new[1:-1], xy[-1:]])
    return xy


def _gauss_line(xy: np.ndarray, sigma_m: float, closed: bool) -> np.ndarray:
    """Gaussian smoothing of a line along its arc length (``sigma_m`` in map units). Open lines keep their end
    points (the nodes where three units meet); the smoothing length is limited by the line length so that small
    polygons are rounded, not collapsed."""
    from scipy.ndimage import gaussian_filter1d
    xy = np.asarray(xy, float)
    if closed:
        xy = xy[:-1] if np.allclose(xy[0], xy[-1]) else xy
        seg = np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T)
    else:
        seg = np.hypot(*np.diff(xy, axis=0).T)
    L = float(seg.sum())
    if L <= 0 or len(xy) < 3:
        return np.vstack([xy, xy[:1]]) if closed else xy
    sig = min(sigma_m, L / (2 * np.pi * 1.5) if closed else L / 4.0)
    if sig <= 0:
        return np.vstack([xy, xy[:1]]) if closed else xy
    ds = max(sig / 4.0, L / 20000.0)
    s_ = np.concatenate([[0.0], np.cumsum(seg)])
    pts = np.vstack([xy, xy[:1]]) if closed else xy
    n = max(int(np.ceil(L / ds)), 8)
    t = np.linspace(0.0, L, n + 1)
    if closed:
        t = t[:-1]
    r = np.column_stack([np.interp(t, s_, pts[:, 0]), np.interp(t, s_, pts[:, 1])])
    sp = sig / ds
    if closed:
        out = gaussian_filter1d(r, sp, axis=0, mode="wrap")
        return np.vstack([out, out[:1]])
    k = min(len(r) - 1, int(np.ceil(4 * sp)))            # odd reflection about the end points keeps them in place
    head = 2 * r[0] - r[1:k + 1][::-1]
    tail = 2 * r[-1] - r[-k - 1:-1][::-1]
    out = gaussian_filter1d(np.vstack([head, r, tail]), sp, axis=0, mode="nearest")[k:k + len(r)]
    out[0], out[-1] = r[0], r[-1]
    return out


def smooth_coverage(geoms: Sequence, simplify: float, iterations: int = 3, keep_tol: float = 0.0,
                    densify: float = 0.0, smooth_m: float = 0.0, edge_smooth=None):
    """Smooth a polygon coverage along its shared edges -> list of faces (polygons, without attributes).
    ``smooth_m`` > 0: Gaussian smoothing of every contact along its length (regional smoothness, m); otherwise
    Chaikin corner cutting only."""
    import shapely
    from shapely.geometry import LineString
    geoms = np.asarray(list(geoms), dtype=object)
    if simplify > 0:
        try:
            geoms = shapely.coverage_simplify(geoms, tolerance=float(simplify), simplify_boundary=True)
        except Exception:  # noqa: BLE001 — GEOS < 3.12: simplified below per edge
            pass
    net = shapely.unary_union(shapely.boundary(geoms))
    edges = shapely.get_parts(shapely.line_merge(net))
    ends = {}
    for e in edges:
        c = np.asarray(e.coords)
        for pt in (tuple(c[0]), tuple(c[-1])):
            ends[pt] = ends.get(pt, 0) + 1
    out = []
    for e in edges:
        c = np.asarray(e.coords)[:, :2]
        closed = bool(np.allclose(c[0], c[-1])) and len(c) > 3
        free_ring = closed and ends.get(tuple(np.asarray(e.coords)[0]), 0) <= 2
        if simplify > 0 and len(c) > 3:
            s = LineString(c).simplify(float(simplify) * 0.5, preserve_topology=False)
            if not s.is_empty and len(s.coords) >= (4 if closed else 2):
                c = np.asarray(s.coords)[:, :2]
        sm_e = edge_smooth(c) if edge_smooth is not None else smooth_m
        if sm_e > 0:
            c = _gauss_line(c, sm_e, free_ring)
            c = _chaikin(c, 1, free_ring)
        else:
            if densify > 0:                        # corner cutting acts locally (radius ≈ densify), not on
                c = np.asarray(shapely.segmentize(LineString(c), densify).coords)[:, :2]   # whole long segments
            c = _chaikin(c, iterations, free_ring)
        if len(c) < (4 if free_ring else 2):
            continue
        ls = LineString(c)
        if keep_tol > 0:
            ls = ls.simplify(keep_tol, preserve_topology=False)
        out.append(ls)
    noded = shapely.unary_union(np.asarray(out, dtype=object))
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    return [f for f in faces if f.area > 0]


def _source_of_faces(faces, src_geoms) -> np.ndarray:
    """Index of the source polygon with the largest overlap for every face (−1 = none)."""
    import shapely
    tree = shapely.STRtree(src_geoms)
    fi, gi = tree.query(faces, predicate="intersects")
    best = np.full(len(faces), -1, np.int64)
    if len(fi):
        area = shapely.area(shapely.intersection(faces[fi], src_geoms[gi]))
        order = np.lexsort((-area, fi))
        fi_s, gi_s = fi[order], gi[order]
        first = np.r_[True, fi_s[1:] != fi_s[:-1]]
        best[fi_s[first]] = gi_s[first]
    return best


def smooth_layer(gdf, smooth_m: float, simplify_m: float = 0.0):
    """Smooth the contacts of a polygon map (any attributes are kept; neighbouring polygons stay seamless)."""
    import geopandas as gpd
    import shapely
    g = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].reset_index(drop=True)
    g = g.explode(index_parts=False).reset_index(drop=True)
    g = g[g.geometry.geom_type == "Polygon"].reset_index(drop=True)
    src = np.asarray(shapely.make_valid(g.geometry.to_numpy()), dtype=object)
    faces = np.asarray(smooth_coverage(src, simplify_m, smooth_m=smooth_m), dtype=object)
    if not len(faces):
        return gdf.copy()
    best = _source_of_faces(faces, src)
    ok = best >= 0
    out = g.drop(columns=g.geometry.name).iloc[best[ok]].reset_index(drop=True)
    out = gpd.GeoDataFrame(out, geometry=list(shapely.make_valid(faces[ok])), crs=gdf.crs)
    out["_src"] = best[ok]
    out = out.dissolve(by="_src", as_index=False).drop(columns="_src")
    out = out[out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
    return out


def smooth_polygons(cls: np.ndarray, grid, labels: Sequence[str], simplify: float, iterations: int = 3,
                    smooth_m: float = 0.0, zone=None, smooth_outside_m: float = 0.0):
    """Class raster -> GeoDataFrame (code, unit) with smoothly curved shared contacts (``smooth_m``: smoothing
    length along the contacts, m; 0 = corner rounding only)."""
    import geopandas as gpd
    import shapely
    from gamma.maps import polygonize
    g = polygonize(cls, grid, field="code", connectivity=4)
    if not len(g):
        g["unit"] = []
        return g
    cell = float(grid.res[0])
    edge_smooth = None
    if zone is not None and smooth_m > 0:
        # contacts rebuilt by the refinement (``zone``) get the full smoothing length; contacts kept from the
        # original map only a light smoothing (they are already the original, smooth contacts)
        inv = ~grid.transform
        zr = ndimage.binary_dilation(np.asarray(zone, bool), iterations=2)

        def edge_smooth(c):
            cc, rr = inv * (c[:, 0], c[:, 1])
            rr = np.clip(np.asarray(rr, int), 0, zr.shape[0] - 1)
            cc = np.clip(np.asarray(cc, int), 0, zr.shape[1] - 1)
            frac = float(zr[rr, cc].mean()) if len(c) else 0.0
            return smooth_outside_m + frac * (smooth_m - smooth_outside_m)
    faces = smooth_coverage(g.geometry.to_numpy(), simplify, iterations, keep_tol=0.02 * cell,
                            densify=2.0 * cell, smooth_m=smooth_m, edge_smooth=edge_smooth)
    if not faces:
        g["unit"] = [labels[c] for c in g["code"]]
        return g
    faces = np.asarray(faces, dtype=object)
    pts = shapely.point_on_surface(faces)
    best = _source_of_faces(faces, g.geometry.to_numpy())    # largest overlap (robust after strong smoothing)
    code = np.full(len(faces), -1, np.int64)
    code[best >= 0] = g["code"].to_numpy()[best[best >= 0]]
    miss = code < 0                                # fall back to the raster value at the point
    if miss.any():
        inv = ~grid.transform
        for k in np.flatnonzero(miss):
            col, row = inv * (pts[k].x, pts[k].y)
            r, c = int(row), int(col)
            if 0 <= r < cls.shape[0] and 0 <= c < cls.shape[1]:
                code[k] = int(cls[r, c])
    ok = code >= 0
    out = gpd.GeoDataFrame(dict(code=code[ok].astype(int)), geometry=list(faces[ok]), crs=grid.crs)
    out["geometry"] = shapely.make_valid(out.geometry.to_numpy())
    out = out[out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    out = out.dissolve(by="code", as_index=False).explode(index_parts=False).reset_index(drop=True)
    out["unit"] = [labels[c] if 0 <= c < len(labels) else "" for c in out["code"]]
    return out[["code", "unit", "geometry"]]


# ------------------------------------------------------------------------------------------ faults as contacts
def snap_to_faults(polys, faults, unit_field: str = "unit", tol_m: float = 300.0, piece_m: float = 0.0,
                   min_share: float = 0.5, piece_filter=None):
    """Where a fault separates two units, the contact must follow the fault trace exactly (the smoothed contact may
    wander off it). Every fault is cut into pieces of ``piece_m`` (default 2 × ``tol_m``); for each piece the dominant
    unit in a strip of ``tol_m`` on its left and on its right is measured; where they differ (each ≥ ``min_share`` of
    its strip) the fault is a contact: inside the strip the left half gets the left unit and the right half the right
    unit. Faults inside one unit are not touched. Returns (polygons with ``unit_field`` [+ code], contact length m)."""
    import geopandas as gpd
    import pandas as pd
    import shapely
    from shapely.ops import substring
    if faults is None or not len(faults) or polys is None or not len(polys):
        return polys, 0.0
    cols = [c for c in ("status",) if c in faults.columns]
    f = faults[cols + [faults.geometry.name]].explode(index_parts=False)
    f = f[f.geometry.geom_type == "LineString"]
    if polys.crs is not None and f.crs is not None and f.crs != polys.crs:
        f = f.to_crs(polys.crs)
    status = f["status"].astype(str).tolist() if "status" in f.columns else ["original"] * len(f)
    piece_m = piece_m or 2.0 * tol_m
    geoms = polys.geometry.to_numpy()
    units = polys[unit_field].astype(str).to_numpy()
    tree = shapely.STRtree(geoms)

    def dominant(strip):
        idx = tree.query(strip, predicate="intersects")
        if not len(idx):
            return None, 0.0
        a = shapely.area(shapely.intersection(geoms[idx], strip))
        s = pd.Series(a).groupby(units[idx]).sum()
        tot = float(strip.area) or 1.0
        return str(s.idxmax()), float(s.max() / tot)

    assign = {}                                          # unit -> list of half-strips
    corridors = []
    length = 0.0
    for line, st_ in zip(f.geometry, status):
        if line.length <= 0:
            continue
        n = max(1, int(np.ceil(line.length / piece_m)))
        for k in range(n):
            pc = substring(line, k * line.length / n, (k + 1) * line.length / n)
            if pc.is_empty or pc.length <= 0 or pc.geom_type != "LineString":
                continue
            if piece_filter is not None and not piece_filter(pc, st_):
                continue
            left = pc.buffer(tol_m, single_sided=True, cap_style="flat")
            right = pc.buffer(-tol_m, single_sided=True, cap_style="flat")
            if left.is_empty or right.is_empty:
                continue
            # the side units are judged in the OUTER part of each strip (60–100 % of tol): the smoothed contact
            # may wander across the fault close to it
            lo = left.difference(pc.buffer(0.6 * tol_m, single_sided=True, cap_style="flat"))
            ro = right.difference(pc.buffer(-0.6 * tol_m, single_sided=True, cap_style="flat"))
            ul, sl = dominant(lo if not lo.is_empty else left)
            ur, sr = dominant(ro if not ro.is_empty else right)
            if ul is None or ur is None or ul == ur or sl < min_share or sr < min_share:
                continue
            # the fault must BE the contact: a ul | ur boundary has to run along the piece (≥ 60 % of its length);
            # a fault that only crosses a contact obliquely is left alone
            strip = left.union(right)
            idx = tree.query(strip, predicate="intersects")
            bl = [shapely.boundary(geoms[i]) for i in idx if units[i] == ul]
            br = [shapely.boundary(geoms[i]) for i in idx if units[i] == ur]
            if not bl or not br:
                continue
            shared = shapely.intersection(shapely.union_all(bl), shapely.union_all(br)).intersection(strip)
            if shared.length < 0.6 * pc.length:
                continue
            assign.setdefault(ul, []).append(left)
            assign.setdefault(ur, []).append(right)
            corridors += [left, right]
            length += pc.length
    if not corridors:
        return polys, 0.0
    corr = shapely.unary_union(corridors)
    rest = polys.copy()
    rest["geometry"] = shapely.difference(geoms, corr)
    pieces = [rest[~rest.geometry.is_empty]]
    done = None
    for u, strips in assign.items():
        g = shapely.unary_union(strips)
        if done is not None:
            g = g.difference(done)                       # overlaps at bends: first assignment wins
        done = g if done is None else done.union(g)
        row = {unit_field: u}
        if "code" in polys.columns:
            row["code"] = int(polys.loc[polys[unit_field].astype(str) == u, "code"].iloc[0])
        pieces.append(gpd.GeoDataFrame([row], geometry=[g], crs=polys.crs))
    out = gpd.GeoDataFrame(pd.concat(pieces, ignore_index=True), geometry="geometry", crs=polys.crs)
    keep = [c for c in ("code", unit_field) if c in out.columns]
    out = out[keep + ["geometry"]].dissolve(by=unit_field, as_index=False)
    out["geometry"] = shapely.make_valid(out.geometry.to_numpy())
    out = out.explode(index_parts=False)
    out = out[out.geometry.geom_type == "Polygon"].reset_index(drop=True)
    return out, length
