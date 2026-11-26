"""Ground (field) survey points as evidence of the ML refinement.

Point layer, fields ``type`` (lithology / contact / fault), ``unit`` (observed unit; for a contact the unit on one
side), ``unit_b`` (contact: the other unit), ``azimuth`` (strike of a contact or fault, degrees). A field observation
is the most reliable information of a project — more reliable than the original map and than the survey — but it is
local. It is used in four ways:

1. **hard data** — the observed unit is fixed within ``hard_m`` of a lithology point (positional accuracy);
2. **opening the original map** — where a lithology point contradicts the original map, the contradicted polygon is
   "opened" within ``open_m`` of the point (like Q3–Q4 cover: the original map carries no information there and the
   model decides among the units around, including the observed one; unresolved cells keep the original unit).
   Around a contact point the two units are opened within ``open_m / 2``, so a displaced contact can move to the
   observed position;
3. **training samples** — the cells around every lithology point are added to the training set (``weight`` copies),
   and the opened (wrong) original-map samples are removed;
4. **faults** — a fault point farther than ``fault_min_dist_m`` from every mapped fault becomes a fault segment of
   ``fault_length_m`` along its strike (distance feature and MRF barrier).

Points recording cover sediments, unknown units or lying outside the grid are ignored (reported).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

OPEN_LABEL = "(field-opened)"


def _col(gdf, name: str, default=""):
    for c in gdf.columns:
        if c.lower() == name:
            return gdf[c]
    return None


def normalise(gdf):
    """→ DataFrame with x, y, type, unit, unit_b, azimuth (lower-case types; tolerant field names)."""
    import pandas as pd
    g = gdf[gdf.geometry.notna()].copy()
    g = g[g.geometry.geom_type == "Point"]
    typ = _col(g, "type")
    unit = _col(g, "unit")
    if unit is None:
        unit = _col(g, "lithology")
    unit_b = _col(g, "unit_b")
    az = _col(g, "azimuth")
    out = pd.DataFrame(dict(x=g.geometry.x.to_numpy(), y=g.geometry.y.to_numpy()))
    out["type"] = (typ.astype(str).str.lower().str.strip().to_numpy() if typ is not None else "lithology")
    out["unit"] = unit.astype(str).str.strip().to_numpy() if unit is not None else ""
    out["unit_b"] = unit_b.fillna("").astype(str).str.strip().to_numpy() if unit_b is not None else ""
    out["azimuth"] = pd.to_numeric(az, errors="coerce").to_numpy() if az is not None else np.nan
    return out


def fault_segments(ground, faults, crs, length_m: float = 1000.0, min_dist_m: float = 300.0):
    """Mapped faults + segments for fault points that are not on a mapped fault (→ GeoDataFrame or None)."""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import LineString, Point
    if ground is None or not len(ground):
        return faults, 0
    pts = normalise(ground)
    pts = pts[(pts["type"] == "fault") & np.isfinite(pts["azimuth"])]
    if not len(pts):
        return faults, 0
    union = None
    if faults is not None and len(faults):
        union = faults.geometry.union_all() if hasattr(faults.geometry, "union_all") else faults.unary_union
    segs = []
    for x, y, az in zip(pts["x"], pts["y"], pts["azimuth"]):
        if union is not None and union.distance(Point(x, y)) <= min_dist_m:
            continue                                    # already mapped
        dx, dy = np.sin(np.radians(az)) * length_m / 2, np.cos(np.radians(az)) * length_m / 2
        segs.append(LineString([(x - dx, y - dy), (x + dx, y + dy)]))
    if not segs:
        return faults, 0
    new = gpd.GeoDataFrame(dict(source=["ground survey"] * len(segs)), geometry=segs, crs=crs)
    if faults is None or not len(faults):
        return new, len(segs)
    old = faults[[faults.geometry.name]].rename_geometry("geometry") if faults.geometry.name != "geometry" \
        else faults[["geometry"]]
    if old.crs is not None and crs is not None and old.crs != crs:
        old = old.to_crs(crs)
    out = gpd.GeoDataFrame(pd.concat([old.assign(source="mapped"), new], ignore_index=True), geometry="geometry",
                           crs=crs)
    return out, len(segs)


def _disk(shape, r: int, c: int, radius_cells: float):
    rad = int(np.ceil(radius_cells))
    r0, r1 = max(0, r - rad), min(shape[0], r + rad + 1)
    c0, c1 = max(0, c - rad), min(shape[1], c + rad + 1)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    m = (rr - r) ** 2 + (cc - c) ** 2 <= radius_cells ** 2
    return rr[m], cc[m]


def apply(legacy: np.ndarray, labels: Sequence[str], grid, ground, cover_codes: Sequence[int], open_m: float,
          hard_m: float) -> Dict:
    """Modify the (rasterised) original map with the field observations.

    Returns dict(legacy = original map with the observed units in the hard disks and the opened cells set to
    ``open_code``, labels (+ OPEN_LABEL), open_code, hard_mask, hard_code (raster, −1 = none), sample_rows/cols/codes
    (cells around lithology points), n_used, n_ignored, n_contradicting, opened_cells)."""
    from scipy import ndimage
    labels = list(labels)
    pts = normalise(ground)
    H, W = legacy.shape
    cell = float(grid.res[0])
    inv = ~grid.transform
    code = {l: i for i, l in enumerate(labels)}
    open_code = len(labels)
    labels = labels + [OPEN_LABEL]
    leg = legacy.copy()
    hard_code = np.full(legacy.shape, -1, np.int32)
    opened = np.zeros(legacy.shape, bool)
    s_r: List[np.ndarray] = []
    s_c: List[np.ndarray] = []
    s_k: List[np.ndarray] = []
    used = ignored = contra = 0
    hard_cells = max(1.0, hard_m / cell)
    open_cells = max(1.0, open_m / cell)
    lab_cc = {}                                          # connected components of each original unit (lazy)

    def comp(c):
        if c not in lab_cc:
            lab_cc[c] = ndimage.label(legacy == c, structure=np.ones((3, 3)))[0]
        return lab_cc[c]

    for x, y, typ, unit, unit_b in zip(pts["x"], pts["y"], pts["type"], pts["unit"], pts["unit_b"]):
        col, row = inv * (x, y)
        r, c = int(np.floor(row)), int(np.floor(col))
        if not (0 <= r < H and 0 <= c < W):
            ignored += 1
            continue
        if typ == "lithology":
            o = code.get(unit)
            if o is None or o in cover_codes:
                ignored += 1                             # cover sediments / unknown unit: no bedrock information
                continue
            used += 1
            l = int(legacy[r, c])
            if l >= 0 and l != o and l not in cover_codes:
                contra += 1
                rr, cc = _disk((H, W), r, c, open_cells)
                lab = comp(l)
                k = lab[r, c]
                sel = lab[rr, cc] == k                   # the contradicted polygon, within open_m of the point
                opened[rr[sel], cc[sel]] = True
            rr, cc = _disk((H, W), r, c, hard_cells)
            hard_code[rr, cc] = o
            s_r.append(rr)
            s_c.append(cc)
            s_k.append(np.full(rr.size, o, np.int32))
        elif typ == "contact":
            a, b = code.get(unit), code.get(unit_b)
            if a is None or b is None or a == b:
                ignored += 1
                continue
            used += 1
            rr, cc = _disk((H, W), r, c, open_cells / 2)
            sel = np.isin(legacy[rr, cc], [a, b])
            opened[rr[sel], cc[sel]] = True
        elif typ == "fault":
            used += 1                                     # handled by fault_segments
        else:
            ignored += 1
    hard = hard_code >= 0
    leg[opened] = open_code
    leg[hard] = hard_code[hard]                           # observed unit at the point (hard data)
    return dict(legacy=leg, labels=labels, open_code=open_code, hard_mask=hard, hard_code=hard_code,
                sample_rows=np.concatenate(s_r) if s_r else np.zeros(0, int),
                sample_cols=np.concatenate(s_c) if s_c else np.zeros(0, int),
                sample_codes=np.concatenate(s_k) if s_k else np.zeros(0, np.int32),
                n_used=used, n_ignored=ignored, n_contradicting=contra, opened_cells=int((leg == open_code).sum()))


def _local_azimuth(line, d: float) -> float:
    """Strike (0–180°) of ``line`` around arc length ``d``."""
    a = line.interpolate(max(0.0, d - 100.0))
    b = line.interpolate(min(line.length, d + 100.0))
    return float(np.degrees(np.arctan2(b.x - a.x, b.y - a.y)) % 180.0)


def _daz(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def refine_faults(ground, faults, crs, length_m: float = 1000.0, on_fault_m: float = 300.0,
                  max_shift_m: float = 800.0, max_daz: float = 25.0):
    """Refined fault map from the mapped faults and the fault points of the ground survey.

    * a fault point within ``on_fault_m`` of a mapped fault confirms it (``status`` original, ``confirmed`` +1);
    * a fault point ``on_fault_m``–``max_shift_m`` from a mapped fault of similar strike (≤ ``max_daz``) means the
      trace is displaced: the whole fault is shifted perpendicular to its strike so that it passes through the
      observed point(s) (mean offset of its points) → ``relocated (ground survey)``;
    * any other fault point → a new segment of ``length_m`` along the observed strike → ``added (ground survey)``.

    Returns (GeoDataFrame with fields source, status, confirmed — or the input when nothing is known —, counts)."""
    import geopandas as gpd
    import pandas as pd
    from shapely import affinity
    from shapely.geometry import LineString, Point
    counts = dict(added=0, relocated=0, confirmed=0)
    base = None
    if faults is not None and len(faults):
        f = faults[[faults.geometry.name]].explode(index_parts=False).reset_index(drop=True)
        f = f[f.geometry.geom_type == "LineString"].reset_index(drop=True)
        if f.crs is not None and crs is not None and f.crs != crs:
            f = f.to_crs(crs)
        base = gpd.GeoDataFrame(dict(source=["original map"] * len(f), status=["original"] * len(f),
                                     confirmed=[0] * len(f)), geometry=list(f.geometry), crs=crs)
    if ground is None or not len(ground):
        return base, counts
    pts = normalise(ground)
    pts = pts[(pts["type"] == "fault") & np.isfinite(pts["azimuth"])]
    if not len(pts):
        return base, counts
    shifts: Dict[int, List] = {}
    new = []
    for x, y, az in zip(pts["x"], pts["y"], pts["azimuth"]):
        p = Point(x, y)
        best = None
        if base is not None and len(base):
            d = base.geometry.distance(p).to_numpy()
            for i in np.argsort(d)[:5]:
                if d[i] > max_shift_m:
                    break
                g = base.geometry.iloc[i]
                s = g.project(p)
                if d[i] <= on_fault_m or _daz(_local_azimuth(g, s), az) <= max_daz:
                    best = (int(i), float(d[i]), g.interpolate(s))
                    break
        if best is not None and best[1] <= on_fault_m:
            base.at[best[0], "confirmed"] += 1
            counts["confirmed"] += 1
        elif best is not None:
            q = best[2]
            shifts.setdefault(best[0], []).append((x - q.x, y - q.y))
        else:
            dx, dy = np.sin(np.radians(az)) * length_m / 2, np.cos(np.radians(az)) * length_m / 2
            new.append(LineString([(x - dx, y - dy), (x + dx, y + dy)]))
    for i, offs in shifts.items():
        ox, oy = np.mean(np.asarray(offs), axis=0)
        base.at[i, "geometry"] = affinity.translate(base.geometry.iloc[i], ox, oy)
        base.at[i, "status"] = "relocated (ground survey)"
        base.at[i, "source"] = "original map, relocated"
        base.at[i, "confirmed"] += len(offs)
        counts["relocated"] += 1
    counts["added"] = len(new)
    add = gpd.GeoDataFrame(dict(source=["ground survey"] * len(new), status=["added (ground survey)"] * len(new),
                                confirmed=[1] * len(new)), geometry=new, crs=crs)
    if base is None:
        return add, counts
    out = gpd.GeoDataFrame(pd.concat([base, add], ignore_index=True), geometry="geometry", crs=crs)
    return out, counts
