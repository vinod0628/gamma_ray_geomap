"""Map products: ternary (RGB composite) images, contour lines / filled contour polygons, class polygons.

Ternary radioelement map (Broome et al. 1987; Duval 1983; IAEA-TECDOC-1363): each channel is stretched to
0–255 and assigned to a colour gun — conventionally R = K, G = eTh, B = eU. White = high in all three, black =
low in all three; hues show the relative proportions. Any column / raster can be put on any gun (e.g. R = K,
G = eTh/K, B = eU/eTh). The CMY variant (1 − RGB) is easier to print and reads dark = high.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STRETCHES = {"percent": "Percentile clip (linear)", "equalize": "Histogram equalisation",
             "minmax": "Linear, full range",
             "sqrt": "Square root", "log": "Logarithmic", "stddev": "Mean ± n σ"}


def stretch01(values, method: str = "percent", lo: float = 2.0, hi: float = 98.0, gamma: float = 1.0,
              n_std: float = 2.5) -> np.ndarray:
    """Values -> [0, 1] (NaN kept)."""
    a = np.ma.filled(np.ma.asarray(values, float), np.nan) if isinstance(values, np.ma.MaskedArray) \
        else np.asarray(values, float)
    ok = np.isfinite(a)
    out = np.full(a.shape, np.nan)
    v = a[ok]
    if v.size == 0:
        return out
    if method == "equalize":
        from scipy.stats import rankdata
        out[ok] = (rankdata(v) - 0.5) / v.size
    else:
        if method == "log":
            v = np.log10(np.maximum(v, np.percentile(v[v > 0], 0.5) if (v > 0).any() else 1e-6))
        elif method == "sqrt":
            v = np.sqrt(np.maximum(v, 0))
        if method == "stddev":
            p0, p1 = v.mean() - n_std * v.std(), v.mean() + n_std * v.std()
        elif method == "minmax":
            p0, p1 = v.min(), v.max()
        else:
            p0, p1 = np.percentile(v, [lo, hi])
        out[ok] = np.clip((v - p0) / ((p1 - p0) or 1.0), 0, 1)
    if gamma and gamma != 1.0:
        out[ok] = out[ok] ** (1.0 / gamma)
    return out


def ternary(r, g, b, method: str = "percent", lo: float = 2.0, hi: float = 98.0, gamma: float = 1.0,
            cmy: bool = False) -> np.ndarray:
    """(…, 3) float RGB in [0, 1] (NaN where any channel is missing)."""
    chans = [stretch01(c, method, lo, hi, gamma) for c in (r, g, b)]
    rgb = np.stack(chans, axis=-1)
    if cmy:
        rgb = 1.0 - rgb
    bad = ~np.isfinite(rgb).all(axis=-1)
    rgb[bad] = np.nan
    return rgb


def rgb_to_uint8(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(3 × H × W uint8 bands, valid mask) for writing an RGB GeoTIFF."""
    ok = np.isfinite(rgb).all(axis=-1)
    u8 = np.clip(np.nan_to_num(rgb) * 255 + 0.5, 0, 255).astype(np.uint8)
    return np.moveaxis(u8, -1, 0), ok


def write_rgb(path: str, rgb: np.ndarray, grid) -> str:
    import os
    import rasterio
    bands, ok = rgb_to_uint8(rgb)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    prof = dict(driver="GTiff", width=grid.width, height=grid.height, count=3, dtype="uint8", crs=grid.crs,
                transform=grid.transform, compress="LZW", photometric="RGB")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(bands)
        dst.write_mask((ok * 255).astype(np.uint8))
    return path


def ternary_legend_image(labels=("K", "eTh", "eU"), cmy: bool = False, n: int = 300) -> np.ndarray:
    """RGBA image of the ternary colour triangle (R, G, B corners) for legends."""
    img = np.zeros((n, n, 4))
    h = np.sqrt(3) / 2
    ys, xs = np.mgrid[0:n, 0:n]
    px, py = xs / (n - 1), 1 - ys / (n - 1)
    # barycentric for corners R (0,0) G (1,0) B (0.5,h)
    l3 = py / h
    l2 = px - 0.5 * l3
    l1 = 1 - l2 - l3
    inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
    lam = np.stack([l1, l2, l3], axis=-1)
    mx = lam.max(axis=-1, keepdims=True)
    col = np.where(mx > 0, lam / np.where(mx > 0, mx, 1), 0)
    if cmy:
        col = 1 - col
    img[..., :3] = np.clip(col, 0, 1)
    img[..., 3] = inside
    return img


# ------------------------------------------------------------------------------------------------ contours
def contour_levels(data, interval: Optional[float] = None, n: int = 10, base: float = 0.0) -> np.ndarray:
    v = np.ma.compressed(np.ma.asarray(data, float))
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.array([])
    lo, hi = float(v.min()), float(v.max())
    if interval and interval > 0:
        start = base + np.ceil((lo - base) / interval) * interval
        lev = np.arange(start, hi + interval * 1e-9, interval)
        if lev.size > 500:
            raise ValueError(f"{lev.size} contour levels — use a larger interval")
        return lev
    from matplotlib.ticker import MaxNLocator
    lev = MaxNLocator(n).tick_values(lo, hi)
    return lev[(lev >= lo) & (lev <= hi)]


def _xy_grids(grid):
    gx, gy = grid.cell_centers()
    return gx, gy


def contour_lines(data, grid, levels: Sequence[float], smooth: int = 0):
    """GeoDataFrame of contour LineStrings with a 'level' field (map units of ``grid``)."""
    import contourpy
    import geopandas as gpd
    from shapely.geometry import LineString
    z = np.ma.filled(np.ma.asarray(data, float), np.nan)
    if smooth:
        z = _smooth(z, smooth)
    gx, gy = _xy_grids(grid)
    gen = contourpy.contour_generator(gx, gy, z, line_type=contourpy.LineType.Separate)
    geoms, vals = [], []
    for lev in levels:
        for seg in gen.lines(float(lev)):
            if len(seg) >= 2:
                geoms.append(LineString(seg))
                vals.append(float(lev))
    return gpd.GeoDataFrame(dict(level=vals), geometry=geoms, crs=grid.crs)


def contour_polygons(data, grid, levels: Sequence[float], smooth: int = 0):
    """GeoDataFrame of filled-contour polygons with 'lo', 'hi' and 'label' fields."""
    import contourpy
    import geopandas as gpd
    from shapely.geometry import Polygon
    z = np.ma.filled(np.ma.asarray(data, float), np.nan)
    if smooth:
        z = _smooth(z, smooth)
    gx, gy = _xy_grids(grid)
    gen = contourpy.contour_generator(gx, gy, z, fill_type=contourpy.FillType.OuterOffset)
    v = z[np.isfinite(z)]
    edges = [float(v.min()) - 1e-9] + [float(l) for l in levels if v.min() < l < v.max()] + [float(v.max()) + 1e-9]
    geoms, lo_, hi_ = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        pts_list, offs_list = gen.filled(a, b)
        for pts, offs in zip(pts_list, offs_list):
            rings = [pts[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
            rings = [r for r in rings if len(r) >= 4]
            if not rings:
                continue
            poly = Polygon(rings[0], rings[1:])
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                geoms.append(poly)
                lo_.append(a)
                hi_.append(b)
    labels = [f"{a:.4g} – {b:.4g}" for a, b in zip(lo_, hi_)]
    return gpd.GeoDataFrame(dict(lo=lo_, hi=hi_, label=labels), geometry=geoms, crs=grid.crs)


def _smooth(z: np.ndarray, passes: int) -> np.ndarray:
    from gamma.enhance import _nan_filter
    out = z
    for _ in range(int(passes)):
        out = np.where(np.isfinite(z), _nan_filter(out, 1.0, "mean"), np.nan)
    return out


# ------------------------------------------------------------------------------------------------ polygons
def polygonize(classes: np.ndarray, grid, mask: Optional[np.ndarray] = None, connectivity: int = 8,
               field: str = "class"):
    """Class raster (int, masked / negative = NoData) -> GeoDataFrame of polygons with a ``field`` column."""
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape
    a = np.ma.filled(np.ma.asarray(classes), -1).astype(np.int32)
    valid = a >= 0 if mask is None else (np.asarray(mask, bool) & (a >= 0))
    geoms, vals = [], []
    for geom, val in shapes(a, mask=valid, transform=grid.transform, connectivity=connectivity):
        geoms.append(shape(geom))
        vals.append(int(val))
    return gpd.GeoDataFrame({field: vals}, geometry=geoms, crs=grid.crs)
