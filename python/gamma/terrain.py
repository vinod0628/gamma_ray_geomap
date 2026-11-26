"""DEM derivatives used for terrain correction of radiometric data and as covariates in geological mapping.

All functions take a 2-D elevation array (NaN = NoData) and the cell size in metres (projected CRS).

* :func:`slope_aspect`   slope (degrees) and aspect (degrees clockwise from north), Horn (1981) 3×3 gradient
* :func:`curvature`      profile, plan and total curvature (Zevenbergen & Thorne 1987), 1/m ×100
* :func:`hillshade`      shaded relief (azimuth 315°, altitude 45°)
* :func:`tpi`            topographic position index: z − mean(z in a ring/disc of radius r) — ridges > 0,
                         valleys < 0 (Weiss 2001; Guisan et al. 1999)
* :func:`roughness`      terrain ruggedness index (Riley et al. 1999)
* :func:`fill_depressions` priority-free depression filling by morphological reconstruction (Soille 2004)
* :func:`flow_accumulation` D8 flow accumulation (O'Callaghan & Mark 1984) solved as a sparse triangular system
* :func:`twi`            topographic wetness index ln(a / tan β) (Beven & Kirkby 1979): high in valley bottoms
                         and hollows where water, fine sediment, organic matter — and mobile U / radon — collect
* :func:`valley_index`   multi-scale valley-bottom flatness index (simplified MRVBF idea, Gallant & Dowling 2003)
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

DERIVATIVES = {"slope": "Slope (°)", "aspect": "Aspect (°)", "hillshade": "Hillshade", "curv_profile":
               "Profile curvature", "curv_plan": "Plan curvature", "curvature": "Total curvature",
               "tpi": "Topographic position index", "tri": "Ruggedness index", "twi": "Topographic wetness index",
               "flowacc": "Flow accumulation (log10 cells)", "valley": "Valley-bottom index"}


def _fill_nan(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(z)
    if ok.all():
        return z.astype(float), ok
    idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return z[tuple(idx)].astype(float), ok


def _gradients(z: np.ndarray, cell: float):
    """Horn (1981) dz/dx (east) and dz/dy (north)."""
    zp = np.pad(z, 1, mode="edge")
    a, b, c = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    d, f = zp[1:-1, :-2], zp[1:-1, 2:]
    g, h, i = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * cell)
    dzdy = ((a + 2 * b + c) - (g + 2 * h + i)) / (8 * cell)       # rows increase southwards -> north positive
    return dzdx, dzdy


def slope_aspect(dem: np.ndarray, cell: float) -> Tuple[np.ndarray, np.ndarray]:
    z, ok = _fill_nan(dem)
    dzdx, dzdy = _gradients(z, cell)
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = (np.degrees(np.arctan2(-dzdx, -dzdy)) + 360.0) % 360.0      # downslope direction, from north
    return np.where(ok, slope, np.nan), np.where(ok, aspect, np.nan)


def hillshade(dem: np.ndarray, cell: float, azimuth: float = 315.0, altitude: float = 45.0,
              z_factor: float = 1.0) -> np.ndarray:
    z, ok = _fill_nan(dem)
    dzdx, dzdy = _gradients(z * z_factor, cell)
    slope = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.arctan2(-dzdx, -dzdy)
    az, alt = np.radians(azimuth), np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.where(ok, np.clip(hs, 0, 1), np.nan)


def curvature(dem: np.ndarray, cell: float) -> Dict[str, np.ndarray]:
    """Zevenbergen & Thorne (1987) curvatures (×100, units 1/100 m): profile (in the slope direction, negative =
    convex/accelerating flow), plan (across the slope), total (Laplacian-like)."""
    z, ok = _fill_nan(dem)
    zp = np.pad(z, 1, mode="edge")
    z1, z2, z3 = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    z4, z5, z6 = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    z7, z8, z9 = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    L = cell
    D = ((z4 + z6) / 2 - z5) / L ** 2
    E = ((z2 + z8) / 2 - z5) / L ** 2
    F = (-z1 + z3 + z7 - z9) / (4 * L ** 2)
    G = (-z4 + z6) / (2 * L)
    H = (z2 - z8) / (2 * L)
    gh = G * G + H * H
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(gh > 1e-12, -2 * (D * G * G + E * H * H + F * G * H) / gh, 0.0) * 100
        plan = np.where(gh > 1e-12, 2 * (D * H * H + E * G * G - F * G * H) / gh, 0.0) * 100
    total = -2 * (D + E) * 100
    return {k: np.where(ok, v, np.nan) for k, v in (("curv_profile", prof), ("curv_plan", plan), ("curvature", total))}


def _disc(radius_cells: float, ring: bool = False) -> np.ndarray:
    radius_cells = max(float(radius_cells), 1.0)
    r = max(1, int(np.ceil(radius_cells)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    d = np.hypot(xx, yy)
    k = (d <= radius_cells).astype(float)
    if ring:
        k[d < radius_cells / 2] = 0
    k[r, r] = 0
    return k


def _conv(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Convolution with edge replication; FFT for large kernels."""
    if k.shape[0] <= 11:
        return ndimage.convolve(a, k, mode="nearest")
    from scipy.signal import fftconvolve
    r = k.shape[0] // 2
    ap = np.pad(a, r, mode="edge")
    return fftconvolve(ap, k, mode="same")[r:-r, r:-r]


def tpi(dem: np.ndarray, cell: float, radius: float = 300.0) -> np.ndarray:
    z, ok = _fill_nan(dem)
    k = _disc(radius / cell)
    w = _conv(ok.astype(float), k)
    s = _conv(np.where(ok, z, 0.0), k)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / w
    return np.where(ok & (w > 0), z - m, np.nan)


def roughness(dem: np.ndarray, cell: float) -> np.ndarray:
    z, ok = _fill_nan(dem)
    zp = np.pad(z, 1, mode="edge")
    acc = np.zeros_like(z)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                acc += (zp[1 + dr:1 + dr + z.shape[0], 1 + dc:1 + dc + z.shape[1]] - z) ** 2
    return np.where(ok, np.sqrt(acc), np.nan)


def fill_depressions(dem: np.ndarray) -> np.ndarray:
    """Fill sinks so that every cell drains to the grid edge or a NoData area (morphological reconstruction by
    erosion; Soille 2004)."""
    from skimage.morphology import reconstruction
    z, ok = _fill_nan(dem)
    low = np.nanmin(z) - 1.0
    z = np.where(ok, z, low)                     # NoData = outlets
    seed = z.copy()
    inner = np.zeros_like(ok)
    inner[1:-1, 1:-1] = True
    seed[inner & ok] = z.max()
    filled = reconstruction(seed, z, method="erosion")
    return np.where(ok, filled, np.nan)


_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _resolve_flats(z: np.ndarray, ok: np.ndarray, cell: float) -> np.ndarray:
    """Tiny gradient across flats towards their outlets so that D8 can route flow through filled depressions."""
    zp = np.pad(np.where(ok, z, np.inf), 1, mode="constant", constant_values=-np.inf)
    h, w = z.shape
    has_lower = np.zeros(z.shape, bool)
    for dr, dc in _OFFS:
        nb = zp[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        has_lower |= nb < z - 1e-9
    flat = ok & ~has_lower
    if not flat.any():
        return z
    # outlets: draining cells that touch a flat cell of the same elevation
    fp = np.pad(flat, 1)
    zf = np.pad(np.where(flat, z, np.nan), 1, constant_values=np.nan)
    outlet = np.zeros(z.shape, bool)
    for dr, dc in _OFFS:
        nbf = fp[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        nbz = zf[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        with np.errstate(invalid="ignore"):
            outlet |= nbf & (np.abs(nbz - z) < 1e-6)
    outlet &= ok & has_lower
    if not outlet.any():
        return z
    dist = ndimage.distance_transform_edt(~outlet)
    eps = 1e-5 * max(cell, 1.0)
    return np.where(flat, z + eps * dist, z)


def flow_receivers(z: np.ndarray, ok: np.ndarray, cell: float) -> np.ndarray:
    """D8 receiver (flat index) of every cell; -1 = no downslope neighbour (pit / edge outlet / NoData)."""
    h, w = z.shape
    zp = np.pad(np.where(ok, z, np.nan), 1, constant_values=np.nan)
    best = np.zeros(z.shape)
    rec = np.full(z.shape, -1, np.int64)
    rows, cols = np.indices(z.shape)
    for dr, dc in _OFFS:
        nb = zp[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
        dist = cell * (np.sqrt(2) if dr and dc else 1.0)
        with np.errstate(invalid="ignore"):
            drop = (z - nb) / dist
        better = np.isfinite(drop) & (drop > best) & ok
        best = np.where(better, drop, best)
        rr, cc = rows + dr, cols + dc
        rec = np.where(better, rr * w + cc, rec)
    return rec


def flow_accumulation(dem: np.ndarray, cell: float, filled: bool = False) -> np.ndarray:
    """Number of cells draining through each cell (itself included). Solved as (I − A)·a = 1 with A the D8
    donor→receiver matrix ordered by elevation (triangular, so the LU factorisation has no fill-in)."""
    z = dem if filled else fill_depressions(dem)
    ok = np.isfinite(z)
    cell = float(cell)
    z = _resolve_flats(np.where(ok, z, np.nan), ok, cell)
    rec = flow_receivers(z, ok, cell).ravel()
    n = rec.size
    order = np.argsort(-np.where(ok, z, -np.inf).ravel(), kind="stable")        # high -> low
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    donors = np.flatnonzero(rec >= 0)
    rows = pos[rec[donors]]
    cols = pos[donors]
    A = sparse.csc_matrix((np.ones(donors.size), (rows, cols)), shape=(n, n))
    M = (sparse.identity(n, format="csc") - A).tocsc()
    lu = splu(M, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    acc_sorted = lu.solve(np.ones(n))
    acc = np.empty(n)
    acc[order] = acc_sorted
    acc = acc.reshape(z.shape)
    return np.where(ok, acc, np.nan)


def twi(dem: np.ndarray, cell: float, acc: Optional[np.ndarray] = None) -> np.ndarray:
    """Topographic wetness index ln(a / tan β), a = specific catchment area (m² per m contour width)."""
    if acc is None:
        acc = flow_accumulation(dem, cell)
    slope, _ = slope_aspect(dem, cell)
    tanb = np.maximum(np.tan(np.radians(slope)), 0.001)
    a = acc * cell                      # (cells · cell²) / cell width
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(a / tanb)


def valley_index(dem: np.ndarray, cell: float, radii: Sequence[float] = (100, 300, 900), slope_thr: float = 8.0
                 ) -> np.ndarray:
    """0 … 1 index of valley bottoms: low (negative TPI) and flat at several scales (simplified MRVBF)."""
    slope, _ = slope_aspect(dem, cell)
    flat = 1.0 / (1.0 + np.exp((slope - slope_thr) / (slope_thr / 4)))
    parts = []
    radii = sorted({max(float(r), 1.5 * cell) for r in radii})       # at least one cell
    for r in radii:
        t = tpi(dem, cell, r)
        s = np.nanstd(t) or 1.0
        parts.append(1.0 / (1.0 + np.exp(t / (0.5 * s))))         # low position -> 1
    with np.errstate(invalid="ignore"):
        low = np.mean(np.stack(parts), axis=0)
    return np.where(np.isfinite(dem), flat * low, np.nan)


def derivatives(dem: np.ndarray, cell: float, which: Sequence[str], tpi_radius: float = 300.0,
                progress=None) -> Dict[str, np.ndarray]:
    """Several derivatives at once (shares the flow accumulation between ``twi`` and ``flowacc``)."""
    out: Dict[str, np.ndarray] = {}
    acc = None
    for i, w in enumerate(which):
        if progress:
            progress(int(100 * i / max(1, len(which))), w)
        if w in ("slope", "aspect"):
            s, a = slope_aspect(dem, cell)
            out["slope"], out["aspect"] = s, a
        elif w == "hillshade":
            out[w] = hillshade(dem, cell)
        elif w in ("curv_profile", "curv_plan", "curvature"):
            out.update(curvature(dem, cell))
        elif w == "tpi":
            out[w] = tpi(dem, cell, tpi_radius)
        elif w == "tri":
            out[w] = roughness(dem, cell)
        elif w in ("twi", "flowacc"):
            if acc is None:
                acc = flow_accumulation(dem, cell)
            if w == "twi":
                out[w] = twi(dem, cell, acc)
            else:
                out[w] = np.log10(acc)
        elif w == "valley":
            out[w] = valley_index(dem, cell)
    return {k: v for k, v in out.items() if k in which}
