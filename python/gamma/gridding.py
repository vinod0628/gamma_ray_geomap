"""Gridding (interpolation) of survey points onto a regular grid.

Methods
-------
* ``kriging``  Ordinary kriging (default) with an automatically fitted variogram (spherical / exponential /
               Gaussian + nugget). The nugget absorbs the Poisson counting noise of gamma-ray data, so kriging
               smooths noise instead of honouring every noisy sample (IAEA-TECDOC-1363 §7.5.4: "well suited"; the
               difficulty with line data — dense along lines, sparse across — is handled by averaging the points in
               each cell first and by a quadrant neighbourhood search that takes points from several lines).
               Also gives the kriging standard deviation.
* ``mincurv``  Minimum curvature with tension (Briggs 1974; Smith & Wessel 1990) — the classical standard for
               airborne radiometric line data (IAEA-TECDOC-1363; Minty 1997). Solved here by damped Jacobi
               relaxation of (1 − T)·∇⁴z − T·∇²z = 0 on a coarse-to-fine pyramid, data nodes held fixed. T = 0 is
               pure minimum curvature (may overshoot between lines), T = 0.25–0.35 is usual for radiometric data.
* ``bidir``    Bi-directional line gridding (IAEA-TECDOC-1363 §7.5.1): interpolation along each line, then across
               the lines (Akima spline) — for parallel survey lines; preserves along-line resolution and trends
               that cross the lines.
* ``rbf``      Thin-plate spline (radial basis functions, local neighbourhood) with a smoothing parameter.
* ``idw``      Inverse distance weighting (k nearest points, power p) — moving average.
* ``linear``   Delaunay triangulation, linear in each triangle (no extrapolation).
* ``nearest``  Nearest point value.

Cell size: about 1/4–1/5 of the line spacing (see :func:`gamma.survey.suggest_cell_size`). Cells farther than the
*blanking distance* from any data point are set to NoData (default: 1 × line spacing, so the gaps between lines
are filled but areas outside the survey are not).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from utils.raster_tools import Grid

METHODS = {"kriging": "Ordinary kriging", "idw": "Inverse distance weighting (IDW)",
           "mincurv": "Minimum curvature (tension)", "bidir": "Bi-directional line gridding",
           "rbf": "Radial basis functions (spline)", "linear": "Linear (Delaunay triangulation)",
           "nearest": "Nearest neighbour"}
RBF_KERNELS = {"thin_plate_spline": "Thin-plate spline", "cubic": "Cubic", "quintic": "Quintic",
               "multiquadric": "Multiquadric", "inverse_multiquadric": "Inverse multiquadric",
               "gaussian": "Gaussian"}
LINE_INTERP = {"linear": "Linear", "akima": "Akima spline (no overshoot)", "pchip": "PCHIP (monotone cubic)",
               "cubic": "Cubic spline"}
VARIOGRAM_MODELS = {"auto": "automatic (best fit)", "spherical": "spherical", "exponential": "exponential",
                    "gaussian": "Gaussian"}


def grid_for_points(x, y, cell: float, crs=None, margin_cells: int = 2) -> Grid:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    left, right = x[ok].min() - margin_cells * cell, x[ok].max() + margin_cells * cell
    bottom, top = y[ok].min() - margin_cells * cell, y[ok].max() + margin_cells * cell
    return Grid.from_bounds(left, bottom, right, top, cell, crs=crs, snap=True)


def blanking_mask(x, y, grid: Grid, distance: float) -> np.ndarray:
    """True where a cell centre is within ``distance`` of a data point."""
    tree = cKDTree(np.column_stack([x, y]))
    gx, gy = grid.cell_centers()
    d, _ = tree.query(np.column_stack([gx.ravel(), gy.ravel()]), k=1, distance_upper_bound=distance)
    return np.isfinite(d).reshape(grid.shape)


def _valid(x, y, v):
    x, y, v = (np.asarray(a, float) for a in (x, y, v))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    return x[ok], y[ok], v[ok]


def bin_to_nodes(x, y, v, grid: Grid):
    """Mean of the points falling in each cell: (sum grid, count grid)."""
    rows, cols = grid.xy_to_rowcol(x, y)
    ins = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    s = np.zeros(grid.shape)
    n = np.zeros(grid.shape)
    np.add.at(s, (rows[ins], cols[ins]), v[ins])
    np.add.at(n, (rows[ins], cols[ins]), 1)
    return s, n


def idw(x, y, v, grid: Grid, power: float = 2.0, k: int = 12, radius: Optional[float] = None,
        smoothing: float = 0.0, min_points: int = 1, decluster: bool = False) -> np.ndarray:
    """Inverse distance weighting: w = 1 / (d² + s²)^(p/2) over the ``k`` nearest points within ``radius``.
    ``smoothing`` s (map units) > 0 avoids honouring every noisy sample exactly (Shepard-type smoothing);
    cells with fewer than ``min_points`` neighbours are left empty."""
    x, y, v = _valid(x, y, v)
    if decluster:
        x, y, v = average_in_cells(x, y, v, grid.res[0])
    tree = cKDTree(np.column_stack([x, y]))
    gx, gy = grid.cell_centers()
    q = np.column_stack([gx.ravel(), gy.ravel()])
    k = max(1, min(k, len(v)))
    out = np.full(q.shape[0], np.nan)
    for s in range(0, q.shape[0], 400_000):                     # bounded memory
        d, idx = tree.query(q[s:s + 400_000], k=k, distance_upper_bound=np.inf if radius is None else radius)
        if k == 1:
            d, idx = d[:, None], idx[:, None]
        valid = np.isfinite(d)
        dd = np.where(valid, np.sqrt(np.maximum(d, 1e-9) ** 2 + smoothing ** 2), np.inf)
        w = np.where(valid, 1.0 / dd ** power, 0.0)
        vals = np.where(valid, v[np.minimum(idx, len(v) - 1)], 0.0)
        ws = w.sum(axis=1)
        est = np.where(ws > 0, (w * vals).sum(axis=1) / np.where(ws > 0, ws, 1), np.nan)
        if smoothing <= 0:
            exact = valid[:, 0] & (d[:, 0] < 1e-9)
            est[exact] = vals[exact, 0]
        est[valid.sum(axis=1) < max(1, min_points)] = np.nan
        out[s:s + 400_000] = est
    return out.reshape(grid.shape)


def linear(x, y, v, grid: Grid, method: str = "linear") -> np.ndarray:
    from scipy.interpolate import griddata
    x, y, v = _valid(x, y, v)
    gx, gy = grid.cell_centers()
    return griddata(np.column_stack([x, y]), v, (gx, gy), method=method)


# --------------------------------------------------------------------------- minimum curvature (pyramid)
_K_N = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)              # 4 direct neighbours
_K_D = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], float)              # 4 diagonal
_K_F = np.zeros((5, 5))
_K_F[0, 2] = _K_F[4, 2] = _K_F[2, 0] = _K_F[2, 4] = 1.0               # 4 at distance 2


def _relax(z, fixed, fixed_val, tension, iters, omega=0.5, tol=None):
    """Damped Jacobi iterations of (1−T)∇⁴z − T∇²z = 0; ``fixed`` nodes keep ``fixed_val``."""
    a = 1.0 - tension
    denom = 20.0 * a + 4.0 * tension
    for it in range(iters):
        sn = ndimage.convolve(z, _K_N, mode="nearest")
        sd = ndimage.convolve(z, _K_D, mode="nearest")
        sf = ndimage.convolve(z, _K_F, mode="nearest")
        target = (a * (8.0 * sn - 2.0 * sd - sf) + tension * sn) / denom
        dz = omega * (target - z)
        dz[fixed] = 0.0
        z = z + dz
        if tol is not None and it % 20 == 19 and np.nanmax(np.abs(dz)) < tol:
            break
    z[fixed] = fixed_val[fixed]
    return z


def min_curvature(x, y, v, grid: Grid, tension: float = 0.25, iterations: int = 250,
                  progress: Optional[Callable[[int, str], None]] = None) -> np.ndarray:
    """Minimum-curvature surface through the data (pyramid of grids, each level refined by relaxation)."""
    x, y, v = _valid(x, y, v)
    if v.size == 0:
        return np.full(grid.shape, np.nan)
    tension = float(np.clip(tension, 0.0, 0.99))
    tol = 1e-4 * (np.nanpercentile(v, 99) - np.nanpercentile(v, 1) + 1e-12)
    # levels: coarsest has ~ 32 cells on the shorter side
    n_levels = 0
    while min(grid.width, grid.height) / 2 ** (n_levels + 1) >= 24:
        n_levels += 1
    z = None
    left, bottom, right, top = grid.bounds
    for lev in range(n_levels, -1, -1):
        f = 2 ** lev
        cell = grid.res[0] * f
        g = grid
        if lev:                                                     # same top-left origin as the fine grid
            from rasterio.transform import from_origin
            g = Grid(from_origin(left, top, cell, cell), grid.crs, int(np.ceil(grid.width / f)),
                     int(np.ceil(grid.height / f)))
        s, n = bin_to_nodes(x, y, v, g)
        fixed = n > 0
        fixed_val = np.where(fixed, s / np.maximum(n, 1), 0.0)
        if z is None:                                              # start: nearest data value
            dist_idx = ndimage.distance_transform_edt(~fixed, return_distances=False, return_indices=True)
            z = fixed_val[tuple(dist_idx)]
        else:                                                      # upsample the coarser solution
            zz = np.repeat(np.repeat(z, 2, axis=0), 2, axis=1)
            z = zz[:g.height, :g.width]
            if z.shape != g.shape:
                z = np.pad(z, ((0, g.height - z.shape[0]), (0, g.width - z.shape[1])), mode="edge")
            z = ndimage.uniform_filter(z, 3, mode="nearest")
        z = _relax(z, fixed, fixed_val, tension, iterations if lev == 0 else max(60, iterations // 2), tol=tol)
        if progress:
            progress(int(100 * (n_levels - lev + 1) / (n_levels + 1)), f"level {n_levels - lev + 1}/{n_levels + 1}")
    return z


# --------------------------------------------------------------------------------------------- kriging
def _sph(h, n, s, a):
    r = np.minimum(h / a, 1.0)
    return np.where(h > 0, n + (s - n) * (1.5 * r - 0.5 * r ** 3), 0.0)


def _exp(h, n, s, a):
    return np.where(h > 0, n + (s - n) * (1 - np.exp(-3 * h / a)), 0.0)


def _gau(h, n, s, a):
    return np.where(h > 0, n + (s - n) * (1 - np.exp(-3 * (h / a) ** 2)), 0.0)


_MODELS = {"spherical": _sph, "exponential": _exp, "gaussian": _gau}


def average_in_cells(x, y, v, cell: float):
    """Mean x, y, v of the points falling in each square cell — declusters dense along-line sampling."""
    x, y, v = _valid(x, y, v)
    ix = np.floor((x - x.min()) / cell).astype(np.int64)
    iy = np.floor((y - y.min()) / cell).astype(np.int64)
    key = ix * (iy.max() + 1) + iy
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    mx = np.bincount(inv, x) / cnt
    my = np.bincount(inv, y) / cnt
    mv = np.bincount(inv, v) / cnt
    return mx, my, mv


def anisotropic_coords(x, y, angle: float = 0.0, ratio: float = 1.0):
    """Coordinates in which an anisotropic variogram is isotropic: rotate so the major axis (azimuth ``angle``,
    degrees clockwise from north) is the first axis and stretch the minor axis by 1 / ``ratio``
    (ratio = minor range / major range ≤ 1)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if ratio >= 0.999 or ratio <= 0:
        return x, y
    a = np.radians(angle)
    u = x * np.sin(a) + y * np.cos(a)                 # along the major axis
    w = x * np.cos(a) - y * np.sin(a)                 # across
    return u, w / ratio


def experimental_variogram(x, y, v, n_lags: int = 15, max_dist: Optional[float] = None, max_points: int = 2500,
                           seed: int = 0, direction: Optional[float] = None, tolerance: float = 22.5):
    """(lag centres, semivariance, pair counts) from a random subsample (≤ ``max_points`` points).
    ``direction`` (azimuth, degrees clockwise from north) with ± ``tolerance`` gives a directional variogram."""
    x, y, v = _valid(x, y, v)
    rng = np.random.default_rng(seed)
    if x.size > max_points:
        sel = rng.choice(x.size, max_points, replace=False)
        x, y, v = x[sel], y[sel], v[sel]
    if not max_dist:
        max_dist = 0.35 * np.hypot(np.ptp(x), np.ptp(y))
    iu = np.triu_indices(x.size, 1)
    dx, dy = x[iu[0]] - x[iu[1]], y[iu[0]] - y[iu[1]]
    d = np.hypot(dx, dy)
    g = 0.5 * (v[iu[0]] - v[iu[1]]) ** 2
    keep = d <= max_dist
    if direction is not None:
        az = np.degrees(np.arctan2(dx, dy)) % 180.0
        diff = np.abs(((az - (direction % 180.0)) + 90.0) % 180.0 - 90.0)
        keep &= diff <= tolerance
    d, g = d[keep], g[keep]
    edges = np.linspace(0, max_dist, n_lags + 1)
    b = np.clip(np.digitize(d, edges) - 1, 0, n_lags - 1)
    cnt = np.bincount(b, minlength=n_lags)
    gs = np.bincount(b, g, minlength=n_lags)
    ds = np.bincount(b, d, minlength=n_lags)
    ok = cnt > 10
    return ds[ok] / cnt[ok], gs[ok] / cnt[ok], cnt[ok]


def fit_variogram(lags, gamma, counts, model: str = "auto"):
    """Weighted least-squares fit (weights = pair counts / lag², Cressie 1985 style) of nugget, sill, range.
    Returns dict(model, nugget, sill, range, sse)."""
    from scipy.optimize import curve_fit
    models = list(_MODELS) if model == "auto" else [model]
    best = None
    g_max = float(np.max(gamma)) if len(gamma) else 1.0
    for m in models:
        f = _MODELS[m]
        p0 = [max(float(gamma[0]) * 0.5, 1e-9), g_max, float(lags[len(lags) // 2]) if len(lags) else 1.0]
        sigma = 1.0 / np.sqrt(np.maximum(counts, 1)) * np.maximum(lags, lags.min() if len(lags) else 1)
        try:
            p, _ = curve_fit(f, lags, gamma, p0=p0, sigma=sigma, maxfev=20000,
                             bounds=([0, 1e-12, 1e-6], [g_max * 2, g_max * 3, float(lags.max()) * 5]))
        except Exception:  # noqa: BLE001
            p = np.array(p0)
        sse = float(np.sum((f(lags, *p) - gamma) ** 2 / sigma ** 2))
        if best is None or sse < best["sse"]:
            best = dict(model=m, nugget=float(p[0]), sill=float(max(p[1], p[0] + 1e-12)), range=float(p[2]), sse=sse)
    return best


def _quadrant_neighbours(tree, data_xy, q, k: int, per_quadrant: bool):
    """Indices (m × k) of neighbours: the k nearest, or (quadrant search) up to k/4 nearest in each quadrant."""
    n = data_xy.shape[0]
    if not per_quadrant:
        _d, idx = tree.query(q, k=min(k, n))
        return np.atleast_2d(idx.T).T if idx.ndim == 1 else idx
    kk = min(n, k * 4)
    _d, idx = tree.query(q, k=kk)
    if idx.ndim == 1:
        idx = idx[:, None]
    dx = data_xy[idx, 0] - q[:, :1]
    dy = data_xy[idx, 1] - q[:, 1:2]
    quad = (dx >= 0).astype(int) * 2 + (dy >= 0).astype(int)
    per = max(1, k // 4)
    rank = np.zeros_like(quad)
    for qq in range(4):                                   # rank of each candidate within its quadrant
        m = quad == qq
        rank[m] = (np.cumsum(m, axis=1) - 1)[m]
    take = rank < per
    # fill up with the nearest remaining candidates where a quadrant has too few points
    order = np.argsort(~take, axis=1, kind="stable")[:, :min(k, kk)]
    return np.take_along_axis(idx, order, axis=1)


def kriging(x, y, v, grid: Grid, variogram: Optional[dict] = None, model: str = "auto", k: int = 16,
            quadrant: bool = True, decluster: bool = True, return_std: bool = False,
            progress: Optional[Callable[[int, str], None]] = None, n_lags: int = 15,
            max_lag: Optional[float] = None):
    """Ordinary kriging on ``grid`` with a local neighbourhood of ``k`` points.

    ``variogram``: dict(model, nugget, sill, range) — fitted automatically when None (model ``model``).
    ``decluster``: average the points in cells of the grid size first (line data are much denser along lines).
    Returns z (and the kriging standard deviation with ``return_std``); the variogram used is stored in
    ``kriging.last_variogram``."""
    x, y, v = _valid(x, y, v)
    if decluster:
        x, y, v = average_in_cells(x, y, v, grid.res[0])
    if variogram is None:
        lags, gam, cnt = experimental_variogram(x, y, v, n_lags=n_lags, max_dist=max_lag)
        variogram = fit_variogram(lags, gam, cnt, model)
    kriging.last_variogram = variogram
    angle, ratio = float(variogram.get("angle", 0.0)), float(variogram.get("ratio", 1.0))
    f = _MODELS[variogram["model"]]
    nug, sill, rng_ = variogram["nugget"], variogram["sill"], variogram["range"]

    def gam(h):
        return f(h, nug, sill, rng_)

    gx, gy = grid.cell_centers()
    xa, ya = anisotropic_coords(x, y, angle, ratio)
    qa, qb = anisotropic_coords(gx.ravel(), gy.ravel(), angle, ratio)
    xy = np.column_stack([xa, ya])
    tree = cKDTree(xy)
    q = np.column_stack([qa, qb])
    k = int(min(k, len(v)))
    z = np.full(q.shape[0], np.nan)
    sd = np.full(q.shape[0], np.nan)
    step = 20000
    for s0 in range(0, q.shape[0], step):
        if progress:
            progress(int(100 * s0 / q.shape[0]), "kriging")
        qq = q[s0:s0 + step]
        idx = _quadrant_neighbours(tree, xy, qq, k, quadrant)
        P = xy[idx]                                              # m × k × 2
        d_ij = np.sqrt(((P[:, :, None, :] - P[:, None, :, :]) ** 2).sum(-1))
        m_ = idx.shape[0]
        kk = idx.shape[1]
        A = np.ones((m_, kk + 1, kk + 1))
        A[:, :kk, :kk] = gam(d_ij)
        A[:, kk, kk] = 0.0
        d0 = np.sqrt(((P - qq[:, None, :]) ** 2).sum(-1))
        b = np.ones((m_, kk + 1))
        b[:, :kk] = gam(d0)
        try:
            w = np.linalg.solve(A, b[..., None])[..., 0]
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(A.reshape(-1, kk + 1), b.reshape(-1), rcond=None)[0].reshape(m_, kk + 1)
        z[s0:s0 + step] = (w[:, :kk] * v[idx]).sum(1)
        var = (w * b).sum(1)
        sd[s0:s0 + step] = np.sqrt(np.maximum(var, 0))
    z = z.reshape(grid.shape)
    if return_std:
        return z, sd.reshape(grid.shape)
    return z


kriging.last_variogram = None


# --------------------------------------------------------------------------------------------- bi-directional
def _line_direction(x, y, lines):
    """Dominant line direction (unit vector) from the principal axis of each line (median over lines)."""
    angs = []
    for l in np.unique(lines):
        m = lines == l
        if m.sum() < 5:
            continue
        c = np.column_stack([x[m], y[m]])
        c = c - c.mean(0)
        _u, _s, vt = np.linalg.svd(c, full_matrices=False)
        a = np.arctan2(vt[0, 1], vt[0, 0]) % np.pi
        angs.append(a)
    if not angs:
        return np.array([0.0, 1.0])
    a = np.angle(np.mean(np.exp(2j * np.array(angs)))) / 2           # axial mean
    return np.array([np.cos(a), np.sin(a)])


def bidirectional(x, y, v, grid: Grid, lines, along: str = "linear", across: str = "akima",
                  max_gap: Optional[float] = None) -> np.ndarray:
    """Bi-directional gridding: values interpolated along every line at regular along-line positions, then across
    the lines at each position (Akima spline, no overshoot), evaluated at the cell centres."""
    from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator
    x, y = np.asarray(x, float), np.asarray(y, float)
    v = np.asarray(v, float)
    lines = np.asarray(lines).astype(str)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    x, y, v, lines = x[ok], y[ok], v[ok], lines[ok]
    d = _line_direction(x, y, lines)
    nrm = np.array([-d[1], d[0]])
    s_al = x * d[0] + y * d[1]                                       # along-line coordinate
    s_ac = x * nrm[0] + y * nrm[1]                                   # across-line coordinate
    cell = grid.res[0]
    gx, gy = grid.cell_centers()
    qa = gx * d[0] + gy * d[1]
    qc = gx * nrm[0] + gy * nrm[1]
    levels = np.arange(qa.min() - cell, qa.max() + 2 * cell, cell)
    line_ids = np.unique(lines)
    pos = np.full(len(line_ids), np.nan)
    vals = np.full((len(line_ids), levels.size), np.nan)
    for i, l in enumerate(line_ids):
        m = lines == l
        if m.sum() < 2:
            continue
        o = np.argsort(s_al[m])
        sa, vv = s_al[m][o], v[m][o]
        pos[i] = np.median(s_ac[m])
        inside = (levels >= sa[0]) & (levels <= sa[-1])
        keep = np.concatenate([[True], np.diff(sa) > 1e-9])
        sa, vv = sa[keep], vv[keep]
        if along != "linear" and sa.size >= 4:
            fa = {"akima": Akima1DInterpolator, "pchip": PchipInterpolator, "cubic": CubicSpline}[along](sa, vv)
            vals[i, inside] = fa(levels[inside])
        else:
            vals[i, inside] = np.interp(levels[inside], sa, vv)
        if max_gap:                                                  # no values across along-line data gaps
            gi = np.searchsorted(sa, levels[inside])
            gap = (sa[np.clip(gi, 0, sa.size - 1)] - sa[np.clip(gi - 1, 0, sa.size - 1)]) > max_gap
            vals[i, np.flatnonzero(inside)[gap]] = np.nan
    good = np.isfinite(pos)
    pos, vals = pos[good], vals[good]
    o = np.argsort(pos)
    pos, vals = pos[o], vals[o]
    # across-line interpolation at each level
    li = np.clip(np.round((qa - levels[0]) / cell).astype(int), 0, levels.size - 1)
    out = np.full(gx.shape, np.nan)
    spline = {"akima": Akima1DInterpolator, "pchip": PchipInterpolator, "cubic": CubicSpline}.get(across)
    for j in np.unique(li):
        col = vals[:, j]
        m = np.isfinite(col)
        sel = li == j
        if m.sum() >= 3 and spline is not None:
            p, c = pos[m], col[m]
            keep = np.concatenate([[True], np.diff(p) > 1e-9])
            f = spline(p[keep], c[keep])
            qcs = qc[sel]
            inside = (qcs >= p[keep][0]) & (qcs <= p[keep][-1])
            r = np.full(qcs.size, np.nan)
            r[inside] = f(qcs[inside])
            out[sel] = r
        elif m.sum() >= 2:
            out[sel] = np.interp(qc[sel], pos[m], col[m], left=np.nan, right=np.nan)
    return out


# --------------------------------------------------------------------------------------------- RBF
def thin_plate(x, y, v, grid: Grid, smoothing: float = 0.0, neighbors: int = 50, decluster: bool = True,
               kernel: str = "thin_plate_spline", epsilon: Optional[float] = None) -> np.ndarray:
    """Thin-plate spline (RBF) with local neighbourhoods; ``smoothing`` > 0 approximates instead of honouring
    noisy samples (in units of the data variance × number of points, scaled automatically)."""
    from scipy.interpolate import RBFInterpolator
    x, y, v = _valid(x, y, v)
    if decluster:
        x, y, v = average_in_cells(x, y, v, grid.res[0])
    sx = float(np.ptp(x) or 1.0)
    xy = np.column_stack([x, y]) / sx                                # scale coordinates for conditioning
    kw = {}
    if kernel in ("multiquadric", "inverse_multiquadric", "gaussian"):
        # shape parameter in 1 / (scaled distance): default ~ 1 / (mean spacing of the scaled points)
        kw["epsilon"] = epsilon if epsilon else 1.0 / max(np.sqrt(1.0 / max(len(v), 1)), 1e-6)
    f = RBFInterpolator(xy, v, kernel=kernel, smoothing=smoothing * float(np.var(v)),
                        neighbors=int(min(neighbors, len(v))), **kw)
    gx, gy = grid.cell_centers()
    q = np.column_stack([gx.ravel(), gy.ravel()]) / sx
    out = np.empty(q.shape[0])
    for s0 in range(0, q.shape[0], 50000):
        out[s0:s0 + 50000] = f(q[s0:s0 + 50000])
    return out.reshape(grid.shape)


def interpolate(x, y, v, grid: Grid, method: str = "kriging", blank: Optional[float] = None,
                progress: Optional[Callable[[int, str], None]] = None, **kw) -> np.ma.MaskedArray:
    """Grid values ``v`` at (x, y) onto ``grid``; cells farther than ``blank`` from data become masked.

    Method-specific keywords: kriging — variogram, model, k (16), quadrant (True), decluster (True);
    mincurv — tension, iterations; bidir — lines (required); rbf — smoothing, neighbors; idw — power, k, radius."""
    if method == "kriging":
        z = kriging(x, y, v, grid, variogram=kw.get("variogram"), model=kw.get("model", "auto"),
                    k=kw.get("k", 16), quadrant=kw.get("quadrant", True), decluster=kw.get("decluster", True),
                    progress=progress, n_lags=kw.get("n_lags", 15), max_lag=kw.get("max_lag"))
    elif method == "bidir":
        if kw.get("lines") is None:
            raise ValueError("bi-directional gridding needs the line identifiers")
        z = bidirectional(x, y, v, grid, kw["lines"], along=kw.get("along", "linear"),
                          across=kw.get("across", "akima"), max_gap=kw.get("max_gap"))
    elif method == "rbf":
        z = thin_plate(x, y, v, grid, smoothing=kw.get("smoothing", 0.1), neighbors=kw.get("neighbors", 50),
                       kernel=kw.get("kernel", "thin_plate_spline"), epsilon=kw.get("epsilon"),
                       decluster=kw.get("decluster", True))
    elif method == "mincurv":
        z = min_curvature(x, y, v, grid, tension=kw.get("tension", 0.25), iterations=kw.get("iterations", 250),
                          progress=progress)
    elif method == "idw":
        z = idw(x, y, v, grid, power=kw.get("power", 2.0), k=kw.get("k", 12), radius=kw.get("radius"),
                smoothing=kw.get("smoothing", 0.0), min_points=kw.get("min_points", 1),
                decluster=kw.get("decluster", False))
    elif method in ("linear", "nearest", "cubic"):
        z = linear(x, y, v, grid, method=method)
    else:
        raise ValueError(f"unknown gridding method {method}")
    out = np.ma.masked_invalid(np.asarray(z, float))
    if blank:
        xx, yy, _ = _valid(x, y, v)
        out = np.ma.array(out, mask=np.ma.getmaskarray(out) | ~blanking_mask(xx, yy, grid, blank))
    return out


def sample_raster(data: np.ma.MaskedArray, grid: Grid, x, y, method: str = "bilinear") -> np.ndarray:
    """Raster values at points (bilinear or nearest); NaN outside / on NoData."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    arr = np.ma.filled(np.ma.asarray(data).astype(float), np.nan)
    inv = ~grid.transform
    col_f, row_f = inv * (x, y)
    col_f, row_f = np.asarray(col_f) - 0.5, np.asarray(row_f) - 0.5         # cell-centre coordinates
    if method == "nearest":
        r, c = np.round(row_f).astype(int), np.round(col_f).astype(int)
        ok = (r >= 0) & (r < grid.height) & (c >= 0) & (c < grid.width)
        out = np.full(x.size, np.nan)
        out[ok] = arr[r[ok], c[ok]]
        return out
    r0, c0 = np.floor(row_f).astype(int), np.floor(col_f).astype(int)
    fr, fc = row_f - r0, col_f - c0
    out = np.zeros(x.size)
    wsum = np.zeros(x.size)
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        r, c = r0 + dr, c0 + dc
        ok = (r >= 0) & (r < grid.height) & (c >= 0) & (c < grid.width)
        val = np.full(x.size, np.nan)
        val[ok] = arr[r[ok], c[ok]]
        good = np.isfinite(val)
        out[good] += w[good] * val[good]
        wsum[good] += w[good]
    res = np.where(wsum > 1e-9, out / np.where(wsum > 1e-9, wsum, 1), np.nan)
    # outside the raster entirely
    outside = (row_f < -0.5) | (row_f > grid.height - 0.5) | (col_f < -0.5) | (col_f > grid.width - 0.5)
    res[outside] = np.nan
    return res


# --------------------------------------------------------------------------------------------- cross-validation
def cross_validate(x, y, v, method: str = "kriging", n_test: int = 500, seed: int = 0, cell: Optional[float] = None,
                   **kw) -> dict:
    """Leave-one-out cross-validation of a gridding setup at ``n_test`` random data points (after declustering into
    cells of size ``cell`` when given): each test point is predicted from its neighbours without itself.

    Returns mean error (bias), RMSE, MAE, correlation and — for kriging — the mean standardised squared error
    MSSE = mean((z* − z)² / σ²_K), which should be ≈ 1 when the variogram is appropriate (> 1: nugget / sill too
    small, < 1: too large)."""
    x, y, v = _valid(x, y, v)
    if cell and kw.get("decluster", True):
        x, y, v = average_in_cells(x, y, v, cell)
    rng = np.random.default_rng(seed)
    test = rng.choice(x.size, min(n_test, x.size), replace=False)
    k = int(min(kw.get("k", 16 if method == "kriging" else 12), x.size - 1))
    pred = np.full(test.size, np.nan)
    var = np.full(test.size, np.nan)
    if method == "kriging":
        vg = kw.get("variogram")
        if vg is None:
            lags, gm, cnt = experimental_variogram(x, y, v)
            vg = fit_variogram(lags, gm, cnt, kw.get("model", "auto"))
        f = _MODELS[vg["model"]]
        xa, ya = anisotropic_coords(x, y, float(vg.get("angle", 0.0)), float(vg.get("ratio", 1.0)))
        xy = np.column_stack([xa, ya])
        tree = cKDTree(xy)
        _d, idx = tree.query(xy[test], k=k + 1)
        idx = idx[:, 1:]                                             # drop the point itself
        P = xy[idx]
        d_ij = np.sqrt(((P[:, :, None, :] - P[:, None, :, :]) ** 2).sum(-1))
        A = np.ones((test.size, k + 1, k + 1))
        A[:, :k, :k] = f(d_ij, vg["nugget"], vg["sill"], vg["range"])
        A[:, k, k] = 0
        d0 = np.sqrt(((P - xy[test][:, None, :]) ** 2).sum(-1))
        b = np.ones((test.size, k + 1))
        b[:, :k] = f(d0, vg["nugget"], vg["sill"], vg["range"])
        w = np.linalg.solve(A, b[..., None])[..., 0]
        pred = (w[:, :k] * v[idx]).sum(1)
        var = np.maximum((w * b).sum(1), 1e-12)
    elif method == "idw":
        tree = cKDTree(np.column_stack([x, y]))
        d, idx = tree.query(np.column_stack([x[test], y[test]]), k=k + 1)
        d, idx = d[:, 1:], idx[:, 1:]
        s = kw.get("smoothing", 0.0)
        w = 1.0 / np.sqrt(np.maximum(d, 1e-9) ** 2 + s * s) ** kw.get("power", 2.0)
        pred = (w * v[idx]).sum(1) / w.sum(1)
    else:
        raise ValueError("leave-one-out cross-validation is available for kriging and IDW")
    err = pred - v[test]
    out = dict(n=int(test.size), mean_error=float(np.mean(err)), rmse=float(np.sqrt(np.mean(err ** 2))),
               mae=float(np.mean(np.abs(err))), r=float(np.corrcoef(pred, v[test])[0, 1]))
    if method == "kriging":
        out["msse"] = float(np.mean(err ** 2 / var))
    return out
