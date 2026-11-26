"""Contrast enhancement of radiometric channels.

Lithologies often differ by only a few tenths of a percent K or a few ppm eTh/eU — small compared with the
statistical noise and the environmental (moisture, vegetation, regolith, terrain) variation. The transforms
below enlarge the *useful* contrast. They work on survey columns (1-D, point neighbourhoods by radius) and on
grids (2-D masked arrays, neighbourhoods by moving window). See docs/basis/03_contrast_enhancement.md.

Global (value → value, monotonic) transforms
    ``linear``      percentile stretch to [0, 1]
    ``log``         log10(x + c)
    ``boxcox``      Box–Cox with λ estimated by maximum likelihood (Yeo–Johnson when x ≤ 0 occurs)
    ``normal``      normal-score (rank → standard normal quantile) — 'Gaussian anamorphosis'
    ``equalize``    histogram equalisation (empirical CDF → [0, 1])
    ``sigmoid``     logistic contrast function y = 1 / (1 + exp(−g·(x − c)/s)), c = median, s = IQR/1.349:
                    expands the contrast around the background (the steep central part of the S curve) and
                    compresses the tails
    ``zscore`` / ``robust_z``  standardisation (mean/σ or median/MAD)

Background-relative / local transforms
    ``contrast``    contrast coefficient x / background (background = global median or local median)
    ``local_z``     local standardisation (x − local mean) / local σ — Wallis-type adaptive contrast
    ``residual``    regional–residual separation: x − smooth(x) (Gaussian, window radius r)
    ``thnorm``      thorium-normalised deviation (X − Xs)/Xs, Xs = (X̄/T̄h)·Th (Saunders et al. 1993) — global
                    or local (ratios from a moving window); suppresses effects common to all channels (moisture,
                    vegetation, terrain geometry, regolith dilution)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage, stats

GLOBAL = {"linear": "Percentile linear stretch", "piecewise": "Piecewise linear transfer function",
          "log": "Logarithmic", "boxcox": "Box–Cox / Yeo–Johnson",
          "normal": "Normal score (Gaussian anamorphosis)", "equalize": "Histogram equalisation",
          "sigmoid": "Sigmoid (logistic) contrast function", "zscore": "Z-score", "robust_z": "Robust z (median/MAD)"}
LOCAL = {"contrast": "Contrast coefficient (value / background)", "local_z": "Local standardisation (moving window)",
         "residual": "Regional–residual separation", "thnorm": "Th-normalised deviation (Kd / Ud)"}
METHODS = {**GLOBAL, **LOCAL}


def _valid(a):
    a = np.ma.filled(np.ma.asarray(a, float), np.nan) if isinstance(a, np.ma.MaskedArray) else np.asarray(a, float)
    return a, np.isfinite(a)


def _wrap(out, like):
    if isinstance(like, np.ma.MaskedArray):
        return np.ma.masked_invalid(out)
    return out


# ------------------------------------------------------------------------------------------- global transforms
def piecewise(values, breaks_in, breaks_out):
    """Piecewise linear transfer function through the points (breaks_in[i], breaks_out[i]) — IAEA-TECDOC-1363
    Fig. 7.7c: e.g. ([0, 5], [0, 1]) gives the whole output range to 0–5 ppm eTh. Values outside are clamped."""
    a, ok = _valid(values)
    xi = np.asarray(breaks_in, float)
    yo = np.asarray(breaks_out, float)
    order = np.argsort(xi)
    out = np.full(a.shape, np.nan)
    out[ok] = np.interp(a[ok], xi[order], yo[order])
    return _wrap(out, values)


def transfer_curve(values, method: str, n: int = 256, **kw):
    """(x, y) samples of the transfer function of a global transform over the data range (for plotting it over
    the histogram, like Fig. 7.7 of IAEA-TECDOC-1363). y is rescaled to [0, 1]."""
    a, ok = _valid(values)
    v = np.sort(a[ok])
    if v.size == 0:
        return np.zeros(0), np.zeros(0)
    x = np.linspace(v[0], v[-1], n)
    if method == "equalize":
        y = np.searchsorted(v, x, side="right") / v.size
    elif method == "piecewise":
        y = np.asarray(piecewise(x, kw.get("breaks_in", [v[0], v[-1]]), kw.get("breaks_out", [0, 1])))
    elif method == "normal":
        y = np.searchsorted(v, x, side="right") / v.size        # monotone: shown as its CDF equivalent
    else:
        ref = transform(v, method, **kw)
        y = np.interp(x, v, np.asarray(ref, float))
    y = np.asarray(y, float)
    lo, hi = np.nanmin(y), np.nanmax(y)
    return x, (y - lo) / (hi - lo) if hi > lo else y * 0


def transform(values, method: str, *, lo_pct: float = 2.0, hi_pct: float = 98.0, offset: Optional[float] = None,
              gain: float = 1.0, centre: Optional[float] = None, lam: Optional[float] = None,
              breaks_in=None, breaks_out=None, **_):
    """Apply a global transform (see module doc) to a 1-D or 2-D array; NaN / masked cells stay NaN."""
    a, ok = _valid(values)
    v = a[ok]
    out = np.full(a.shape, np.nan)
    if v.size == 0:
        return _wrap(out, values)
    if method == "linear":
        p0, p1 = np.percentile(v, [lo_pct, hi_pct])
        out[ok] = np.clip((v - p0) / (p1 - p0 if p1 > p0 else 1.0), 0, 1)
    elif method == "piecewise":
        bi = breaks_in if breaks_in is not None else list(np.percentile(v, [lo_pct, hi_pct]))
        bo = breaks_out if breaks_out is not None else [0.0, 1.0]
        return piecewise(values, bi, bo)
    elif method == "log":
        c = offset if offset is not None else (0.0 if v.min() > 0 else -v.min() + max(1e-3, 0.01 * np.median(np.abs(v))))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[ok] = np.log10(v + c)
    elif method == "boxcox":
        if v.min() > 0:
            r, lmb = stats.boxcox(v) if lam is None else (stats.boxcox(v, lam), lam)
        else:
            r, lmb = stats.yeojohnson(v) if lam is None else (stats.yeojohnson(v, lam), lam)
        out[ok] = r
        transform.last_lambda = float(lmb)
    elif method in ("normal", "equalize"):
        ranks = stats.rankdata(v, method="average")
        p = (ranks - 0.5) / v.size
        out[ok] = stats.norm.ppf(p) if method == "normal" else p
    elif method == "sigmoid":
        c = np.median(v) if centre is None else centre
        q1, q3 = np.percentile(v, [25, 75])
        s = (q3 - q1) / 1.349 or (v.std() or 1.0)
        out[ok] = 1.0 / (1.0 + np.exp(-gain * (v - c) / s))
    elif method == "zscore":
        out[ok] = (v - v.mean()) / (v.std() or 1.0)
    elif method == "robust_z":
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        out[ok] = (v - med) / (mad or (v.std() or 1.0))
    else:
        raise ValueError(f"unknown transform {method}")
    return _wrap(out, values)


transform.last_lambda = None


# ------------------------------------------------------------------------------------------- neighbourhoods
def _nan_filter(a: np.ndarray, size_cells: float, kind: str = "mean") -> np.ndarray:
    """Moving-window statistic of a grid with NaNs (normalised convolution; median by ndimage)."""
    ok = np.isfinite(a)
    if kind == "median":
        w = max(3, int(2 * round(size_cells) + 1))
        f = np.where(ok, a, np.nanmedian(a))
        m = ndimage.median_filter(f, size=w, mode="nearest")
        return np.where(ok, m, np.nan)
    if kind == "gauss":
        sigma = max(0.5, size_cells / 2.0)
        num = ndimage.gaussian_filter(np.where(ok, a, 0.0), sigma, mode="nearest")
        den = ndimage.gaussian_filter(ok.astype(float), sigma, mode="nearest")
    else:
        w = max(3, int(2 * round(size_cells) + 1))
        num = ndimage.uniform_filter(np.where(ok, a, 0.0), w, mode="nearest")
        den = ndimage.uniform_filter(ok.astype(float), w, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-6, num / den, np.nan)


MAX_NEIGHBOURS = 96          # points per neighbourhood (nearest within the radius) — keeps 1e5–1e6 points fast


def _point_neighbours(xy: np.ndarray, radius: float, k: int = MAX_NEIGHBOURS):
    """(n × k) indices of the k nearest points within ``radius`` (−1 = none), vectorised."""
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    k = int(min(k, len(xy)))
    d, idx = tree.query(xy, k=k, distance_upper_bound=radius)
    if k == 1:
        idx = idx[:, None]
        d = d[:, None]
    return np.where(np.isfinite(d), idx, -1)


def _point_stat(a: np.ndarray, nbrs: np.ndarray, kind: str) -> np.ndarray:
    vals = np.where(nbrs >= 0, a[np.clip(nbrs, 0, a.size - 1)], np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if kind == "median":
                return np.nanmedian(vals, axis=1)
            if kind == "std":
                return np.nanstd(vals, axis=1)
            return np.nanmean(vals, axis=1)


def local(values, method: str, *, xy: Optional[np.ndarray] = None, radius: float = 500.0, cell: float = 1.0,
          th=None, background: str = "local", min_std: Optional[float] = None, **_):
    """Background-relative / local transforms. Grids: ``radius`` in map units with ``cell`` the cell size; points:
    ``xy`` (n × 2) and ``radius`` in map units. ``th``: thorium values (same shape) for ``thnorm``."""
    a, ok = _valid(values)
    is_grid = a.ndim == 2
    if not is_grid and xy is None and (method != "thnorm" or background == "local") and method != "contrast":
        raise ValueError("point data need coordinates (xy) for local transforms")
    rc = radius / max(cell, 1e-12)
    nbrs = None

    def stat(arr, kind):
        nonlocal nbrs
        if is_grid:
            return _nan_filter(arr, rc, {"mean": "mean", "median": "median", "gauss": "gauss"}.get(kind, "mean"))
        if nbrs is None:
            nbrs = _point_neighbours(np.asarray(xy, float), radius)
        return _point_stat(arr, nbrs, "median" if kind == "median" else "mean")

    with np.errstate(invalid="ignore", divide="ignore"):
        if method == "contrast":
            if background == "global":
                bg = np.nanmedian(a[ok])
            else:
                bg = stat(a, "median")
            out = a / bg
        elif method == "local_z":
            mu = stat(a, "mean")
            sq = stat(a * a, "mean")
            sd = np.sqrt(np.maximum(sq - mu * mu, 0))
            floor = min_std if min_std is not None else 0.05 * np.nanstd(a[ok])
            out = (a - mu) / np.maximum(sd, floor)
        elif method == "residual":
            out = a - stat(a, "gauss")
        elif method == "thnorm":
            if th is None:
                raise ValueError("thorium values are required for the Th-normalised deviation")
            t, okt = _valid(th)
            both = ok & okt & (t > 0)
            if background == "global":
                ratio = np.mean(a[both]) / np.mean(t[both])
            else:
                aa, tt = np.where(both, a, np.nan), np.where(both, t, np.nan)
                ratio = stat(aa, "mean") / stat(tt, "mean")
            xs = ratio * t
            out = np.where(both, (a - xs) / xs, np.nan)
        else:
            raise ValueError(f"unknown local transform {method}")
    out = np.where(ok, out, np.nan)
    out[~np.isfinite(out)] = np.nan
    return _wrap(out, values)


def noise_limited_ratio(df, num: str, den: str, min_num: float, min_den: float, max_half_window: int = 25):
    """Grant (1998) ratio along survey lines: adjacent samples are summed symmetrically (±w points on the same
    line) until Σnum ≥ ``min_num`` and Σden ≥ ``min_den``; ratio = Σnum / Σden. Negative values are excluded from
    the sums. NaN where the thresholds are not reached within ``max_half_window``. IAEA-TECDOC-1363 §7.6.2."""
    import pandas as pd
    from gamma.survey import order_along_line
    order = order_along_line(df)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    out = np.full(len(df), np.nan)
    lines = df.loc[order, "line"].to_numpy()
    idx_all = pos.loc[order].to_numpy()
    n_all = np.clip(df[num].to_numpy(float), 0, None)
    d_all = np.clip(df[den].to_numpy(float), 0, None)
    for lid in pd.unique(lines):
        idx = idx_all[lines == lid]
        a = np.nan_to_num(n_all[idx])
        b = np.nan_to_num(d_all[idx])
        ca = np.concatenate([[0], np.cumsum(a)])
        cb = np.concatenate([[0], np.cumsum(b)])
        m = idx.size
        res = np.full(m, np.nan)
        todo = np.ones(m, bool)
        i = np.arange(m)
        for w in range(max_half_window + 1):
            lo, hi = np.clip(i - w, 0, m), np.clip(i + w + 1, 0, m)
            sa, sb = ca[hi] - ca[lo], cb[hi] - cb[lo]
            done = todo & (sa >= min_num) & (sb >= min_den) & (sb > 0)
            res[done] = sa[done] / sb[done]
            todo &= ~done
            if not todo.any():
                break
        out[idx] = res
    return out


def apply(values, method: str, **kw):
    """Dispatch to :func:`transform` or :func:`local`."""
    if method in GLOBAL:
        return transform(values, method, **kw)
    return local(values, method, **kw)


def separability(values, labels) -> float:
    """Fisher-type separability of classes for one variable: between-class / within-class variance (F-ratio
    of one-way ANOVA). Used to compare how well a transform separates mapped units."""
    a, ok = _valid(values)
    lab = np.asarray(labels, dtype=object)
    good = ok & np.array([l is not None and l == l for l in lab], bool)
    a, lab = a[good], lab[good]
    if a.size < 3:
        return np.nan
    groups = [a[lab == g] for g in np.unique(lab.astype(str)) if (lab.astype(str) == g).sum() >= 2]
    if len(groups) < 2:
        return np.nan
    f, _p = stats.f_oneway(*groups)
    return float(f)
