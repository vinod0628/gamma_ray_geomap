"""Descriptive statistics and outlier detection / treatment for survey channels.

Outlier detection methods (each returns a boolean mask of outliers for one channel):

* ``iqr``         Tukey fences: x < Q1 − k·IQR or x > Q3 + k·IQR (k = 1.5 'outlier', 3 'far out').
* ``mad``         robust z-score |x − median| / (1.4826·MAD) > t (Iglewicz & Hoaglin 1993: t = 3.5).
* ``sigma``       |x − mean| > t·σ (classical; sensitive to the outliers themselves).
* ``percentile``  outside the [p_lo, p_hi] percentiles.
* ``hampel``      along-line moving median: |x − median_w| > t·1.4826·MAD_w — spikes in profile data
                  (Hampel filter; the window is centred on the point, w points each side).
* ``range``       outside a fixed valid range [lo, hi] (e.g. negative concentrations, saturation values).
* ``log``         any of the above can be applied to log10(x) for log-normally distributed channels
                  (concentrations of K, eU, eTh are usually positively skewed).

Treatments: ``flag`` (only a column ``out_<ch>``), ``nan`` (value removed — the point keeps its other channels),
``remove`` (whole point deleted), ``clip`` (winsorised to the fence), ``median`` (replaced by the moving median
along the line), ``interp`` (linear interpolation from the valid neighbours along the line), ``mean`` / ``median_all``
(global mean / median). The original values are kept in ``<ch>_orig`` the first time a channel is changed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from gamma.survey import order_along_line

STAT_ROWS = ["count", "missing", "negative", "min", "p5", "p25", "median", "p75", "p95", "max", "mean", "std",
             "cv_pct", "skewness", "kurtosis", "mad", "geo_mean"]


def describe(values) -> Dict[str, float]:
    """Summary statistics of one channel (NaNs ignored)."""
    a = np.asarray(values, float)
    v = a[np.isfinite(a)]
    out = dict(count=int(v.size), missing=int(a.size - v.size), negative=int((v < 0).sum()))
    if v.size == 0:
        return {**out, **{k: np.nan for k in STAT_ROWS if k not in out}}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    mean, std = float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
    m2 = ((v - mean) ** 2).mean()
    skew = float(((v - mean) ** 3).mean() / m2 ** 1.5) if m2 > 0 else np.nan
    kurt = float(((v - mean) ** 4).mean() / m2 ** 2 - 3) if m2 > 0 else np.nan
    pos = v[v > 0]
    out.update(min=float(v.min()), p5=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4], max=float(v.max()),
               mean=mean, std=std, cv_pct=100 * std / mean if mean else np.nan, skewness=skew, kurtosis=kurt,
               mad=float(np.median(np.abs(v - q[2]))),
               geo_mean=float(np.exp(np.log(pos).mean())) if pos.size else np.nan)
    return out


def summary_table(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Statistics (rows) × channels (columns)."""
    data = {c: describe(df[c]) for c in columns}
    t = pd.DataFrame(data).reindex(STAT_ROWS)
    t.index.name = "statistic"
    return t.reset_index()


def grouped_table(df: pd.DataFrame, column: str, by: str) -> pd.DataFrame:
    """Statistics of one channel per group (survey line, geological unit …)."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        d = describe(g[column])
        rows.append({by: key, **{k: d[k] for k in ("count", "min", "p25", "median", "mean", "p75", "max", "std",
                                                    "cv_pct")}})
    out = pd.DataFrame(rows)
    if by == "line" and len(out):
        from gamma.survey import natural_key
        out = out.iloc[sorted(range(len(out)), key=lambda i: natural_key(out[by].iloc[i]))]
    return out.reset_index(drop=True)


def correlation(df: pd.DataFrame, columns: Sequence[str], method: str = "pearson", log: bool = False
                ) -> pd.DataFrame:
    d = df[list(columns)].astype(float)
    if log:
        d = np.log10(d.where(d > 0))
    return d.corr(method=method)


# ------------------------------------------------------------------------------------------------ outliers
def _moving(series_by_line: List[np.ndarray], w: int, fn) -> List[np.ndarray]:
    out = []
    for a in series_by_line:
        s = pd.Series(a)
        out.append(s.rolling(2 * w + 1, center=True, min_periods=max(3, w)).apply(fn, raw=True).to_numpy())
    return out


def detect(df: pd.DataFrame, column: str, method: str = "mad", threshold: float = 3.5, log: bool = False,
           lo: Optional[float] = None, hi: Optional[float] = None, window: int = 5, per_line: bool = False
           ) -> Tuple[np.ndarray, Dict[str, float]]:
    """(outlier mask aligned with ``df.index``, info dict with the fences used)."""
    x = df[column].to_numpy(float)
    mask = np.zeros(x.size, bool)
    info: Dict[str, float] = {}
    if method == "range":
        if lo is not None:
            mask |= x < lo
        if hi is not None:
            mask |= x > hi
        info.update(lower=lo if lo is not None else np.nan, upper=hi if hi is not None else np.nan)
        return mask & np.isfinite(x), info
    tx = x.copy()
    if log:
        tx = np.where(x > 0, np.log10(np.where(x > 0, x, 1)), np.nan)
    if method == "hampel":
        order = order_along_line(df)
        pos = pd.Series(np.arange(len(df)), index=df.index)
        lines = df.loc[order, "line"].to_numpy()
        idx = pos.loc[order].to_numpy()
        for lid in pd.unique(lines):
            sel = idx[lines == lid]
            s = pd.Series(tx[sel])
            win = 2 * window + 1
            med = s.rolling(win, center=True, min_periods=3).median()
            mad = (s - med).abs().rolling(win, center=True, min_periods=3).median() * 1.4826
            dev = (s - med).abs()
            m = (dev > threshold * mad.where(mad > 0)).to_numpy() & np.isfinite(s.to_numpy())
            mask[sel] = m
        info.update(window=window, threshold=threshold)
        return mask, info

    def fences(v):
        v = v[np.isfinite(v)]
        if v.size < 3:
            return -np.inf, np.inf
        if method == "iqr":
            q1, q3 = np.percentile(v, [25, 75])
            return q1 - threshold * (q3 - q1), q3 + threshold * (q3 - q1)
        if method == "mad":
            med = np.median(v)
            s = 1.4826 * np.median(np.abs(v - med))
            return (med - threshold * s, med + threshold * s) if s > 0 else (-np.inf, np.inf)
        if method == "sigma":
            m, s = v.mean(), v.std()
            return m - threshold * s, m + threshold * s
        if method == "percentile":
            p_lo = lo if lo is not None else 0.5
            p_hi = hi if hi is not None else 99.5
            a, b = np.percentile(v, [p_lo, p_hi])
            return a, b
        raise ValueError(f"unknown outlier method {method}")

    groups = [np.arange(len(df))] if not per_line else \
        [np.flatnonzero(df["line"].to_numpy() == l) for l in pd.unique(df["line"])]
    lows, highs = [], []
    for g in groups:
        a, b = fences(tx[g])
        mask[g] = (tx[g] < a) | (tx[g] > b)
        lows.append(a)
        highs.append(b)
    if not per_line:
        a, b = lows[0], highs[0]
        if log:
            a, b = 10 ** a if np.isfinite(a) else a, 10 ** b
        info.update(lower=float(a), upper=float(b))
    if log:
        mask |= np.isfinite(x) & (x <= 0) & False          # non-positive values: not outliers by themselves
    return mask & np.isfinite(x), info


def treat(df: pd.DataFrame, column: str, mask: np.ndarray, action: str = "nan", info: Optional[dict] = None,
          window: int = 5) -> pd.DataFrame:
    """Apply an outlier treatment and return the (modified copy of the) table.

    The first change of a channel keeps its original values in ``<column>_orig``; ``out_<column>`` flags the
    points that were detected (1) in the last run."""
    out = df.copy()
    flag = f"out_{column}"
    out[flag] = mask.astype(np.int8)
    if action == "flag" or not mask.any():
        return out
    if action == "remove":
        return out.loc[~mask].reset_index(drop=True)
    orig = f"{column}_orig"
    if orig not in out.columns:
        out[orig] = out[column]
    x = out[column].to_numpy(float).copy()
    if action == "nan":
        x[mask] = np.nan
    elif action == "clip":
        lo = (info or {}).get("lower", np.nan)
        hi = (info or {}).get("upper", np.nan)
        if not (np.isfinite(lo) or np.isfinite(hi)):
            v = x[~mask & np.isfinite(x)]
            lo, hi = (v.min(), v.max()) if v.size else (np.nan, np.nan)
        x[mask] = np.clip(x[mask], lo if np.isfinite(lo) else -np.inf, hi if np.isfinite(hi) else np.inf)
    elif action in ("mean", "median_all"):
        v = x[~mask & np.isfinite(x)]
        x[mask] = (v.mean() if action == "mean" else np.median(v)) if v.size else np.nan
    elif action in ("median", "interp"):
        order = order_along_line(out)
        pos = pd.Series(np.arange(len(out)), index=out.index)
        idx = pos.loc[order].to_numpy()
        lines = out.loc[order, "line"].to_numpy()
        for lid in pd.unique(lines):
            sel = idx[lines == lid]
            s = pd.Series(np.where(mask[sel], np.nan, x[sel]))
            if action == "median":
                rep = s.rolling(2 * window + 1, center=True, min_periods=1).median().to_numpy()
            else:
                rep = s.interpolate(limit_direction="both").to_numpy()
            m = mask[sel]
            vals = x[sel]
            vals[m] = rep[m]
            x[sel] = vals
    else:
        raise ValueError(f"unknown treatment {action}")
    out[column] = x
    return out


def restore(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Undo all treatments of a channel (values from ``<column>_orig``)."""
    orig = f"{column}_orig"
    out = df.copy()
    if orig in out.columns:
        out[column] = out[orig]
        out = out.drop(columns=[orig])
    flag = f"out_{column}"
    if flag in out.columns:
        out = out.drop(columns=[flag])
    return out


def qq_points(values, log: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """(theoretical normal quantiles, sorted sample values) for a normal Q-Q plot."""
    from scipy import stats as st
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if log:
        v = np.log10(v[v > 0])
    v = np.sort(v)
    if v.size > 5000:
        v = v[np.linspace(0, v.size - 1, 5000).astype(int)]
    n = v.size
    p = (np.arange(1, n + 1) - 0.5) / max(n, 1)
    return st.norm.ppf(p), v
