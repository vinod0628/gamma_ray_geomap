"""DEM-based calibration of radiometric data (terrain / topographic effects, mobile uranium).

Three complementary approaches (docs/basis/04_dem_correction.md):

1. **Terrain-geometry correction** (:func:`geometry_factor`) — physical. A detector over non-flat ground sees a
   source geometry different from the infinite flat half-space assumed by the standard height correction: in
   valleys / gullies the ground subtends more than 2π sr (count rates too high), over ridges and spurs less (too
   low). Following the solid-angle approach of Schwarzer et al. (1972) and later 3-D terrain corrections, the flux
   from a uniform thick source is proportional to ∫ exp(−μ_a·r) dΩ over the ground visible from the detector.
   The factor F = Φ_terrain / Φ_flat(h) (h = height above the ground directly below) is computed from the DEM as a
   perturbation of the flat-ground flux; corrected = observed / F.
2. **Statistical terrain regression** (:func:`terrain_regression`) — empirical. Regress each channel (log scale
   by default) on DEM covariates (TWI, TPI, slope, curvature, elevation …). With a geological unit field the
   model is an ANCOVA ``log X ~ unit + β·terrain`` so the lithological level of every unit is kept and only the
   within-unit terrain trend β is removed (pooled regression would remove real lithology contrasts whenever
   units have different topography, e.g. resistant granite ridges). corrected = X · exp(−β·(t − t̄)).
3. **Th-normalisation / U-excess** (:func:`u_excess`) — Th is the least mobile of the three radioelements, so
   U predicted from Th (unit-wise regression or ratio) is the expected 'lithological' U; the residual is the
   U excess. :func:`mobility_flag` marks U excess located in valley bottoms / high-TWI cells as a possible
   *false (secondary, mobile-U / radon) anomaly* rather than a primary bedrock source.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import special

from gamma.gridding import sample_raster
from utils.raster_tools import Grid

# linear attenuation coefficients of air (1/m) at about 20 °C, 1 atm for the K, U and Th window energies
# (1.46, 1.76, 2.62 MeV) — order of magnitude after Grasty (1975) / IAEA TRS-323; adjustable in the dialog
MU_AIR = {"K": 0.0068, "U": 0.0062, "Th": 0.0051, "TC": 0.0070}


def _e2(x):
    return special.expn(2, np.maximum(x, 1e-9))


def geometry_factor(x, y, z_sensor, dem: np.ndarray, grid: Grid, mu: float = 0.0062, radius: float = 600.0,
                    min_height: float = 1.0, progress=None) -> np.ndarray:
    """Terrain-geometry factor F = Φ_terrain / Φ_flat for detectors at (x, y, z_sensor) over ``dem``.

    For every DEM cell within ``radius`` the solid angle it subtends, dΩ = A·(n̂·v̂)/r² (A = horizontal cell area
    projected on the facet with normal n̂, v̂ = unit vector cell → detector, back-facing facets ignored, no
    shadowing), weighted by exp(−μ r), is compared with the same cell on a horizontal plane through the ground
    point below the detector. The near field (r < 1.5 cells) is taken as flat (it cannot be resolved by the DEM),
    which keeps the factor finite for ground surveys with h ≈ 1 m.
    """
    x, y, zs = (np.asarray(a, float) for a in (x, y, z_sensor))
    cell = float(grid.res[0])
    dem = np.asarray(np.ma.filled(np.ma.asarray(dem, float), np.nan), float)
    from gamma.terrain import _gradients, _fill_nan
    zf, okd = _fill_nan(dem)
    dzdx, dzdy = _gradients(zf, cell)
    # unit normals of the DEM facets
    nrm = np.sqrt(dzdx ** 2 + dzdy ** 2 + 1.0)
    nx, ny, nz = -dzdx / nrm, -dzdy / nrm, 1.0 / nrm
    gx, gy = grid.cell_centers()
    ground = sample_raster(dem, grid, x, y)
    h = np.maximum(zs - ground, min_height)
    out = np.full(x.size, np.nan)
    rc = int(np.ceil(radius / cell))
    inv = ~grid.transform
    cols_f, rows_f = inv * (x, y)
    rows0, cols0 = np.floor(rows_f).astype(int), np.floor(cols_f).astype(int)
    dr, dc = np.mgrid[-rc:rc + 1, -rc:rc + 1]
    keep = np.hypot(dr, dc) * cell <= radius
    dr, dc = dr[keep], dc[keep]
    A = cell * cell
    for i in range(x.size):
        if progress and i % 2000 == 0:
            progress(int(100 * i / max(1, x.size)), f"{i}/{x.size}")
        if not np.isfinite(ground[i]) or not np.isfinite(zs[i]):
            continue
        r_ = rows0[i] + dr
        c_ = cols0[i] + dc
        ins = (r_ >= 0) & (r_ < grid.height) & (c_ >= 0) & (c_ < grid.width)
        r_, c_ = r_[ins], c_[ins]
        valid = okd[r_, c_]
        r_, c_ = r_[valid], c_[valid]
        vx = x[i] - gx[r_, c_]
        vy = y[i] - gy[r_, c_]
        vz = zs[i] - zf[r_, c_]
        rr = np.sqrt(vx * vx + vy * vy + vz * vz)
        rho = np.hypot(vx, vy)
        far = rho >= 1.5 * cell
        # actual terrain
        cosn = (nx[r_, c_] * vx + ny[r_, c_] * vy + nz[r_, c_] * vz) / np.maximum(rr, 1e-6)
        domega = np.where(far & (cosn > 0), A * cosn / (nz[r_, c_] * rr * rr), 0.0)
        # flat plane through the ground point, same horizontal cells
        rf = np.sqrt(rho * rho + h[i] * h[i])
        domega_f = np.where(far, A * h[i] / rf ** 3, 0.0)
        delta = np.sum(np.exp(-mu * rr) * domega - np.exp(-mu * rf) * domega_f)
        flat = 2.0 * np.pi * _e2(mu * h[i])                      # ∫ exp(−μ r) dΩ over the flat half space
        out[i] = 1.0 + delta / flat
    return out


def apply_geometry_correction(df: pd.DataFrame, channels: Sequence[str], factor: np.ndarray,
                              suffix: str = "_tc") -> pd.DataFrame:
    out = df.copy()
    f = np.where((factor > 0.2) & (factor < 5), factor, np.nan)
    out["terrain_F"] = factor
    for ch in channels:
        out[ch + suffix] = out[ch] / f
    return out


# ---------------------------------------------------------------------------------- statistical correction
def _design(df: pd.DataFrame, predictors: Sequence[str], unit: Optional[str]):
    T = df[list(predictors)].to_numpy(float)
    tm = np.nanmean(T, axis=0)
    ts = np.nanstd(T, axis=0)
    ts[ts == 0] = 1.0
    Tz = (T - tm) / ts
    if unit:
        u = df[unit].astype(str).to_numpy()
        levels = sorted(set(u))
        D = np.column_stack([(u == l).astype(float) for l in levels])     # one intercept per unit (no global)
    else:
        levels = []
        D = np.ones((len(df), 1))
    return Tz, D, levels, tm, ts


def terrain_regression(df: pd.DataFrame, channel: str, predictors: Sequence[str], unit: Optional[str] = None,
                       log: bool = True, robust: bool = True, suffix: str = "_dc") -> Dict:
    """Fit ``f(X) ~ [unit] + Σ β_j t_j`` and remove the terrain part. Returns dict(corrected (array), coef (table),
    r2_terrain, r2_total, n). ``f`` = log10 (concentrations) or identity. Robust = Huber IRLS weights."""
    x = df[channel].to_numpy(float)
    Tz, D, levels, tm, ts = _design(df, predictors, unit)
    with np.errstate(invalid="ignore", divide="ignore"):
        yv = np.log10(np.where(x > 0, x, np.nan)) if log else x.copy()
    ok = np.isfinite(yv) & np.isfinite(Tz).all(axis=1)
    X = np.column_stack([D, Tz])
    w = np.ones(ok.sum())
    Xo, yo = X[ok], yv[ok]
    beta = np.zeros(X.shape[1])
    for _ in range(20 if robust else 1):
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(Xo * sw[:, None], yo * sw, rcond=None)
        res = yo - Xo @ beta
        if not robust:
            break
        s = 1.4826 * np.median(np.abs(res - np.median(res))) or 1.0
        k = 1.345 * s
        w_new = np.where(np.abs(res) <= k, 1.0, k / np.maximum(np.abs(res), 1e-12))
        if np.allclose(w_new, w, atol=1e-4):
            break
        w = w_new
    nb = D.shape[1]
    b_terrain = beta[nb:]
    terr = Tz @ b_terrain                                  # terrain part (zero at the mean terrain)
    fitted_unit = D @ beta[:nb]
    resid = yv - fitted_unit - terr
    ss_tot = np.nansum((yo - yo.mean()) ** 2)
    r2_total = 1 - np.nansum((yo - Xo @ beta) ** 2) / ss_tot if ss_tot > 0 else np.nan
    # share explained by terrain alone (after the unit levels)
    r_unit = yo - (D[ok] @ np.linalg.lstsq(D[ok], yo, rcond=None)[0])
    ss_u = np.sum(r_unit ** 2)
    r2_terrain = 1 - np.sum((yo - Xo @ beta) ** 2) / ss_u if ss_u > 0 else np.nan
    if log:
        corrected = x * 10 ** (-terr)
    else:
        corrected = x - terr
    corrected = np.where(np.isfinite(terr), corrected, x)
    coef = pd.DataFrame(dict(term=[*(f"unit[{l}]" for l in levels or ["intercept"]), *predictors],
                             coefficient=beta,
                             per_unit_of_predictor=np.concatenate([beta[:nb], b_terrain / ts])))
    return dict(corrected=corrected, coef=coef, r2_total=float(r2_total), r2_terrain=float(r2_terrain),
                n=int(ok.sum()), terrain_part=terr, residual=resid, name=channel + suffix)


def u_excess(df: pd.DataFrame, u: str = "U", th: str = "Th", unit: Optional[str] = None, method: str = "regression"
             ) -> np.ndarray:
    """U − U_expected(Th): 'regression' (robust line per unit) or 'ratio' (mean U/Th per unit · Th)."""
    U, T = df[u].to_numpy(float), df[th].to_numpy(float)
    groups = df[unit].astype(str).to_numpy() if unit else np.array(["all"] * len(df))
    exp = np.full(U.size, np.nan)
    for g in np.unique(groups):
        sel = (groups == g) & np.isfinite(U) & np.isfinite(T)
        if sel.sum() < 5:
            continue
        if method == "ratio":
            exp[groups == g] = np.mean(U[sel]) / max(np.mean(T[sel]), 1e-9) * T[groups == g]
        else:
            # Theil–Sen style robust slope on a subsample
            from scipy.stats import theilslopes
            idx = np.flatnonzero(sel)
            if idx.size > 3000:
                idx = np.random.default_rng(0).choice(idx, 3000, replace=False)
            slope, icpt, *_ = theilslopes(U[idx], T[idx])
            exp[groups == g] = icpt + slope * T[groups == g]
    return U - exp


def mobility_flag(excess: np.ndarray, wetness: np.ndarray, excess_z: float = 2.0, wet_quantile: float = 0.75
                  ) -> np.ndarray:
    """1 = U excess (robust z > ``excess_z``) in a wet / low landscape position (TWI or valley index above its
    ``wet_quantile``) → possible secondary (mobile U, radon) anomaly; 2 = U excess elsewhere (candidate primary
    source); 0 = no U excess."""
    e = np.asarray(excess, float)
    w = np.asarray(wetness, float)
    v = e[np.isfinite(e)]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) or 1.0
    z = (e - med) / mad
    wq = np.nanquantile(w, wet_quantile)
    out = np.zeros(e.size, np.int8)
    hi = z > excess_z
    out[hi & (w >= wq)] = 1
    out[hi & ~(w >= wq)] = 2
    return out


def residual_correlations(df: pd.DataFrame, channels: Sequence[str], predictors: Sequence[str],
                          unit: Optional[str] = None) -> pd.DataFrame:
    """Spearman correlation of each channel (within-unit anomalies) with each terrain covariate — the
    diagnostic that tells whether a terrain correction is needed at all."""
    rows = []
    d = df.copy()
    if unit:
        for c in list(channels) + list(predictors):
            d[c] = d[c] - d.groupby(unit)[c].transform("median")
    for c in channels:
        row = {"channel": c}
        for p in predictors:
            row[p] = d[[c, p]].corr(method="spearman").iloc[0, 1]
        rows.append(row)
    return pd.DataFrame(rows)
