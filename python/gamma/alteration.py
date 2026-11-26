"""Hydrothermal alteration mapping from K, eTh, eU grids.

Alteration adds (potassic, sericitic, adularia) or removes K and often mobilises U, while Th is immobile — so
alteration is seen as K and U enrichment RELATIVE TO Th and relative to the normal level of the host rock. In
sedimentary terrain the host matters most: shale is K- and Th-rich, quartz sandstone and limestone are poor, so a raw
K high is usually lithology, not alteration. The indicators are therefore computed per unit of the geological map:

* Kd, Ud    Th-normalised K and U (Saunders et al. 1993; Pirkle et al.): Ks = (K̄ / Th̄) · Th with the means of the
            host unit, Kd = (K − Ks) / Ks — the departure of K from the level expected for the measured Th;
* F         Efimov (1978) F = K · eU / eTh;
* z-scores  robust z = (x − median_unit) / (1.4826 · MAD_unit) of log(K/Th), log(U/Th), Kd and Ud in every unit;
* index     composite = mean of the selected positive z-scores (K enrichment: log K/Th and Kd; U enrichment:
            log U/Th and Ud); anomaly = composite ≥ ``z_min`` over at least ``min_area_m2``.

Without a geological map the whole area is one 'unit' (global normalisation). Optionally the anomalies are related to
mapped faults: the anomaly density in distance bands from the faults versus the average (enrichment ratio). Faults are
fluid pathways, so an enrichment close to faults supports a hydrothermal origin — the distance bands show how far the
association reaches instead of an arbitrary buffer width.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage

from utils.raster_tools import Grid

INDICATORS = {"lKTh": "log10(K/eTh) — K relative to Th", "lUTh": "log10(eU/eTh) — U relative to Th",
              "Kd": "Kd — Th-normalised K", "Ud": "Ud — Th-normalised U", "F": "F = K·eU/eTh (Efimov)"}
STYLES = {"potassic": ("lKTh", "Kd"), "uranium": ("lUTh", "Ud"), "k_and_u": ("lKTh", "Kd", "lUTh", "Ud")}


def _f(a):
    return np.ma.filled(np.ma.asarray(a, float), np.nan)


def indicators(K, Th, U, units: Optional[np.ndarray] = None, min_k: float = 0.05, min_th: float = 0.3,
               min_u: float = 0.05) -> Dict[str, np.ndarray]:
    """Raw indicator grids; Kd / Ud are normalised with the means of each unit (``units`` code raster, −1 = none)."""
    K, Th, U = _f(K), np.maximum(_f(Th), min_th), _f(U)
    Kc, Uc = np.maximum(K, min_k), np.maximum(U, min_u)
    out = dict(lKTh=np.log10(Kc / Th), lUTh=np.log10(Uc / Th), F=Kc * Uc / Th)
    Kd = np.full(K.shape, np.nan)
    Ud = np.full(K.shape, np.nan)
    codes = np.zeros(K.shape, int) if units is None else units
    ok = np.isfinite(K) & np.isfinite(Th) & np.isfinite(U)
    for c in np.unique(codes[ok]):
        m = ok & (codes == c)
        if m.sum() < 10:
            continue
        rk = np.nanmean(Kc[m]) / np.nanmean(Th[m])
        ru = np.nanmean(Uc[m]) / np.nanmean(Th[m])
        Kd[m] = (Kc[m] - rk * Th[m]) / (rk * Th[m])
        Ud[m] = (Uc[m] - ru * Th[m]) / (ru * Th[m])
    out.update(Kd=Kd, Ud=Ud)
    return out


def robust_z(x: np.ndarray, units: Optional[np.ndarray] = None, min_cells: int = 30) -> np.ndarray:
    """(x − median) / (1.4826 · MAD) within every unit (globally for units smaller than ``min_cells``)."""
    z = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    if not ok.any():
        return z
    codes = np.zeros(x.shape, int) if units is None else units

    def norm(m):
        med = np.nanmedian(x[m])
        mad = 1.4826 * np.nanmedian(np.abs(x[m] - med))
        if not mad > 0:
            mad = np.nanstd(x[m]) or 1.0
        z[m] = (x[m] - med) / mad
    small = np.zeros(x.shape, bool)
    for c in np.unique(codes[ok]):
        m = ok & (codes == c)
        if m.sum() >= min_cells:
            norm(m)
        else:
            small |= m
    if small.any():
        norm(small)
    return z


def run(K, Th, U, grid: Grid, geology=None, unit_field: Optional[str] = None, style: str = "potassic",
        z_min: float = 2.0, min_area_m2: float = 0.0, smooth_cells: float = 1.0, faults=None,
        bands_m: Sequence[float] = (250, 500, 1000, 2000, 4000)) -> Dict:
    """Alteration indicators, composite index, anomaly polygons and (optionally) the association with faults.

    Returns dict(grids {name: array}, polygons GeoDataFrame, tables {name: DataFrame}, summary)."""
    from gamma import validation as val
    from gamma.mapping.pipeline import to_polygons, sieve
    units = None
    if geology is not None and unit_field:
        units, _labels = val.rasterize_classes(geology, unit_field, grid)
    raw = indicators(K, Th, U, units)
    if smooth_cells > 0:                             # light smoothing: anomalies are areas, not single cells
        from gamma.mapping.pipeline import _gauss_nan
        raw = {k: _gauss_nan(v, smooth_cells) for k, v in raw.items()}
    names = STYLES.get(style, STYLES["potassic"])
    zs = {f"z_{n}": robust_z(raw[n], units) for n in INDICATORS}
    comp = np.nanmean(np.stack([np.maximum(zs[f"z_{n}"], 0) for n in names]), axis=0)
    comp[~np.isfinite(raw["lKTh"])] = np.nan
    cell = float(grid.res[0])
    # 0 = anomaly, 1 = background, −1 = no data; the sieve removes anomaly specks and small holes
    binary = np.where(np.isfinite(comp), np.where(comp >= z_min, 0, 1), -1).astype(np.int32)
    min_cells = max(1, int(round(min_area_m2 / cell ** 2))) if min_area_m2 > 0 else 4
    anom = np.where(sieve(binary, min_cells) == 0, 0, -1).astype(np.int32)
    polys = to_polygons(anom, grid, ["alteration anomaly"], cell * 0.5)
    tables: Dict[str, pd.DataFrame] = {}
    if len(polys):
        from rasterio.features import rasterize
        ids = rasterize(((g, i + 1) for i, g in enumerate(polys.geometry)), out_shape=grid.shape,
                        transform=grid.transform, fill=0, dtype="int32")
        flat = ids.ravel()
        okp = flat > 0
        n = len(polys)

        def zmean(a):
            v = a.ravel()
            m = okp & np.isfinite(v)
            s = np.bincount(flat[m], weights=v[m], minlength=n + 1)[1:]
            c = np.bincount(flat[m], minlength=n + 1)[1:]
            with np.errstate(invalid="ignore", divide="ignore"):
                return s / c
        polys["area_ha"] = np.round(polys.geometry.area / 1e4, 1)
        polys["index_mean"] = np.round(zmean(comp), 2)
        polys["index_max"] = np.round(ndimage.maximum(np.nan_to_num(comp), ids, index=np.arange(1, n + 1)), 2)
        for k in ("Kd", "Ud", "F"):
            polys[k] = np.round(zmean(raw[k]), 3)
        if units is not None:
            host = ndimage.median(np.where(units >= 0, units, -1).astype(float), ids, index=np.arange(1, n + 1))
            polys["host"] = [_labels[int(h)] if h >= 0 else "" for h in host]
        polys = polys.sort_values("index_mean", ascending=False).reset_index(drop=True)
        polys.insert(0, "rank", np.arange(1, n + 1))
    summary = dict(style=style, z_min=z_min, anomaly_cells=int((anom == 0).sum()),
                   anomaly_km2=float((anom == 0).sum() * cell * cell / 1e6), polygons=len(polys),
                   normalised_by_unit=units is not None)
    # association with faults: anomaly density per distance band / mean density
    if faults is not None and len(faults):
        from gamma.mapping.pipeline import fault_rasters
        d, _line = fault_rasters(faults, grid, float(max(bands_m)) * 10)
        ok = np.isfinite(comp)
        base = float(np.mean(anom[ok] == 0)) if ok.any() else np.nan
        rows, lo = [], 0.0
        for hi in list(bands_m) + [np.inf]:
            m = ok & (d >= lo) & (d < hi)
            if m.any():
                dens = float(np.mean(anom[m] == 0))
                rows.append(dict(band=f"{lo:.0f}–{hi:.0f} m" if np.isfinite(hi) else f"> {lo:.0f} m",
                                 area_km2=m.sum() * cell * cell / 1e6, anomaly_share=dens,
                                 enrichment=dens / base if base else np.nan))
            lo = hi
        tables["fault_association"] = pd.DataFrame(rows)
        near = ok & (d < bands_m[1] if len(bands_m) > 1 else bands_m[0])
        summary["enrichment_near_faults"] = float(np.mean(anom[near] == 0) / base) if base and near.any() else np.nan
    grids = dict(index=comp, **{k: raw[k] for k in ("Kd", "Ud", "F")}, **zs)
    return dict(grids=grids, polygons=polys, tables=tables, summary=summary, anomaly=anom)


def self_test(K, Th, U, grid: Grid, geology=None, unit_field=None, faults=None,
              gains: Sequence[float] = (0.25, 0.5, 1.0, 2.0), width_m: float = 0.0, z_min: float = 2.0,
              style: str = "potassic", seed: int = 0) -> pd.DataFrame:
    """Detection sensitivity on the REAL grids: K (and U by half the factor) are raised by each ``gain`` (fraction)
    in a halo of ``width_m`` (default max(300 m, 3 cells)) around a quarter of the fault traces (or random lines);
    the recovered anomaly is scored (recall / precision of the halo cells) — the minimum enrichment the survey and
    the settings can detect."""
    from gamma.mapping.pipeline import fault_rasters
    import geopandas as gpd
    from shapely.geometry import LineString
    rng = np.random.default_rng(seed)
    width = width_m if width_m > 0 else max(300.0, 3 * float(grid.res[0]))
    if faults is not None and len(faults):
        f = faults.iloc[rng.permutation(len(faults))[: max(1, len(faults) // 4)]]
    else:
        x0, y0, x1, y1 = grid.bounds
        ls = []
        for _ in range(5):
            cx, cy, a = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0, np.pi)
            L = 0.3 * min(x1 - x0, y1 - y0)
            ls.append(LineString([(cx - L * np.sin(a), cy - L * np.cos(a)), (cx + L * np.sin(a), cy + L * np.cos(a))]))
        f = gpd.GeoDataFrame(geometry=ls, crs=grid.crs)
    d, _ = fault_rasters(f, grid, 10 * width)
    halo = d <= width
    base = run(K, Th, U, grid, geology, unit_field, style, z_min=z_min)["anomaly"] == 0
    rows = []
    for gain in gains:
        Kx = np.where(halo, _f(K) * (1 + gain), _f(K))
        Ux = np.where(halo, _f(U) * (1 + gain / 2), _f(U))
        res = run(Kx, Th, Ux, grid, geology, unit_field, style, z_min=z_min)
        det = (res["anomaly"] == 0) & ~base                  # new anomalies only (real ones are not counted)
        ok = np.isfinite(res["grids"]["index"]) & ~base
        tp = float(np.sum(det & halo & ok))
        rows.append(dict(k_gain_pct=100 * gain, halo_m=width, injected_km2=float((halo & ok).sum() * grid.res[0] ** 2 / 1e6),
                         recall=tp / max(float((halo & ok).sum()), 1.0),
                         precision=tp / max(float((det & ok).sum()), 1.0)))
    return pd.DataFrame(rows)
