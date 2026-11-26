"""Automated workflow (wizard back-end): data-driven suggestions for every step and a single runner from QC to
validation. GUI-free; the wizard (gui/dialogs/auto_wizard.py) shows the suggestions, lets the user change them and
calls :func:`run`.

Steps: 1 inputs · 2 quality control · 3 ratios · 4 DEM covariates / terrain correction · 5 gridding ·
6 ML geological map · 7 validation.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gamma import dem_correction as dc
from gamma import formula, gridding, stats, survey, terrain
from gamma import validation as val
from gamma.mapping import pipeline

STANDARD_SCALES = [5_000, 10_000, 25_000, 50_000, 100_000, 200_000, 250_000, 500_000, 1_000_000, 2_000_000,
                   5_000_000]
RATIOS = [("lTh_K", "log10(Th/K)", "Th", "K"), ("lU_Th", "log10(U/Th)", "U", "Th"), ("lU_K", "log10(U/K)", "U", "K")]
DERIVS = ["slope", "tpi", "twi", "valley"]


# ============================================================================================ suggestions
def noise_level(df: pd.DataFrame, col: str) -> float:
    """Robust along-line noise σ = 1.4826·MAD(first differences)/√2 (differences of neighbouring samples on the
    same line remove the geological signal, which varies slowly at the station spacing)."""
    order = survey.order_along_line(df)
    d = df.loc[order]
    diffs = []
    for _l, g in d.groupby("line", sort=False):
        v = g[col].to_numpy(float)
        if v.size > 3:
            diffs.append(np.diff(v))
    if not diffs:
        return float("nan")
    dd = np.concatenate(diffs)
    dd = dd[np.isfinite(dd)]
    return float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2)) if dd.size else float("nan")


def suggest_qc(df: pd.DataFrame, channels: List[str]) -> Dict:
    """Hampel filter (t = 3, ±5 points) along lines: spikes per channel; action 'interp' when spikes are rare."""
    out = {}
    for c in channels:
        m, _ = stats.detect(df, c, "hampel", 3.0, window=5)
        out[c] = dict(spikes=int(m.sum()), pct=float(100 * m.mean()), negatives=int((df[c] < 0).sum()),
                      noise=noise_level(df, c), median=float(np.nanmedian(df[c])))
    worst = max((v["pct"] for v in out.values()), default=0)
    return dict(per_channel=out, method="hampel", threshold=3.0, window=5,
                action="interp" if worst < 5 else "flag", note=("spikes are rare: interpolate them along the line"
                if worst < 5 else "many detections: only flag them and check the profiles"))


def suggest_min_denominators(qc: Dict) -> Dict[str, float]:
    """Minimum denominator per channel = 2 × along-line noise (ratios of values below that are noise)."""
    pc = qc["per_channel"]
    return {c: float(max(2 * v["noise"], 1e-3)) if np.isfinite(v["noise"]) else 0.0 for c, v in pc.items()}


def suggest_grid(df: pd.DataFrame, max_cells: int = 1_500_000) -> Dict:
    line_sp, st = survey.estimate_spacing(df)
    cell = survey.suggest_cell_size(df)
    w = df.x.max() - df.x.min()
    h = df.y.max() - df.y.min()
    while (w / cell) * (h / cell) > max_cells:
        cell = survey.nice_number(cell * 1.5)
    return dict(line_spacing=float(line_sp), station_spacing=float(st), cell=float(cell),
                blank=float(round(line_sp)) if np.isfinite(line_sp) else 0.0, method="kriging", k=16)


def fit_variograms(df: pd.DataFrame, channels: List[str], cell: float) -> pd.DataFrame:
    rows = []
    for c in channels:
        x, y, v = gridding.average_in_cells(df.x, df.y, df[c], cell)
        lags, g, n = gridding.experimental_variogram(x, y, v)
        vg = gridding.fit_variogram(lags, g, n, "auto")
        rows.append(dict(channel=c, **{k: vg[k] for k in ("model", "nugget", "sill", "range")},
                         nugget_ratio=vg["nugget"] / max(vg["sill"], 1e-12)))
    return pd.DataFrame(rows)


def suggest_map_scale(gdf) -> Dict:
    """Scale of a geological map from its smallest polygons: a printed map rarely shows units smaller than
    ≈ (4 mm × scale)², so scale ≈ √(5th percentile of the polygon areas) / 0.004 — rounded to a standard scale."""
    a = gdf.geometry.area.to_numpy(float)
    a = a[a > 0]
    if a.size == 0:
        return dict(scale=50_000, target=25_000)
    p5 = float(np.percentile(a, 5))
    raw = np.sqrt(p5) / 0.004
    scale = min(STANDARD_SCALES, key=lambda s: abs(np.log(s / max(raw, 1))))
    target = min(STANDARD_SCALES, key=lambda s: abs(np.log(s / (scale / 2))))
    return dict(scale=int(scale), target=int(target), p5_area_m2=p5, estimate=float(raw))


def suggest_terrain(df: pd.DataFrame, channels: List[str], unit: Optional[str]) -> Dict:
    covs = [c for c in DERIVS if c in df.columns]
    if not covs:
        return dict(table=pd.DataFrame(), correct=[], covariates=[])
    tab = dc.residual_correlations(df, channels, covs, unit)
    correct = []
    for _, r in tab.iterrows():
        rho = max(abs(r.get("twi", 0) or 0), abs(r.get("valley", 0) or 0))
        if r["channel"] in ("U", "K") and rho >= 0.15:
            correct.append(r["channel"])
    return dict(table=tab, correct=correct, covariates=[c for c in ("twi", "valley", "tpi") if c in covs])


def suggest_unit_field(gdf) -> Optional[str]:
    """Text field with 3–30 distinct values (prefer names like UNIT, LITHO, LITHGRP, FORMATION)."""
    best, score = None, -1
    for c in gdf.columns:
        if c == gdf.geometry.name or pd.api.types.is_numeric_dtype(gdf[c]):
            continue
        n = gdf[c].nunique()
        if not 2 <= n <= 40:
            continue
        s = 10 - abs(n - 8) / 4
        if any(k in c.upper() for k in ("UNIT", "LITH", "FORM", "ROCK", "GEOL", "GROUP")):
            s += 5
        if s > score:
            best, score = c, s
    return best


def unit_separability(df: pd.DataFrame, unit: str, channels: List[str]) -> Tuple[pd.DataFrame, List[Tuple]]:
    """JM distance matrix of the legacy units on the standardised log channels; list of poorly separable pairs."""
    from gamma.analysis import jeffries_matusita
    d = df[[unit] + channels].dropna()
    X = np.log10(np.clip(d[channels].to_numpy(float), 1e-3, None))
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    units = [u for u in d[unit].unique() if (d[unit] == u).sum() >= 30]
    M = pd.DataFrame(np.nan, index=units, columns=units)
    poor = []
    for i, a in enumerate(units):
        for b in units[i + 1:]:
            jm = jeffries_matusita(X[(d[unit] == a).to_numpy()], X[(d[unit] == b).to_numpy()])
            M.loc[a, b] = M.loc[b, a] = jm
            if jm < 1.0:
                poor.append((a, b, jm))
    return M, poor


# ============================================================================================ configuration
@dataclass
class AutoConfig:
    unit_field: str
    channels: List[str] = field(default_factory=lambda: ["K", "Th", "U", "TC"])
    # 2 QC
    qc_enabled: bool = True
    qc_threshold: float = 3.0
    qc_window: int = 5
    qc_action: str = "interp"
    # 3 ratios
    ratios: List[str] = field(default_factory=lambda: [r[0] for r in RATIOS])
    min_den: Dict[str, float] = field(default_factory=dict)
    # 4 DEM
    use_dem: bool = True
    derivatives: List[str] = field(default_factory=lambda: list(DERIVS))
    tpi_radius: float = 500.0
    terrain_correct: List[str] = field(default_factory=list)
    terrain_covariates: List[str] = field(default_factory=lambda: ["twi", "valley"])
    # 5 gridding
    cell: float = 100.0
    blank: float = 0.0
    grid_method: str = "kriging"
    kriging_k: int = 16
    reuse_grids: Dict[str, str] = field(default_factory=dict)        # channel -> existing raster layer name
    # 6 ML
    model: str = "rf"
    n_estimators: int = 300
    map_scale: float = 0.0                                           # 0 = unknown -> defaults from the survey
    target_scale: float = 0.0
    line_spacing: float = 0.0
    context_scales: Tuple[int, ...] = ()
    proba_smooth_m: float = 0.0
    fusion: str = "constrained"
    p_min: float = 0.5
    margin_min: float = 0.15
    auto_threshold: bool = True           # accuracy safeguards (benchmark, docs/basis/10_method_validation.md)
    candidate_radius_m: float = -1.0      # -1 = auto
    pair_lr_min: float = 5.0
    mrf_beta: float = 2.0
    cover_units: List[str] = field(default_factory=list)   # Q3-Q4 sediments etc.: bedrock predicted below them
    legacy_evidence: bool = True          # original map as evidence (recommended, docs/basis/11)
    min_change_width_m: float = 0.0       # 0 = auto (1.25 × line spacing); < 0 = off
    use_faults: bool = True               # fault traces given: capped distance feature + barrier for smoothing
    polygon_audit: bool = True            # rank polygons whose signature fits another unit (report only)
    extra_features: List[str] = field(default_factory=list)          # names of extra rasters (e.g. magnetics)
    # 7 validation
    checkpoint_field: Optional[str] = None
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================================================ runner
def run(cfg: AutoConfig, df: pd.DataFrame, crs, geology, dem: Optional[Tuple] = None,
        extra: Optional[Dict[str, Tuple]] = None, existing: Optional[Dict[str, Tuple]] = None,
        checkpoints=None, progress: Optional[Callable[[int, str], None]] = None, faults=None) -> Dict:
    """Run the whole chain. ``dem`` / ``extra`` / ``existing`` values are (masked array, Grid).

    Returns dict(survey (DataFrame), rasters {name: dict(data, grid, cmap, categorical, class_table, group)},
    vectors {name: (gdf, group)}, tables {name: DataFrame}, summary {key: value}, log [str], result (pipeline.Result))."""
    from utils.raster_tools import align_to_grid
    prog = progress or (lambda *_: None)
    t0 = time.time()
    log: List[str] = []
    tables: Dict[str, pd.DataFrame] = {}
    rasters: Dict[str, dict] = {}
    vectors: Dict[str, tuple] = {}
    summary: Dict[str, object] = {}
    df = df.copy().reset_index(drop=True)
    ch = [c for c in cfg.channels if c in df.columns]

    # 2 QC ----------------------------------------------------------------------------------------------
    if cfg.qc_enabled:
        prog(3, "quality control")
        rows = []
        for c in ch:
            m, info = stats.detect(df, c, "hampel", cfg.qc_threshold, window=cfg.qc_window)
            df = stats.treat(df, c, m, cfg.qc_action, info, window=cfg.qc_window)
            rows.append(dict(channel=c, spikes=int(m.sum()), pct=100 * m.mean(), action=cfg.qc_action))
        tables["01_qc_outliers"] = pd.DataFrame(rows)
        log.append("QC: " + ", ".join(f"{r['channel']} {r['spikes']}" for r in rows) + f" spikes ({cfg.qc_action})")

    # 3 ratios (survey columns) ----------------------------------------------------------------------------
    prog(8, "ratios")
    for name, expr, num, den in RATIOS:
        if name in cfg.ratios and num in df and den in df:
            df[name] = formula.evaluate(expr, df, cfg.min_den.get(den, 0.0))
    log.append("ratios: " + ", ".join(cfg.ratios))

    # grid geometry -------------------------------------------------------------------------------------------
    grid = gridding.grid_for_points(df.x, df.y, cfg.cell, crs=crs)
    blank = cfg.blank or None

    # 4 DEM covariates ----------------------------------------------------------------------------------------
    feats: Dict[str, np.ndarray] = {}
    if cfg.use_dem and dem is not None:
        prog(12, "DEM derivatives")
        demg = np.ma.filled(align_to_grid(dem[0], dem[1], grid, "average"), np.nan)
        der = terrain.derivatives(demg, cfg.cell, cfg.derivatives, tpi_radius=cfg.tpi_radius)
        feats["dem"] = demg
        feats.update(der)
        for k, v in [("dem", demg)] + list(der.items()):
            rasters[f"dem_{k}" if k != "dem" else "dem_aligned"] = dict(data=np.ma.masked_invalid(v), grid=grid,
                                                                       cmap="terrain" if k == "dem" else "viridis",
                                                                       group="03_dem")
            df[k] = gridding.sample_raster(v, grid, df.x, df.y)
        # unit of each point (for per-unit statistics / ANCOVA)
        import geopandas as gpd
        pts = gpd.GeoDataFrame(df[["x", "y"]], geometry=gpd.points_from_xy(df.x, df.y), crs=crs)
        df["legacy_unit"] = val.sample_polygons(pts, geology, cfg.unit_field)
        tab = dc.residual_correlations(df, ch, [c for c in cfg.derivatives if c in df], "legacy_unit")
        tables["03_terrain_diagnostics"] = tab
        for c in cfg.terrain_correct:
            if c in df:
                r = dc.terrain_regression(df.dropna(subset=["legacy_unit"]).assign(), c,
                                          [v for v in cfg.terrain_covariates if v in df], unit="legacy_unit")
                corrected = np.full(len(df), np.nan)
                sel = df["legacy_unit"].notna().to_numpy()
                corrected[sel] = r["corrected"]
                corrected[~sel] = df.loc[~sel, c].to_numpy(float)
                df[f"{c}_dc"] = corrected
                tables[f"03_terrain_regression_{c}"] = r["coef"]
                log.append(f"terrain regression {c}: R² terrain {r['r2_terrain']:.3f}")
        if "U" in df and "Th" in df:
            df["U_excess"] = dc.u_excess(df, unit="legacy_unit")
            wet = "twi" if "twi" in df else ("valley" if "valley" in df else None)
            if wet:
                df["U_mob_flag"] = dc.mobility_flag(df["U_excess"].to_numpy(), df[wet].to_numpy())

    # 5 gridding ------------------------------------------------------------------------------------------
    vg_rows = []
    grid_cols = [f"{c}_dc" if c in cfg.terrain_correct and f"{c}_dc" in df else c for c in ch]
    grids: Dict[str, np.ndarray] = {}
    for i, (c, col) in enumerate(zip(ch, grid_cols)):
        prog(18 + int(40 * i / max(1, len(ch))), f"gridding {col}")
        if c in (existing or {}) and c in cfg.reuse_grids:
            arr, g0 = existing[c]
            z = align_to_grid(arr, g0, grid, "bilinear")
            log.append(f"grid {c}: reused existing layer {cfg.reuse_grids[c]}")
        else:
            z = gridding.interpolate(df.x, df.y, df[col], grid, cfg.grid_method, blank=blank, k=cfg.kriging_k,
                                     lines=df["line"].to_numpy())
            if cfg.grid_method == "kriging" and gridding.kriging.last_variogram:
                vg = gridding.kriging.last_variogram
                vg_rows.append(dict(channel=col, **{k: vg[k] for k in ("model", "nugget", "sill", "range")}))
        grids[c] = np.ma.filled(np.ma.asarray(z, float), np.nan)
        rasters[f"grid_{col}"] = dict(data=np.ma.masked_invalid(grids[c]), grid=grid, cmap="turbo", group="04_grids")
    if vg_rows:
        tables["04_variograms"] = pd.DataFrame(vg_rows)
    for name, expr, num, den in RATIOS:
        if name in cfg.ratios and num in grids and den in grids:
            r = formula.evaluate(expr, {num: grids[num], den: grids[den]}, cfg.min_den.get(den, 0.0))
            grids[name] = r
            rasters[f"grid_{name}"] = dict(data=np.ma.masked_invalid(r), grid=grid, cmap="RdYlBu_r", group="04_grids")
    for k, v in grids.items():
        feats[k] = v
    for name, (arr, g0) in (extra or {}).items():
        feats[name] = np.ma.filled(align_to_grid(arr, g0, grid, "bilinear"), np.nan)
    datamask = np.isfinite(grids[ch[0]]) if ch else None
    if datamask is not None:
        feats = {k: np.where(datamask, v, np.nan) for k, v in feats.items()}

    # 6 ML geological map --------------------------------------------------------------------------------
    prog(60, "machine-learning geological map")
    ls = cfg.line_spacing or survey.estimate_spacing(df)[0]
    prm = pipeline.Params(unit_field=cfg.unit_field, model=cfg.model, n_estimators=cfg.n_estimators,
                          map_scale=cfg.map_scale, target_scale=cfg.target_scale,
                          data_resolution_m=float(ls) if np.isfinite(ls) else 0.0,
                          context_scales=tuple(cfg.context_scales), proba_smooth_m=cfg.proba_smooth_m,
                          fusion=cfg.fusion, p_min=cfg.p_min, margin_min=cfg.margin_min, seed=cfg.seed,
                          auto_threshold=cfg.auto_threshold, candidate_radius_m=cfg.candidate_radius_m,
                          pair_lr_min=cfg.pair_lr_min, mrf_beta=cfg.mrf_beta, cover_units=tuple(cfg.cover_units),
                          faults=faults if (cfg.use_faults and faults is not None and len(faults)) else None,
                          polygon_audit=cfg.polygon_audit, legacy_evidence=cfg.legacy_evidence,
                          min_change_width_m=cfg.min_change_width_m)

    def sub(p, m=""):
        prog(60 + int(p * 0.3), f"ML: {m}")
    res = pipeline.run({k: np.ma.masked_invalid(v) for k, v in feats.items()}, grid, geology, prm, progress=sub)
    log += res.messages
    for k, v in res.tables.items():
        tables[f"05_{k}"] = v
    summary.update({f"ml_{k}": v for k, v in res.summary.items()})
    vectors["geomap"] = (res.polygons, "05_geomap")
    vectors["training_points"] = (res.training, "05_geomap")
    if res.audit is not None and len(res.audit):
        vectors["suspect_polygons"] = (res.audit, "05_geomap")
    if res.faults is not None and len(res.faults):
        vectors["refined_faults"] = (res.faults, "05_geomap")
    from core.symbology import ramp_colors
    cols = ramp_colors("tab20", len(res.labels))
    ctab = pd.DataFrame(dict(value=range(len(res.labels)), label=res.labels, color=cols))
    rasters["geomap_classes"] = dict(data=np.ma.masked_less(res.classes, 0), grid=grid, categorical=True,
                                     class_table=ctab, group="05_geomap", visible=False)
    rasters["geomap_probability"] = dict(data=np.ma.masked_invalid(res.pmax), grid=grid, cmap="viridis",
                                         group="05_geomap", visible=False)
    rasters["geomap_entropy"] = dict(data=np.ma.masked_invalid(res.entropy), grid=grid, cmap="magma",
                                     group="05_geomap", visible=False)
    rasters["geomap_changed"] = dict(data=np.ma.masked_less(res.changed, 0), grid=grid, categorical=True,
                                     class_table=pd.DataFrame(dict(value=[0, 1], label=["as legacy", "changed"],
                                                                   color=["#d9d9d9", "#d62728"])),
                                     group="05_geomap", visible=False)

    # 7 validation ----------------------------------------------------------------------------------------
    prog(92, "validation")
    vs = {k: v for k, v in res.summary.items() if k.startswith(("cv_", "vs_legacy", "aoa", "changed"))}
    summary.update({f"val_{k}": v for k, v in vs.items()})
    if checkpoints is not None and cfg.checkpoint_field:
        pv = val.point_validation(checkpoints, cfg.checkpoint_field,
                                  {"refined": (res.polygons, "unit"), "legacy": (geology, cfg.unit_field)})
        for name in ("refined", "legacy"):
            for k, v in pv[name]["summary"].items():
                summary[f"points_{name}_{k}"] = v
            tables[f"06_points_{name}_per_unit"] = pv[name]["per_class"]
            tables[f"06_points_{name}_confusion"] = pv[name]["confusion"].reset_index()
        summary.update({f"points_mcnemar_{k}": v for k, v in pv["mcnemar"].items()})
        try:                                                     # area-adjusted accuracy of the refined map
            cm = pv["refined"]["confusion"]
            areas = res.polygons.assign(a=res.polygons.geometry.area).groupby("unit")["a"].sum().to_dict()
            s_adj, per_adj = val.area_adjusted(cm.T, areas)
            summary["points_refined_area_adjusted_oa"] = s_adj["overall_accuracy"]
            summary["points_refined_area_adjusted_oa_se"] = s_adj["overall_accuracy_se"]
            tables["06_points_area_adjusted"] = per_adj
        except Exception as exc:  # noqa: BLE001
            log.append(f"area-adjusted accuracy not computed: {exc}")
    summary["seconds_total"] = round(time.time() - t0, 1)
    prog(100, "done")
    return dict(survey=df, rasters=rasters, vectors=vectors, tables=tables, summary=summary, log=log, result=res,
                grid=grid, config=cfg.to_dict())
