"""Analysis tools: correlation, PCA, unsupervised classification (radiometric domains), unit signatures.

Every dialog is created as ``Cls(win)`` and run with ``exec_()``; on OK the computation runs in a worker
thread (``win.run_task``) and the results are added as layers / survey columns and shown in a report window.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PyQt5.QtWidgets import (QButtonGroup, QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QRadioButton,
                             QVBoxLayout, QWidget)

from core.layers import RasterLayer, SurveyLayer
from gamma import analysis as ana
from gui import theme
from gui.widgets import (BaseDialog, CheckList, ColumnCombo, LayerCombo, combo, form_row, hint, ispin, spin)
from i18n import tr
from utils.raster_tools import align_to_grid

log = logging.getLogger("gamma")
DEFAULT_COLS = ("K", "Th", "U", "TC")


# ============================================================================================ helpers
def heatmap(ax, df: pd.DataFrame, cmap: str = "RdBu_r", vmin: Optional[float] = -1, vmax: Optional[float] = 1,
            fmt: str = "{:.2f}", title: str = ""):
    a = df.to_numpy(float)
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(a.shape[1]))
    ax.set_xticklabels([str(c)[:18] for c in df.columns], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(a.shape[0]))
    ax.set_yticklabels([str(c)[:24] for c in df.index], fontsize=7)
    ax.grid(False)
    if a.size <= 400:
        rng = (np.nanmax(a) - np.nanmin(a)) if np.isfinite(a).any() else 1
        mid = (np.nanmax(a) + np.nanmin(a)) / 2 if np.isfinite(a).any() else 0
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                if np.isfinite(a[i, j]):
                    dark = abs(a[i, j] - mid) > 0.3 * rng
                    ax.text(j, i, fmt.format(a[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if dark else "black")
    if title:
        ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im


def new_figure(w=7.0, h=5.0) -> Figure:
    return Figure(figsize=(w, h), facecolor=theme.PANEL, tight_layout=True)


def load_rasters(layers: List[RasterLayer]):
    """Rasters on the grid of the first one: ({name: masked array}, grid)."""
    ref = layers[0]
    grid = ref.grid
    out = {}
    for l in layers:
        d = l.data
        if not l.grid.same_as(grid):
            d = align_to_grid(d, l.grid, grid, "nearest" if l.categorical else "bilinear")
        out[l.name] = np.ma.masked_invalid(np.ma.filled(np.ma.asarray(d, float), np.nan))
    return out, grid


class InputPanel(QWidget):
    """Input data: columns of a survey layer, or raster layers (aligned to the first checked raster)."""

    def __init__(self, win, allow_raster: bool = True, defaults=DEFAULT_COLS, parent=None):
        super().__init__(parent)
        self.win = win
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.r_survey = QRadioButton(tr("Survey points (columns)"))
        self.r_raster = QRadioButton(tr("Rasters (grids)"))
        grp = QButtonGroup(self)
        grp.addButton(self.r_survey)
        grp.addButton(self.r_raster)
        row.addWidget(self.r_survey)
        row.addWidget(self.r_raster)
        row.addStretch(1)
        lay.addLayout(row)
        self.survey = LayerCombo(win.store, "survey")
        lay.addWidget(self.survey)
        self.cols = CheckList(height=130)
        lay.addWidget(self.cols)
        self.rasters = CheckList([l.name for l in win.store.rasters()], height=130)
        lay.addWidget(self.rasters)
        self.defaults = defaults
        self.survey.currentIndexChanged.connect(self._fill_cols)
        self.r_survey.toggled.connect(self._mode)
        has_survey = bool(win.store.surveys())
        (self.r_survey if has_survey or not allow_raster else self.r_raster).setChecked(True)
        self.r_raster.setEnabled(allow_raster)
        self._fill_cols()
        self._mode()

    def _fill_cols(self):
        l = self.survey.layer()
        cols = l.numeric_columns() if isinstance(l, SurveyLayer) else []
        self.cols.set_items(cols, [c for c in self.defaults if c in cols])

    def _mode(self, *_):
        s = self.r_survey.isChecked()
        self.survey.setVisible(s)
        self.cols.setVisible(s)
        self.rasters.setVisible(not s)

    def kind(self) -> str:
        return "survey" if self.r_survey.isChecked() else "raster"

    def names(self) -> List[str]:
        return self.cols.checked() if self.kind() == "survey" else self.rasters.checked()

    def layer(self):
        return self.survey.layer()

    def raster_layers(self) -> List[RasterLayer]:
        by = {l.name: l for l in self.win.store.rasters()}
        return [by[n] for n in self.rasters.checked() if n in by]

    def validate(self, minimum: int = 2) -> Optional[str]:
        if self.kind() == "survey" and not isinstance(self.layer(), SurveyLayer):
            return tr("Choose a survey layer.")
        if len(self.names()) < minimum:
            return tr("Choose at least {n} variables.", n=minimum)
        return None

    def gather(self) -> Dict:
        """Snapshot for the worker thread (survey: a DataFrame copy; rasters: the layer objects)."""
        if self.kind() == "survey":
            l = self.layer()
            return dict(kind="survey", layer=l, frame=l.frame(), names=self.names())
        return dict(kind="raster", layers=self.raster_layers(), names=self.names())


def gather_data(inp: Dict):
    """Worker side: {name: 1-D or 2-D array}, grid or None, frame or None."""
    if inp["kind"] == "survey":
        df = inp["frame"]
        return {n: pd.to_numeric(df[n], errors="coerce").to_numpy(float) for n in inp["names"]}, None, df
    data, grid = load_rasters(inp["layers"])
    return data, grid, None


def _subsample(n: int, k: int = 5000, seed: int = 0):
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, k, replace=False))


# ============================================================================================ correlation
class CorrelationDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Correlation and scatter plots"),
                         tr("Correlation matrix and scatter-plot matrix of radiometric channels, ratios and "
                            "covariates. Spearman (rank) correlation is robust to outliers and skewed data."), win)
        self.win = win
        self.inp = InputPanel(win)
        self.body.addWidget(self.inp)
        f = QFormLayout()
        self.method = form_row(f, tr("Method"), combo({"pearson": "Pearson", "spearman": "Spearman (rank)"},
                                                      "spearman"))
        self.log = form_row(f, tr("Log10 of positive values"), QCheckBox())
        self.colour = ColumnCombo(None, numeric=False, allow_none=True)
        form_row(f, tr("Colour points by (survey)"), self.colour, tr("e.g. a geological unit or cluster column"))
        self.body.addLayout(f)
        self.inp.survey.currentIndexChanged.connect(self._colours)
        self._colours()
        self.resize(560, 640)

    def _colours(self):
        l = self.inp.layer()
        self.colour.set_frame(l.frame() if isinstance(l, SurveyLayer) else None)
        for c in ("geo_unit", "cluster", "unit"):
            i = self.colour.findData(c)
            if i >= 0:
                self.colour.setCurrentIndex(i)
                break

    def validate(self):
        return self.inp.validate(2)

    def accept(self):
        super().accept()
        inp = self.inp.gather()
        method, log10 = self.method.currentData(), self.log.isChecked()
        col_by = self.colour.column() if inp["kind"] == "survey" else None

        def job(progress):
            data, _grid, df = gather_data(inp)
            mat = pd.DataFrame({k: np.ravel(np.ma.filled(np.ma.asarray(v, float), np.nan)) for k, v in data.items()})
            if log10:
                mat = np.log10(mat.where(mat > 0))
            corr = mat.corr(method=method)
            ok = mat.notna().all(axis=1).to_numpy()
            idx = np.flatnonzero(ok)
            sub = idx[_subsample(idx.size)]
            groups = df[col_by].astype(str).to_numpy()[sub] if (col_by and df is not None) else None
            return dict(corr=corr, sample=mat.iloc[sub].reset_index(drop=True), groups=groups, n=int(ok.sum()))

        self.win.run_task(job, self._done, tr("Correlation"))

    def _done(self, r):
        corr = r["corr"]
        f1 = new_figure(6, 5)
        heatmap(f1.add_subplot(111), corr, title=tr("Correlation ({m})", m=self.method.currentText()))
        names = list(corr.columns)[:6]
        n = len(names)
        f2 = new_figure(2.0 * n + 1, 2.0 * n + 0.5)
        s = r["sample"]
        groups = r["groups"]
        cats = sorted(set(groups)) if groups is not None else [None]
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                ax = f2.add_subplot(n, n, i * n + j + 1)
                if i == j:
                    ax.hist(s[a].dropna(), bins=40, color=theme.ACCENT)
                else:
                    for k, g in enumerate(cats[:12]):
                        sel = np.ones(len(s), bool) if g is None else groups == g
                        ax.scatter(s[b][sel], s[a][sel], s=2, alpha=0.5, label=g, color=theme.SERIES[k % 7]
                                   if g is not None else theme.ACCENT, linewidths=0)
                    ax.set_title(f"r={corr.loc[a, b]:.2f}", fontsize=7)
                if i == n - 1:
                    ax.set_xlabel(b, fontsize=7)
                if j == 0:
                    ax.set_ylabel(a, fontsize=7)
                ax.tick_params(labelsize=6)
        if groups is not None and n > 1:
            f2.axes[1].legend(fontsize=6, markerscale=3, loc="best")
        run_id, folder = self.win.new_run("correlation")
        self.win.show_report(tr("Correlation"), dict(points=r["n"], method=self.method.currentData()),
                             {"correlation": corr.reset_index().rename(columns={"index": "variable"})},
                             {"correlation_matrix": f1, "scatter_matrix": f2}, folder)


# ============================================================================================ PCA
class PCADialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Principal component analysis"),
                         tr("PCA of standardised channels. With the centred log-ratio (clr) transform K, eTh and "
                            "eU are treated as a composition (relative proportions) — recommended for "
                            "lithological discrimination."), win)
        self.win = win
        self.inp = InputPanel(win, defaults=("K", "Th", "U"))
        self.body.addWidget(self.inp)
        f = QFormLayout()
        self.transform = form_row(f, tr("Transform"), combo({"none": "None (standardised values)",
                                                            "log": "Log10", "clr": "Centred log-ratio (clr)"}, "clr"))
        self.ncomp = form_row(f, tr("Components to save"), ispin(3, 1, 20))
        self.body.addLayout(f)
        self.resize(560, 600)

    def validate(self):
        return self.inp.validate(2)

    def accept(self):
        super().accept()
        inp = self.inp.gather()
        tf, k = self.transform.currentData(), self.ncomp.value()

        def job(progress):
            data, grid, df = gather_data(inp)
            Xv, valid, names = ana.prepare_matrix(data, tf, standardize=True)
            if len(Xv) < 3:
                raise ValueError(tr("Not enough complete records."))
            res = ana.pca(Xv, names, min(k, len(names)))
            shape = next(iter(data.values())).shape
            return dict(res=res, valid=valid, shape=shape, grid=grid, names=names)

        self.win.run_task(job, lambda r: self._done(r, inp), tr("PCA"))

    def _done(self, r, inp):
        res, valid = r["res"], r["valid"]
        scores = res["scores"]
        run_id, folder = self.win.new_run("pca")
        pcs = list(res["loadings"].columns)
        if inp["kind"] == "survey":
            layer = inp["layer"]
            df = layer.frame()
            for i, pc in enumerate(pcs):
                col = np.full(len(df), np.nan)
                col[valid] = scores[:, i]
                df[pc] = col
            layer.update_columns(df)
            self.win.survey_updated(layer, tr("PCA: {cols} added to {name}", cols=", ".join(pcs), name=layer.name))
        else:
            for i, pc in enumerate(pcs):
                a = np.full(valid.size, np.nan)
                a[valid] = scores[:, i]
                self.win.add_result_raster(pc, a.reshape(r["shape"]), r["grid"], folder=folder, cmap="RdBu_r",
                                           description=f"PCA {pc} of {', '.join(r['names'])}")
        var = res["variance"]
        f1 = new_figure(9, 4)
        ax = f1.add_subplot(121)
        ax.bar(var["component"], var["explained_pct"], color=theme.ACCENT)
        ax.plot(var["component"], var["cumulative_pct"], "o-", color=theme.WARN)
        ax.set_ylabel(tr("Explained variance (%)"))
        ax.set_title(tr("Scree plot"))
        ax2 = f1.add_subplot(122)
        if scores.shape[1] >= 2:
            sub = _subsample(len(scores), 4000)
            ax2.scatter(scores[sub, 0], scores[sub, 1], s=2, alpha=0.3, color=theme.MUTED, linewidths=0)
            L = res["loadings"]
            scale = np.nanmax(np.abs(scores[sub, :2])) / max(np.nanmax(np.abs(L.iloc[:, :2].to_numpy())), 1e-9) * 0.8
            for name, row in L.iterrows():
                ax2.annotate("", xy=(row.iloc[0] * scale, row.iloc[1] * scale), xytext=(0, 0),
                             arrowprops=dict(arrowstyle="->", color=theme.BAD, lw=1.5))
                ax2.text(row.iloc[0] * scale * 1.08, row.iloc[1] * scale * 1.08, str(name), color=theme.BAD, fontsize=8)
            ax2.set_xlabel("PC1")
            ax2.set_ylabel("PC2")
            ax2.set_title(tr("Biplot"))
        f2 = new_figure(5, 4)
        heatmap(f2.add_subplot(111), res["loadings"], title=tr("Loadings"))
        self.win.show_report(tr("Principal component analysis"),
                             dict(records=int(valid.sum()), transform=self.transform.currentData(),
                                  **{f"{c}_explained_pct": float(v) for c, v in zip(var["component"], var["explained_pct"])}),
                             {"loadings": res["loadings"].reset_index().rename(columns={"index": "variable"}),
                              "eigenvectors": res["vectors"].reset_index().rename(columns={"index": "variable"}),
                              "explained_variance": var},
                             {"scree_biplot": f1, "loadings": f2}, folder)


# ============================================================================================ clustering
class ClusterDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Unsupervised classification (radiometric domains)"),
                         tr("k-means or Gaussian mixture clustering of standardised channels. On rasters the "
                            "classes can be converted to polygons ('radiometric domains') and compared with the "
                            "geological map."), win)
        self.win = win
        self.inp = InputPanel(win, defaults=("K", "Th", "U"))
        self.body.addWidget(self.inp)
        f = QFormLayout()
        self.method = form_row(f, tr("Method"), combo({"kmeans": "k-means", "gmm": "Gaussian mixture (GMM)"}))
        self.transform = form_row(f, tr("Transform"), combo({"none": "None", "log": "Log10",
                                                            "clr": "Centred log-ratio (clr)"}, "log"))
        self.k = form_row(f, tr("Number of classes k"), ispin(6, 2, 40))
        self.auto = form_row(f, tr("GMM: choose k by BIC"), QCheckBox(),
                             tr("Fit k = 2 … k and keep the model with the lowest Bayesian information criterion"))
        self.unit = ColumnCombo(None, numeric=False, allow_none=True)
        form_row(f, tr("Compare with unit column (survey)"), self.unit)
        self.geology = LayerCombo(win.store, "polygon", allow_none=True)
        form_row(f, tr("Compare with geology polygons"), self.geology)
        self.geo_field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Geology unit field"), self.geo_field)
        self.polys = form_row(f, tr("Rasters: create domain polygons"), QCheckBox())
        self.sieve = form_row(f, tr("Polygons: minimum size (cells)"), ispin(9, 1, 100000))
        self.body.addLayout(f)
        self.inp.survey.currentIndexChanged.connect(self._fill)
        self.geology.currentIndexChanged.connect(self._fill_geo)
        self._fill()
        self._fill_geo()
        self.resize(580, 720)

    def _fill(self):
        l = self.inp.layer()
        self.unit.set_frame(l.frame() if isinstance(l, SurveyLayer) else None)

    def _fill_geo(self):
        g = self.geology.layer()
        self.geo_field.set_frame(g.gdf if g is not None else None)
        i = self.geo_field.findData("UNIT")
        if i >= 0:
            self.geo_field.setCurrentIndex(i)

    def validate(self):
        return self.inp.validate(1)

    def accept(self):
        super().accept()
        inp = self.inp.gather()
        method, tf, k = self.method.currentData(), self.transform.currentData(), self.k.value()
        auto = self.auto.isChecked() and method == "gmm"
        unit_col = self.unit.column() if inp["kind"] == "survey" else None
        geo = self.geology.layer()
        geo_gdf = geo.gdf.copy() if geo is not None else None
        geo_field = self.geo_field.column()
        make_polys, sieve_cells = self.polys.isChecked(), self.sieve.value()

        def job(progress):
            data, grid, df = gather_data(inp)
            progress(10, "preparing")
            Xv, valid, names = ana.prepare_matrix(data, tf, standardize=True)
            if len(Xv) < k:
                raise ValueError(tr("Not enough complete records."))
            progress(30, "clustering")
            res = ana.cluster(Xv, method, k, (2, k) if auto else None)
            shape = next(iter(data.values())).shape
            lab = np.full(valid.size, -1)
            lab[valid] = res["labels"]
            out = dict(res=res, labels=lab, shape=shape, grid=grid, names=names)
            ref = None
            if df is not None and unit_col:
                ref = df[unit_col].astype(str).to_numpy()
            elif geo_gdf is not None and geo_field:
                from gamma.validation import rasterize_classes, sample_polygons
                if grid is not None:
                    codes, labels = rasterize_classes(geo_gdf, geo_field, grid)
                    ref = np.where(codes.ravel() >= 0, np.asarray(labels, dtype=object)[np.maximum(codes.ravel(), 0)],
                                   None)
                elif df is not None:
                    import geopandas as gpd
                    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df["x"], df["y"]), crs=geo_gdf.crs)
                    ref = sample_polygons(pts, geo_gdf, geo_field)
            if ref is not None:
                ok = (lab >= 0) & np.array([r is not None and r == r for r in ref])
                out["crosstab"] = ana.crosstab(lab[ok], np.asarray(ref, dtype=object)[ok].astype(str))
            if grid is not None and make_polys:
                progress(80, "polygons")
                from gamma.maps import polygonize
                from gamma.mapping.pipeline import sieve
                cls = sieve(lab.reshape(shape).astype(np.int32), sieve_cells)
                out["sieved"] = cls
                out["polygons"] = polygonize(cls, grid, field="cluster")
            return out

        self.win.run_task(job, lambda r: self._done(r, inp), tr("Clustering"))

    def _done(self, r, inp):
        from core.symbology import ramp_colors
        res = r["res"]
        k = res["k"]
        run_id, folder = self.win.new_run("cluster")
        colours = ramp_colors("tab10" if k <= 10 else "tab20", k)
        table = pd.DataFrame(dict(value=np.arange(k), label=[f"class {i + 1}" for i in range(k)], color=colours))
        centres = pd.DataFrame(res["centres"], columns=r["names"])
        centres.insert(0, "class", np.arange(1, k + 1))
        if inp["kind"] == "survey":
            layer = inp["layer"]
            df = layer.frame()
            df["cluster"] = np.where(r["labels"] >= 0, r["labels"] + 1, np.nan)
            layer.update_columns(df)
            layer.set_graduated("cluster", cmap="tab10" if k <= 10 else "tab20", vmin=0.5, vmax=k + 0.5)
            self.win.survey_updated(layer, tr("Clustering: column 'cluster' (1…{k}) added to {name}", k=k,
                                              name=layer.name))
        else:
            data = np.ma.masked_less(r.get("sieved", r["labels"].reshape(r["shape"])), 0)
            self.win.add_result_raster(f"{run_id}_classes", data, r["grid"], folder=folder, categorical=True,
                                       class_table=table, description=f"{self.method.currentText()} k={k}")
            if "polygons" in r and len(r["polygons"]):
                g = r["polygons"]
                g["label"] = [f"class {c + 1}" for c in g["cluster"]]
                self.win.add_result_vector(f"{run_id}_domains", g, folder=folder,
                                           style=dict(facecolor="none", edgecolor="#202020", linewidth=0.6))
        tables = {"class_centres_standardised": centres}
        figs = {}
        if len(res["bic"]):
            tables["bic"] = res["bic"]
        if "crosstab" in r:
            ct = r["crosstab"]
            ct.index = [f"class {i + 1}" for i in ct.index]
            tables["classes_vs_units"] = ct.reset_index().rename(columns={"index": "class"})
            f = new_figure(max(6, 0.5 * ct.shape[1] + 3), max(4, 0.35 * ct.shape[0] + 2))
            norm = ct.div(ct.sum(axis=0).replace(0, np.nan), axis=1) * 100
            heatmap(f.add_subplot(111), norm, cmap="viridis", vmin=0, vmax=100, fmt="{:.0f}",
                    title=tr("% of each unit in each class"))
            figs["classes_vs_units"] = f
        f2 = new_figure(6, 4)
        heatmap(f2.add_subplot(111), centres.set_index("class"), title=tr("Class centres (z-scores)"),
                vmin=-2.5, vmax=2.5)
        figs["centres"] = f2
        self.win.show_report(tr("Unsupervised classification"), dict(method=self.method.currentData(), k=k,
                                                                    records=int((r["labels"] >= 0).sum())),
                             tables, figs, folder)


# ============================================================================================ signatures
class UnitSignatureDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Radiometric signatures of geological units"),
                         tr("Statistics of the channels per mapped unit, Kruskal–Wallis tests, channel ranking by "
                            "F-ratio and pairwise Jeffries–Matusita separability (0 = identical, 2 = fully "
                            "separable; > 1.9 good, < 1.0 poor). Shows which units gamma-ray data can "
                            "distinguish."), win)
        self.win = win
        f = QFormLayout()
        self.survey = form_row(f, tr("Survey"), LayerCombo(win.store, "survey"))
        self.geology = form_row(f, tr("Geology polygons"), LayerCombo(win.store, "polygon", allow_none=True,
                                                                      none_text=tr("— use a survey column —")))
        self.field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Unit field / column"), self.field)
        self.min_n = form_row(f, tr("Minimum points per unit"), ispin(30, 3, 100000))
        self.transform = form_row(f, tr("Separability on"), combo({"none": "standardised values",
                                                                  "log": "log10 values", "clr": "clr (composition)"},
                                                                 "log"))
        self.add_col = form_row(f, tr("Add unit to survey as 'geo_unit'"), QCheckBox())
        self.add_col.setChecked(True)
        self.body.addLayout(f)
        self.cols = CheckList(height=120)
        self.body.addWidget(hint(tr("Channels")))
        self.body.addWidget(self.cols)
        self.survey.currentIndexChanged.connect(self._fill)
        self.geology.currentIndexChanged.connect(self._fill)
        self._fill()
        self.resize(560, 660)

    def _fill(self):
        s = self.survey.layer()
        g = self.geology.layer()
        cols = s.numeric_columns() if isinstance(s, SurveyLayer) else []
        self.cols.set_items(cols, [c for c in ("K", "Th", "U", "TC") if c in cols])
        self.field.set_frame(g.gdf if g is not None else (s.frame() if isinstance(s, SurveyLayer) else None))
        for name in ("UNIT", "LITHGRP", "unit", "geo_unit"):
            i = self.field.findData(name)
            if i >= 0:
                self.field.setCurrentIndex(i)
                break
        self.add_col.setEnabled(g is not None)

    def validate(self):
        if not isinstance(self.survey.layer(), SurveyLayer):
            return tr("Choose a survey layer.")
        if not self.field.column():
            return tr("Choose the unit field.")
        if not self.cols.checked():
            return tr("Choose at least one channel.")
        return None

    def accept(self):
        super().accept()
        layer = self.survey.layer()
        df = layer.frame()
        geo = self.geology.layer()
        geo_gdf = geo.gdf.copy() if geo is not None else None
        field, chans = self.field.column(), self.cols.checked()
        min_n, tf = self.min_n.value(), self.transform.currentData()

        def job(progress):
            d = df.copy()
            if geo_gdf is not None:
                import geopandas as gpd
                from gamma.validation import sample_polygons
                pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(d["x"], d["y"]), crs=layer.gdf.crs)
                d["geo_unit"] = sample_polygons(pts, geo_gdf, field)
                ucol = "geo_unit"
            else:
                ucol = field
            progress(40, "statistics")
            sig = ana.unit_signatures(d, ucol, chans, min_n=min_n, transform=tf)
            return dict(sig=sig, units=d[ucol].to_numpy(dtype=object) if geo_gdf is not None else None,
                        frame=d, ucol=ucol)

        self.win.run_task(job, lambda r: self._done(r, layer, chans), tr("Unit signatures"))

    def _done(self, r, layer, chans):
        sig = r["sig"]
        if r["units"] is not None and self.add_col.isChecked():
            df = layer.frame()
            df["geo_unit"] = [("" if (u is None or u != u) else str(u)) for u in r["units"]]
            layer.update_columns(df)
            self.win.survey_updated(layer, tr("Column 'geo_unit' added to {name}", name=layer.name))
        units = sig["units"]
        d = r["frame"]
        d = d[d[r["ucol"]].astype(str).isin(units)]
        n = len(chans)
        ncol = min(2, n)
        nrow = int(np.ceil(n / ncol))
        f1 = new_figure(7 * ncol, 3.2 * nrow)
        short = [u[:22] for u in units]
        for i, c in enumerate(chans):
            ax = f1.add_subplot(nrow, ncol, i + 1)
            data = [d.loc[d[r["ucol"]].astype(str) == u, c].dropna().to_numpy(float) for u in units]
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(units) + 1))
            ax.set_xticklabels(short, rotation=35, ha="right", fontsize=7)
            ax.set_title(c)
        f2 = new_figure(max(6, 0.6 * len(units) + 3), max(5, 0.5 * len(units) + 2))
        jm = sig["jm"].copy()
        jm.index = short
        jm.columns = short
        heatmap(f2.add_subplot(111), jm, cmap="viridis", vmin=0, vmax=2, title=tr("Jeffries–Matusita separability"))
        run_id, folder = self.win.new_run("signatures")
        summ = dict(units=len(units), channels=", ".join(chans))
        if len(sig["pairs"]):
            p = sig["pairs"].iloc[0]
            summ["least_separable_pair"] = f"{p['unit_a']} / {p['unit_b']} (JM {p['jm']:.2f})"
            summ["pairs_jm_below_1"] = int((sig["pairs"]["jm"] < 1.0).sum())
        if len(sig["tests"]):
            summ["best_channel_f_ratio"] = str(sig["tests"].iloc[0]["channel"])
        self.win.show_report(tr("Radiometric signatures of geological units"), summ,
                             {"unit_statistics": sig["stats"], "channel_tests": sig["tests"],
                              "jm_matrix": sig["jm"].reset_index().rename(columns={"index": "unit"}),
                              "unit_pairs": sig["pairs"]},
                             {"boxplots": f1, "jm_separability": f2}, folder)
