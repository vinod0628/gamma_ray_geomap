"""Gridding dialog: survey columns -> rasters, with a settings page per interpolation method.

Kriging page = semivariogram workbench: experimental (omnidirectional or directional) semivariogram, model type,
nugget / sill / range, anisotropy, automatic fit, live model curve, leave-one-out cross-validation, search
neighbourhood. Other pages: IDW, minimum curvature, bi-directional line gridding, radial basis functions,
linear / nearest. Engine: gamma/gridding.py; method basis: docs/basis/02_ratios_gridding_maps.md.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                             QRadioButton, QSplitter, QStackedWidget, QVBoxLayout, QWidget)

from core.layers import SurveyLayer
from gamma import gridding
from gamma import survey as gsurvey
from gui import theme
from gui.widgets import BaseDialog, CheckList, LayerCombo, MplWidget, combo, form_row, hint, ispin, spin
from i18n import tr
from utils.raster_tools import Grid

log = logging.getLogger("gamma")

METHOD_HELP = {
    "kriging": "Ordinary kriging — best linear unbiased estimate from a semivariogram model. The nugget absorbs "
               "the Poisson counting noise of gamma-ray data, so noisy samples are smoothed rather than honoured. "
               "Fit the model to the experimental semivariogram (Auto fit) and check it by cross-validation "
               "(MSSE ≈ 1). Use anisotropy when the geology has a strike direction.",
    "idw": "Inverse distance weighting — weighted moving average of the nearest points (w = 1/(d² + s²)^(p/2)). "
           "Simple and robust; never overshoots. Power 2 is usual; a smoothing distance s > 0 reduces the "
           "'bull's-eye' effect around noisy samples.",
    "mincurv": "Minimum curvature with tension (Briggs 1974; Smith & Wessel 1990) — the classical method for "
               "airborne line data. Tension 0 = pure minimum curvature (may overshoot between lines); "
               "0.25–0.35 typical for radiometrics; → 1 = harmonic surface without overshoot.",
    "bidir": "Bi-directional line gridding (IAEA-TECDOC-1363 §7.5.1) — interpolation along each line, then across "
             "the lines. Keeps the along-line resolution; best for parallel lines roughly perpendicular to strike. "
             "The line direction is detected automatically.",
    "rbf": "Radial basis functions — smooth spline surface through (or near, with smoothing) the points, using local "
           "neighbourhoods. Thin-plate spline is the usual choice; increase smoothing for noisy channels.",
    "linear": "Linear interpolation on the Delaunay triangulation of the points — exact, no extrapolation outside "
              "the convex hull, faceted between lines. Mainly for checks.",
    "nearest": "Nearest point value — exact, blocky. Useful for categorical columns and quick checks.",
}


def _fmt(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:,.4g}" if abs(v) < 1e5 else f"{v:,.0f}"


class GridDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Gridding"),
                         tr("Interpolate survey columns onto a regular grid. Cell size ≈ ¼–⅕ of the line spacing "
                            "(IAEA-TECDOC-1363 §7.5); cells farther than the blanking distance from any point stay "
                            "empty."), win, ok_text=tr("Grid"))
        self.win = win
        self._exp = None                                        # (lags, gamma, counts) of the current variogram
        self._dir_exp = None                                    # directional variograms (major, minor)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_inputs())
        split.addWidget(self._build_methods())
        split.setStretchFactor(1, 2)
        split.setSizes([360, 640])
        self.body.addWidget(split, 1)
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(120)
        self._redraw_timer.timeout.connect(self._draw_variogram)
        self.survey.currentIndexChanged.connect(self._survey_changed)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.cell.valueChanged.connect(self._update_info)
        self._survey_changed()
        self._method_changed()
        self.resize(1120, 860)

    # ================================================================== layout
    def _build_inputs(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 6, 0)
        f = QFormLayout()
        self.survey = LayerCombo(self.win.store, "survey")
        f.addRow(tr("Survey"), self.survey)
        lay.addLayout(f)
        lay.addWidget(QLabel(tr("Columns to grid")))
        self.cols = CheckList(height=170)
        self.cols.list.itemChanged.connect(lambda _i: self._columns_changed())
        lay.addWidget(self.cols)
        self.spacing = hint("")
        lay.addWidget(self.spacing)
        g = QGroupBox(tr("Output grid"))
        gf = QFormLayout(g)
        self.cell = spin(50.0, 0.01, 1e6, 2, 5.0)
        form_row(gf, tr("Cell size"), self.cell, tr("Map units (metres); ≈ ¼ of the line spacing"))
        self.blank = spin(0.0, 0.0, 1e7, 0, 50.0, special=tr("off"))
        form_row(gf, tr("Blanking distance"), self.blank,
                 tr("Cells farther than this from the nearest point become NoData (default: one line spacing)"))
        self.clip = LayerCombo(self.win.store, "polygon", allow_none=True)
        form_row(gf, tr("Clip to polygons"), self.clip, tr("Optional: keep only cells inside these polygons"))
        lay.addWidget(g)
        self.info = hint("")
        lay.addWidget(self.info)
        f2 = QFormLayout()
        self.method = combo(gridding.METHODS, "kriging")
        f2.addRow(tr("Method"), self.method)
        lay.addLayout(f2)
        self.method_help = hint("")
        lay.addWidget(self.method_help)
        lay.addStretch(1)
        return w

    def _build_methods(self) -> QWidget:
        self.pages = QStackedWidget()
        self.page_index = {}
        for key, builder in (("kriging", self._page_kriging), ("idw", self._page_idw), ("mincurv", self._page_mincurv),
                             ("bidir", self._page_bidir), ("rbf", self._page_rbf), ("linear", self._page_none),
                             ("nearest", self._page_none)):
            self.page_index[key] = self.pages.addWidget(builder())
        return self.pages

    # ------------------------------------------------------------------ kriging page
    def _page_kriging(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(6, 0, 0, 0)
        top = QHBoxLayout()
        # experimental variogram
        ge = QGroupBox(tr("Experimental semivariogram"))
        fe = QFormLayout(ge)
        self.v_col = QComboBox()
        fe.addRow(tr("Column"), self.v_col)
        self.v_lags = ispin(15, 5, 60)
        fe.addRow(tr("Number of lags"), self.v_lags)
        self.v_maxlag = spin(0.0, 0.0, 1e8, 0, 100.0, special=tr("auto"))
        form_row(fe, tr("Maximum lag distance"), self.v_maxlag, tr("auto = 35 % of the survey diagonal"))
        self.v_dir = QCheckBox(tr("Show directional semivariograms (major / minor axis)"))
        fe.addRow("", self.v_dir)
        self.v_decl = QCheckBox(tr("Average points within each cell first (declustering)"))
        self.v_decl.setChecked(True)
        self.v_decl.setToolTip(tr("Line data are much denser along lines than across; cell averaging balances the "
                                  "sample and reduces the counting noise"))
        fe.addRow("", self.v_decl)
        b = QPushButton(theme.icon("mdi6.auto-fix"), tr("Compute && auto fit"))
        b.setProperty("primary", True)
        b.clicked.connect(lambda: self._compute_variogram(fit=True))
        b2 = QPushButton(theme.icon("mdi6.chart-scatter-plot"), tr("Compute only"))
        b2.clicked.connect(lambda: self._compute_variogram(fit=False))
        row = QHBoxLayout()
        row.addWidget(b)
        row.addWidget(b2)
        fe.addRow(row)
        top.addWidget(ge, 1)
        # model
        gm = QGroupBox(tr("Semivariogram model"))
        fm = QFormLayout(gm)
        self.m_type = combo({k: v for k, v in gridding.VARIOGRAM_MODELS.items() if k != "auto"}, "spherical")
        fm.addRow(tr("Model"), self.m_type)
        self.m_auto_type = QCheckBox(tr("auto fit chooses the model type"))
        self.m_auto_type.setChecked(True)
        fm.addRow("", self.m_auto_type)
        self.m_nugget = spin(0.0, 0.0, 1e12, 6, 0.01)
        form_row(fm, tr("Nugget C₀"), self.m_nugget, tr("Variance at zero distance: counting noise + micro-scale "
                                                        "variation"))
        self.m_sill = spin(1.0, 1e-12, 1e12, 6, 0.1)
        form_row(fm, tr("Sill C₀ + C"), self.m_sill, tr("Total variance reached at the range"))
        self.m_range = spin(1000.0, 1e-3, 1e9, 1, 100.0)
        form_row(fm, tr("Range a (m)"), self.m_range, tr("Distance at which the semivariogram reaches the sill "
                                                         "(practical range for exponential / Gaussian)"))
        self.m_angle = spin(0.0, 0.0, 180.0, 1, 5.0, suffix="°")
        form_row(fm, tr("Anisotropy azimuth"), self.m_angle, tr("Direction of the major range, degrees clockwise "
                                                                "from north (e.g. the geological strike)"))
        self.m_ratio = spin(1.0, 0.05, 1.0, 2, 0.05)
        form_row(fm, tr("Anisotropy ratio"), self.m_ratio, tr("Minor range / major range (1 = isotropic)"))
        top.addWidget(gm, 1)
        lay.addLayout(top)
        self.v_plot = MplWidget(6, 2.8)
        self.v_plot.setMinimumHeight(230)
        lay.addWidget(self.v_plot, 1)
        self.v_info = hint(tr("Press 'Compute & auto fit' to estimate the semivariogram of the selected column."))
        lay.addWidget(self.v_info)
        bottom = QHBoxLayout()
        gs = QGroupBox(tr("Search neighbourhood and options"))
        fs = QFormLayout(gs)
        self.k_n = ispin(16, 4, 64)
        form_row(fs, tr("Neighbours"), self.k_n, tr("Points used for every cell (local ordinary kriging)"))
        self.k_quad = QCheckBox(tr("Quadrant search (neighbours from several lines)"))
        self.k_quad.setChecked(True)
        fs.addRow("", self.k_quad)
        self.k_std = QCheckBox(tr("Also write the kriging standard deviation"))
        fs.addRow("", self.k_std)
        self.k_per_col = QRadioButton(tr("Fit the model automatically for each column"))
        self.k_this = QRadioButton(tr("Use the model shown for all columns"))
        self.k_this.setChecked(True)
        fs.addRow("", self.k_this)
        fs.addRow("", self.k_per_col)
        bottom.addWidget(gs, 2)
        gc = QGroupBox(tr("Leave-one-out check"))
        fc = QVBoxLayout(gc)
        cv = QPushButton(theme.icon("mdi6.check-decagram-outline"), tr("Cross-validate"))
        cv.clicked.connect(lambda: self._cross_validate("kriging"))
        fc.addWidget(cv)
        self.k_cv = hint(tr("RMSE, bias and MSSE (≈ 1 for a good model) at 500 points."))
        fc.addWidget(self.k_cv)
        bottom.addWidget(gc, 1)
        lay.addLayout(bottom)
        for wdg in (self.m_nugget, self.m_sill, self.m_range, self.m_angle, self.m_ratio):
            wdg.valueChanged.connect(lambda _v: self._redraw_timer.start())
        self.m_type.currentIndexChanged.connect(lambda _i: self._redraw_timer.start())
        self.v_dir.toggled.connect(lambda _c: self._compute_variogram(fit=False))
        self.v_col.currentIndexChanged.connect(lambda _i: self._invalidate_variogram())
        return w

    # ------------------------------------------------------------------ other pages
    def _page_idw(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox(tr("Inverse distance weighting"))
        f = QFormLayout(g)
        self.i_power = spin(2.0, 0.5, 8.0, 1, 0.5)
        form_row(f, tr("Power p"), self.i_power, tr("Higher = more local (1 = smooth, 2 = usual, 3+ = sharp)"))
        self.i_k = ispin(12, 1, 200)
        form_row(f, tr("Neighbours"), self.i_k)
        self.i_radius = spin(0.0, 0.0, 1e8, 0, 50.0, special=tr("unlimited"))
        form_row(f, tr("Search radius"), self.i_radius)
        self.i_min = ispin(1, 1, 50)
        form_row(f, tr("Minimum points"), self.i_min, tr("Cells with fewer neighbours inside the radius stay empty"))
        self.i_smooth = spin(0.0, 0.0, 1e6, 1, 5.0, special=tr("exact"))
        form_row(f, tr("Smoothing distance s"), self.i_smooth,
                 tr("w = 1/(d² + s²)^(p/2): s > 0 does not honour each noisy sample (≈ station spacing)"))
        self.i_decl = QCheckBox(tr("Average points within each cell first"))
        f.addRow("", self.i_decl)
        lay.addWidget(g)
        gc = QGroupBox(tr("Leave-one-out check"))
        fc = QVBoxLayout(gc)
        cv = QPushButton(theme.icon("mdi6.check-decagram-outline"), tr("Cross-validate"))
        cv.clicked.connect(lambda: self._cross_validate("idw"))
        fc.addWidget(cv)
        self.i_cv = hint(tr("RMSE and bias at 500 points (first checked column)."))
        fc.addWidget(self.i_cv)
        lay.addWidget(gc)
        lay.addStretch(1)
        return w

    def _page_mincurv(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox(tr("Minimum curvature"))
        f = QFormLayout(g)
        self.c_tension = spin(0.25, 0.0, 0.99, 2, 0.05)
        form_row(f, tr("Tension T"), self.c_tension,
                 tr("0 = pure minimum curvature (may overshoot); 0.25–0.35 typical for radiometrics"))
        self.c_iter = ispin(250, 20, 5000)
        form_row(f, tr("Iterations per level"), self.c_iter, tr("Relaxation iterations at the finest level"))
        lay.addWidget(g)
        lay.addWidget(hint(tr("Data are averaged into the grid cells and held fixed; the surface is relaxed on a "
                              "coarse-to-fine pyramid of grids.")))
        lay.addStretch(1)
        return w

    def _page_bidir(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox(tr("Bi-directional line gridding"))
        f = QFormLayout(g)
        self.b_line = QComboBox()
        form_row(f, tr("Line column"), self.b_line, tr("Survey / prospect line identifier"))
        self.b_along = combo(gridding.LINE_INTERP, "linear")
        form_row(f, tr("Along-line interpolation"), self.b_along)
        self.b_across = combo(gridding.LINE_INTERP, "akima")
        form_row(f, tr("Across-line interpolation"), self.b_across,
                 tr("Akima / PCHIP avoid overshoot between lines; cubic spline is smoother but can overshoot"))
        self.b_gap = spin(0.0, 0.0, 1e7, 0, 50.0, special=tr("off"))
        form_row(f, tr("Maximum along-line gap"), self.b_gap, tr("No values are interpolated across larger data "
                                                                 "gaps along a line"))
        lay.addWidget(g)
        self.b_info = hint("")
        lay.addWidget(self.b_info)
        lay.addStretch(1)
        return w

    def _page_rbf(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox(tr("Radial basis functions"))
        f = QFormLayout(g)
        self.r_kernel = combo(gridding.RBF_KERNELS, "thin_plate_spline")
        f.addRow(tr("Kernel"), self.r_kernel)
        self.r_smooth = spin(0.1, 0.0, 100.0, 3, 0.05)
        form_row(f, tr("Smoothing"), self.r_smooth, tr("0 = exact interpolation; larger = smoother (relative to the "
                                                       "data variance)"))
        self.r_nb = ispin(50, 10, 500)
        form_row(f, tr("Neighbours"), self.r_nb, tr("Local RBF: points used for every evaluation"))
        self.r_eps = spin(0.0, 0.0, 1e6, 3, 1.0, special=tr("auto"))
        form_row(f, tr("Shape parameter ε"), self.r_eps, tr("Multiquadric / inverse multiquadric / Gaussian only"))
        self.r_decl = QCheckBox(tr("Average points within each cell first"))
        self.r_decl.setChecked(True)
        f.addRow("", self.r_decl)
        lay.addWidget(g)
        lay.addStretch(1)
        return w

    def _page_none(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(hint(tr("This method has no parameters.")))
        lay.addStretch(1)
        return w

    # ================================================================== state
    def _layer(self) -> Optional[SurveyLayer]:
        l = self.survey.layer()
        return l if isinstance(l, SurveyLayer) else None

    def _survey_changed(self, *_):
        lyr = self._layer()
        if lyr is None:
            self.cols.set_items([])
            return
        ch = lyr.channels()
        self.cols.set_items(lyr.numeric_columns(), [c for c in ch if c != "TC"] or ch)
        df = lyr.frame()
        try:
            line_sp, st = gsurvey.estimate_spacing(df)
            cell = gsurvey.suggest_cell_size(df)
        except Exception:  # noqa: BLE001
            line_sp, st, cell = np.nan, np.nan, 50.0
        self._line_sp = line_sp
        self.spacing.setText(tr("Estimated line spacing {l} · station spacing {s} → suggested cell {c}",
                                l=_fmt(line_sp), s=_fmt(st), c=_fmt(cell)))
        self.cell.setValue(cell)
        self.blank.setValue(float(np.round(line_sp)) if np.isfinite(line_sp) else 0.0)
        self.b_line.clear()
        for c in lyr.gdf.columns:
            if c != lyr.gdf.geometry.name:
                self.b_line.addItem(str(c))
        if "line" in lyr.gdf.columns:
            self.b_line.setCurrentText("line")
        self.b_info.setText(tr("{n} lines; dominant direction detected automatically.",
                               n=lyr.gdf["line"].nunique() if "line" in lyr.gdf else 0))
        self._columns_changed()
        self._update_info()

    def _columns_changed(self):
        cur = self.v_col.currentText()
        self.v_col.blockSignals(True)
        self.v_col.clear()
        self.v_col.addItems(self.cols.checked())
        if cur:
            self.v_col.setCurrentText(cur)
        self.v_col.blockSignals(False)
        # one model per column by default when several columns are gridded (their variances differ)
        (self.k_per_col if len(self.cols.checked()) > 1 else self.k_this).setChecked(True)
        self._invalidate_variogram()

    def _invalidate_variogram(self):
        self._exp = None
        self._dir_exp = None
        self._draw_variogram()

    def _method_changed(self, *_):
        m = self.method.currentData()
        self.pages.setCurrentIndex(self.page_index[m])
        self.method_help.setText(tr(METHOD_HELP.get(m, "")))

    def _grid(self) -> Optional[Grid]:
        lyr = self._layer()
        if lyr is None:
            return None
        x, y = lyr.gdf.geometry.x.to_numpy(), lyr.gdf.geometry.y.to_numpy()
        cell = self.cell.value()
        s = self.win.store
        pg = s.project_grid()
        if pg is not None and s.cell_size and abs(s.cell_size - cell) < 1e-9 * max(cell, 1):
            l, b, r, t = pg.bounds
            if x.min() >= l and x.max() <= r and y.min() >= b and y.max() <= t:
                return pg
        return gridding.grid_for_points(x, y, cell, crs=lyr.crs)

    def _update_info(self, *_):
        g = self._grid()
        if g is not None:
            self.info.setText(tr("Output grid: {w} × {h} cells ({n:,} cells)", w=g.width, h=g.height,
                                 n=g.width * g.height))

    def _xyv(self, col: str):
        lyr = self._layer()
        x, y = lyr.gdf.geometry.x.to_numpy(), lyr.gdf.geometry.y.to_numpy()
        v = pd.to_numeric(lyr.gdf[col], errors="coerce").to_numpy(float)
        return x, y, v

    # ================================================================== variogram workbench
    def variogram(self) -> dict:
        return dict(model=self.m_type.currentData(), nugget=self.m_nugget.value(), sill=self.m_sill.value(),
                    range=self.m_range.value(), angle=self.m_angle.value(), ratio=self.m_ratio.value())

    def _compute_variogram(self, fit: bool = True):
        col = self.v_col.currentText()
        if self._layer() is None or not col:
            return
        from PyQt5.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            x, y, v = self._xyv(col)
            if self.v_decl.isChecked():
                x, y, v = gridding.average_in_cells(x, y, v, self.cell.value())
            maxlag = self.v_maxlag.value() or None
            self._exp = gridding.experimental_variogram(x, y, v, n_lags=self.v_lags.value(), max_dist=maxlag)
            if self.v_dir.isChecked():
                a = self.m_angle.value()
                self._dir_exp = (gridding.experimental_variogram(x, y, v, n_lags=self.v_lags.value(),
                                                                 max_dist=maxlag, direction=a),
                                 gridding.experimental_variogram(x, y, v, n_lags=self.v_lags.value(),
                                                                 max_dist=maxlag, direction=a + 90))
            else:
                self._dir_exp = None
            if fit and len(self._exp[0]) >= 3:
                model = "auto" if self.m_auto_type.isChecked() else self.m_type.currentData()
                vg = gridding.fit_variogram(*self._exp, model=model)
                for wdg in (self.m_type, self.m_nugget, self.m_sill, self.m_range):
                    wdg.blockSignals(True)
                self.m_type.setCurrentIndex(self.m_type.findData(vg["model"]))
                self.m_nugget.setValue(vg["nugget"])
                self.m_sill.setValue(vg["sill"])
                self.m_range.setValue(vg["range"])
                for wdg in (self.m_type, self.m_nugget, self.m_sill, self.m_range):
                    wdg.blockSignals(False)
            n = len(v)
            var = float(np.nanvar(v))
            self.v_info.setText(tr("{col}: {n:,} values{d}, variance {var:.4g}. Nugget / sill = {ns:.0%} "
                                   "(share of noise and micro-scale variation).", col=col, n=n,
                                   d=tr(" (cell averages)") if self.v_decl.isChecked() else "", var=var,
                                   ns=self.m_nugget.value() / max(self.m_sill.value(), 1e-12)))
        finally:
            QApplication.restoreOverrideCursor()
        self._draw_variogram()

    def _draw_variogram(self):
        fig = self.v_plot.fig
        fig.clear()
        ax = fig.add_subplot(111)
        vg = self.variogram()
        f = gridding._MODELS[vg["model"]]
        hmax = None
        if self._exp is not None and len(self._exp[0]):
            lags, gam, cnt = self._exp
            sizes = 12 + 60 * cnt / cnt.max()
            ax.scatter(lags, gam, s=sizes, color=theme.ACCENT, zorder=3, label=tr("experimental (omnidirectional)"))
            hmax = lags.max() * 1.08
        if self._dir_exp is not None:
            for (lg, gm, _c), mk, lab in zip(self._dir_exp, ("^", "v"),
                                             (tr("major axis {a:.0f}°", a=vg["angle"]),
                                              tr("minor axis {a:.0f}°", a=(vg["angle"] + 90) % 180))):
                if len(lg):
                    ax.plot(lg, gm, mk, color=theme.SERIES[1 if mk == "^" else 2], ms=6, label=lab)
        if hmax is None:
            hmax = vg["range"] * 1.5
        h = np.linspace(0, hmax, 300)
        ax.plot(h, f(h, vg["nugget"], vg["sill"], vg["range"]), color=theme.WARN, lw=2,
                label=tr("{m} model", m=vg["model"]))
        if vg["ratio"] < 0.999:
            ax.plot(h, f(h, vg["nugget"], vg["sill"], vg["range"] * vg["ratio"]), color=theme.WARN, lw=1, ls="--",
                    label=tr("model, minor axis"))
        ax.axhline(vg["sill"], color=theme.MUTED, ls=":", lw=1)
        ax.axhline(vg["nugget"], color=theme.MUTED, ls=":", lw=1)
        ax.axvline(vg["range"], color=theme.MUTED, ls="--", lw=0.8)
        ax.set_xlim(0, hmax)
        ax.set_ylim(0, None)
        ax.set_xlabel(tr("lag distance h (m)"))
        ax.set_ylabel("γ(h)")
        ax.set_title(tr("nugget {n:.4g} · sill {s:.4g} · range {r:,.0f} m", n=vg["nugget"], s=vg["sill"],
                        r=vg["range"]), fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        self.v_plot.draw_idle()

    def _cross_validate(self, method: str):
        cols = self.cols.checked()
        if self._layer() is None or not cols:
            return
        col = self.v_col.currentText() if method == "kriging" and self.v_col.currentText() else cols[0]
        x, y, v = self._xyv(col)
        from PyQt5.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if method == "kriging":
                r = gridding.cross_validate(x, y, v, "kriging", cell=self.cell.value() if self.v_decl.isChecked()
                                            else None, variogram=self.variogram(), k=self.k_n.value())
                self.k_cv.setText(tr("{col}: RMSE {rmse:.4g} · bias {me:.3g} · r {r:.3f} · MSSE {msse:.2f} "
                                     "(n = {n}) — MSSE > 1: increase nugget / sill; < 1: decrease", col=col,
                                     rmse=r["rmse"], me=r["mean_error"], r=r["r"], msse=r["msse"], n=r["n"]))
            else:
                r = gridding.cross_validate(x, y, v, "idw", cell=self.cell.value() if self.i_decl.isChecked()
                                            else None, decluster=self.i_decl.isChecked(), power=self.i_power.value(),
                                            k=self.i_k.value(), smoothing=self.i_smooth.value())
                self.i_cv.setText(tr("{col}: RMSE {rmse:.4g} · bias {me:.3g} · r {r:.3f} (n = {n})", col=col,
                                     rmse=r["rmse"], me=r["mean_error"], r=r["r"], n=r["n"]))
        except Exception as exc:  # noqa: BLE001
            (self.k_cv if method == "kriging" else self.i_cv).setText(str(exc))
        finally:
            QApplication.restoreOverrideCursor()

    # ================================================================== run
    def params(self) -> dict:
        m = self.method.currentData()
        if m == "kriging":
            p = dict(k=self.k_n.value(), quadrant=self.k_quad.isChecked(), decluster=self.v_decl.isChecked(),
                     n_lags=self.v_lags.value(), max_lag=self.v_maxlag.value() or None)
            if self.k_per_col.isChecked():
                p["model"] = "auto" if self.m_auto_type.isChecked() else self.m_type.currentData()
            else:
                p["variogram"] = self.variogram()
            return p
        if m == "idw":
            return dict(power=self.i_power.value(), k=self.i_k.value(), radius=self.i_radius.value() or None,
                        min_points=self.i_min.value(), smoothing=self.i_smooth.value(),
                        decluster=self.i_decl.isChecked())
        if m == "mincurv":
            return dict(tension=self.c_tension.value(), iterations=self.c_iter.value())
        if m == "bidir":
            lyr = self._layer()
            return dict(lines=lyr.gdf[self.b_line.currentText()].astype(str).to_numpy(),
                        along=self.b_along.currentData(), across=self.b_across.currentData(),
                        max_gap=self.b_gap.value() or None)
        if m == "rbf":
            return dict(kernel=self.r_kernel.currentData(), smoothing=self.r_smooth.value(),
                        neighbors=self.r_nb.value(), epsilon=self.r_eps.value() or None,
                        decluster=self.r_decl.isChecked())
        return {}

    def validate(self) -> Optional[str]:
        if self._layer() is None:
            return tr("Choose a survey layer.")
        if not self.cols.checked():
            return tr("Choose at least one column.")
        g = self._grid()
        if g.width * g.height > 40_000_000:
            return tr("The grid would have {n:,} cells — use a larger cell size.", n=g.width * g.height)
        if self.method.currentData() == "kriging" and self.k_this.isChecked() and self._exp is None:
            from PyQt5.QtWidgets import QMessageBox
            r = QMessageBox.question(self, tr("Kriging"), tr("The semivariogram model has not been fitted to the "
                                                             "data. Fit it automatically now?"))
            if r == QMessageBox.Yes:
                self._compute_variogram(fit=True)
        if self.method.currentData() == "kriging" and self.m_sill.value() <= self.m_nugget.value():
            return tr("The sill must be larger than the nugget.")
        return None

    def accept(self):
        import os
        win = self.win
        lyr = self._layer()
        cols = self.cols.checked()
        grid = self._grid()
        method = self.method.currentData()
        kw = self.params()
        blank = self.blank.value() or None
        want_std = method == "kriging" and self.k_std.isChecked()
        x, y = lyr.gdf.geometry.x.to_numpy(), lyr.gdf.geometry.y.to_numpy()
        vals = {c: pd.to_numeric(lyr.gdf[c], errors="coerce").to_numpy(float) for c in cols}
        clip = self.clip.layer()
        clip_gdf = clip.gdf if clip is not None else None
        _run_id, folder = win.new_run("grid")
        settings = dict(method=method, cell=grid.res[0], blanking=blank or 0,
                        **{k: v for k, v in kw.items() if k != "lines"})

        def job(progress):
            inside = None
            if clip_gdf is not None:
                from rasterio.features import rasterize
                g = clip_gdf.to_crs(grid.crs) if (clip_gdf.crs is not None and grid.crs is not None
                                                 and clip_gdf.crs != grid.crs) else clip_gdf
                inside = rasterize(((geom, 1) for geom in g.geometry if geom is not None and not geom.is_empty),
                                   out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8") > 0
            out = []
            for i, c in enumerate(cols):
                def sub(p, m="", i=i, c=c):
                    progress(int(100 * (i + p / 100) / len(cols)), f"{c} {m}")
                z = gridding.interpolate(x, y, vals[c], grid, method, blank=blank, progress=sub, **kw)
                if inside is not None:
                    z = np.ma.array(z, mask=np.ma.getmaskarray(z) | ~inside)
                vg = dict(gridding.kriging.last_variogram) if method == "kriging" else None
                out.append((c, z, vg))
                if want_std:
                    _z, sd = gridding.kriging(x, y, vals[c], grid, variogram=vg, k=kw["k"], quadrant=kw["quadrant"],
                                              decluster=kw["decluster"], return_std=True)
                    sd = np.ma.array(np.ma.masked_invalid(sd), mask=np.ma.getmaskarray(z))
                    out.append((f"{c}_kstd", sd, None))
            return out

        def done(res):
            rows = []
            for c, z, vg in res:
                if vg:
                    rows.append(dict(column=c, **{k: v for k, v in vg.items() if k != "sse"}))
                    log.info(tr("Semivariogram {col}: {m}, nugget {n:.4g}, sill {s:.4g}, range {r:.0f} m", col=c,
                                m=vg["model"], n=vg["nugget"], s=vg["sill"], r=vg["range"]))
                cmap = "terrain" if c in ("z", "dem", "elev") else ("magma" if c.endswith("_kstd") else "turbo")
                win.add_result_raster(c, z, grid, folder=folder, cmap=cmap,
                                      description=tr("{col} gridded by {m} (cell {cell}, blanking {b})", col=c,
                                                     m=gridding.METHODS[method], cell=_fmt(grid.res[0]),
                                                     b=_fmt(blank or 0)))
                v = np.ma.compressed(z)
                if v.size:
                    log.info(tr("Grid {col}: {n:,} cells, min {a:.4g}, median {m:.4g}, max {b:.4g}", col=c, n=v.size,
                                a=v.min(), m=float(np.median(v)), b=v.max()))
            if folder:
                import json
                with open(os.path.join(folder, "grid_settings.json"), "w", encoding="utf-8") as fh:
                    json.dump(settings, fh, indent=2, default=str)
                if rows:
                    pd.DataFrame(rows).to_csv(os.path.join(folder, "variograms.csv"), index=False)
                if method == "kriging" and self._exp is not None:
                    self.v_plot.fig.savefig(os.path.join(folder, "semivariogram.png"), dpi=150)
        win.run_task(job, done, tr("Gridding"))
        super().accept()
