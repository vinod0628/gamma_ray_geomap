"""Process menu dialogs: ratio / formula calculator, contrast enhancement, gridding, contours, ternary map.

Every dialog is constructed as ``Cls(win)`` (``win`` = the main window) and shown modally. Heavy work runs in a
worker thread through ``win.run_task``; results are added with the main-window API (``add_result_raster``,
``add_result_vector``, ``add_rgb``, ``survey_updated``, ``show_report``).
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                             QLineEdit, QListWidget, QPushButton, QRadioButton, QStackedWidget, QVBoxLayout, QWidget)

from core import project
from core.layers import RasterLayer, SurveyLayer
from gamma import enhance, formula, gridding, maps
from gamma import survey as gsurvey
from gui import theme
from gui.widgets import (BaseDialog, CheckList, ColumnCombo, LayerCombo, MplWidget, combo, form_row, hint, ispin,
                         spin)
from i18n import tr
from utils.raster_tools import Grid, align_to_grid

log = logging.getLogger("gamma")


# ============================================================================================ helpers
def _text_columns(frame: pd.DataFrame) -> List[str]:
    """Non-numeric (label) columns, e.g. a geological unit sampled from a polygon map."""
    skip = {"geometry", "line"}
    return [c for c in frame.columns if c not in skip and not pd.api.types.is_numeric_dtype(frame[c])]


def _aligned(layer: RasterLayer, grid: Grid, method: str = "bilinear") -> np.ma.MaskedArray:
    """Raster cells on ``grid`` (no resampling when it is already on it)."""
    if layer.grid.same_as(grid):
        return np.ma.masked_invalid(np.ma.filled(layer.data.astype(float), np.nan))
    return align_to_grid(layer.data, layer.grid, grid, method)


def _fmt(v) -> str:
    try:
        return f"{float(v):.5g}"
    except (TypeError, ValueError):
        return str(v)


def _stats_text(a) -> str:
    v = np.asarray(np.ma.filled(np.ma.asarray(a, float), np.nan), float).ravel()
    ok = v[np.isfinite(v)]
    if ok.size == 0:
        return tr("no valid values")
    return tr("{n} values · min {mn} · median {md} · max {mx} · {miss} missing", n=f"{ok.size:,}", mn=_fmt(ok.min()),
              md=_fmt(np.median(ok)), mx=_fmt(ok.max()), miss=f"{v.size - ok.size:,}")


class SourcePicker(QWidget):
    """Survey column or raster layer as the input of a tool."""

    def __init__(self, win, allow_raster: bool = True, parent=None):
        super().__init__(parent)
        self.win = win
        lay = QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.kind = QComboBox()
        self.kind.addItem(tr("Survey column"), "survey")
        if allow_raster:
            self.kind.addItem(tr("Raster layer"), "raster")
        lay.addRow(tr("Input"), self.kind)
        self.survey = LayerCombo(win.store, "survey")
        self.column = ColumnCombo()
        self.raster = LayerCombo(win.store, "raster")
        self._lab_s = QLabel(tr("Survey"))
        self._lab_c = QLabel(tr("Column"))
        self._lab_r = QLabel(tr("Raster"))
        lay.addRow(self._lab_s, self.survey)
        lay.addRow(self._lab_c, self.column)
        lay.addRow(self._lab_r, self.raster)
        self.survey.currentIndexChanged.connect(self._survey_changed)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        if not win.store.surveys() and allow_raster and win.store.rasters():
            self.kind.setCurrentIndex(1)
        self._survey_changed()
        self._kind_changed()

    def _survey_changed(self):
        lyr = self.survey.layer()
        cur = self.column.column()
        if cur is None and isinstance(lyr, SurveyLayer):
            ch = lyr.channels()
            cur = "K" if "K" in ch else (ch[0] if ch else None)
        self.column.set_frame(lyr.gdf if lyr is not None else None, cur)

    def _kind_changed(self):
        s = self.is_survey()
        for w in (self.survey, self.column, self._lab_s, self._lab_c):
            w.setVisible(s)
        for w in (self.raster, self._lab_r):
            w.setVisible(not s)

    def is_survey(self) -> bool:
        return self.kind.currentData() == "survey"

    def name(self) -> str:
        if self.is_survey():
            return self.column.column() or ""
        lyr = self.raster.layer()
        return lyr.name if lyr is not None else ""

    def values(self):
        """1-D array (survey) or masked 2-D array (raster); None if nothing is chosen."""
        if self.is_survey():
            lyr, col = self.survey.layer(), self.column.column()
            if lyr is None or col is None:
                return None
            return pd.to_numeric(lyr.gdf[col], errors="coerce").to_numpy(float)
        lyr = self.raster.layer()
        if lyr is None:
            return None
        return np.ma.masked_invalid(np.ma.filled(lyr.data.astype(float), np.nan))


def _hist_ax(ax, values, title: str, color=None):
    v = np.asarray(np.ma.filled(np.ma.asarray(values, float), np.nan), float).ravel()
    v = v[np.isfinite(v)]
    if v.size > 300_000:
        v = v[np.random.default_rng(0).choice(v.size, 300_000, replace=False)]
    if v.size:
        lo, hi = np.percentile(v, [0.1, 99.9])
        ax.hist(v[(v >= lo) & (v <= hi)], bins=80, color=color or theme.SERIES[0], alpha=0.75)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(tr("Count"))
    return v


# ============================================================================================ formula
class FormulaDialog(BaseDialog):
    """Ratio / formula calculator for survey columns or raster layers."""

    def __init__(self, win):
        super().__init__(tr("Ratio / formula calculator"),
                         tr("Compute a new survey column or raster from a formula, e.g. U/Th, U/K, (Th+U)/K, "
                            "K*U/Th (F-parameter), log10(U/Th), Kd(K, Th). Names with special characters are "
                            "written in backticks: `K_%`."), win, ok_text=tr("Compute"))
        self.win = win
        self._name_edited = False
        top = QFormLayout()
        self.target = QComboBox()
        self.target.addItem(tr("Survey columns → new column"), "survey")
        self.target.addItem(tr("Raster layers → new raster"), "raster")
        top.addRow(tr("Target"), self.target)
        self.survey = LayerCombo(win.store, "survey")
        self._lab_survey = QLabel(tr("Survey"))
        top.addRow(self._lab_survey, self.survey)
        self.preset = QComboBox()
        self.preset.addItem(tr("— presets —"), None)
        for label, expr, desc in formula.PRESETS:
            self.preset.addItem(label, (expr, desc))
        top.addRow(tr("Preset"), self.preset)
        self.expr = QLineEdit()
        self.expr.setPlaceholderText("U/Th")
        top.addRow(tr("Formula"), self.expr)
        self.desc = hint("")
        top.addRow("", self.desc)
        self.min_den = spin(0.0, 0.0, 1e6, 3, 0.05, special=tr("off"))
        form_row(top, tr("Minimum denominator"), self.min_den,
                 tr("Divisions by |denominator| ≤ this value give NoData — ratios of low-count channels are "
                    "unstable (e.g. 0.1 % for K, 1 ppm for eTh)."))
        self.out = QLineEdit()
        top.addRow(tr("Output name"), self.out)
        self.body.addLayout(top)

        row = QHBoxLayout()
        vbox = QVBoxLayout()
        vbox.addWidget(QLabel(tr("Variables (double-click to insert)")))
        self.vars = QListWidget()
        self.vars.setMaximumHeight(140)
        vbox.addWidget(self.vars)
        row.addLayout(vbox, 1)
        fbox = QVBoxLayout()
        fbox.addWidget(QLabel(tr("Functions")))
        self.funcs = QListWidget()
        self.funcs.setMaximumHeight(140)
        for f in sorted(formula.FUNCTIONS):
            self.funcs.addItem(f)
        fbox.addWidget(self.funcs)
        row.addLayout(fbox, 1)
        self.body.addLayout(row)

        # Grant (1998) noise-limited ratio
        self.grant = QGroupBox(tr("Noise-limited ratio along lines (Grant 1998) — instead of the formula"))
        self.grant.setCheckable(True)
        self.grant.setChecked(False)
        g = QFormLayout(self.grant)
        self.g_num = ColumnCombo()
        self.g_den = ColumnCombo()
        self.g_tn = spin(10.0, 0.0, 1e9, 3, 1.0)
        self.g_td = spin(10.0, 0.0, 1e9, 3, 1.0)
        self.g_w = ispin(25, 0, 500, tr(" points"))
        g.addRow(tr("Numerator"), self.g_num)
        g.addRow(tr("Denominator"), self.g_den)
        form_row(g, tr("Numerator threshold (Σ)"), self.g_tn,
                 tr("Adjacent samples on the line are summed until both sums reach their thresholds."))
        g.addRow(tr("Denominator threshold (Σ)"), self.g_td)
        g.addRow(tr("Maximum half-window"), self.g_w)
        self.body.addWidget(self.grant)

        self.preview = QLabel("")
        self.preview.setWordWrap(True)
        self.body.addWidget(self.preview)

        self.target.currentIndexChanged.connect(self._target_changed)
        self.survey.currentIndexChanged.connect(self._fill_vars)
        self.preset.currentIndexChanged.connect(self._preset)
        self.vars.itemDoubleClicked.connect(lambda it: self._insert(it.text()))
        self.funcs.itemDoubleClicked.connect(lambda it: self._insert(it.text() + "("))
        self.out.textEdited.connect(lambda _t: setattr(self, "_name_edited", True))
        self.expr.textChanged.connect(self._schedule)
        self.min_den.valueChanged.connect(self._schedule)
        self.grant.toggled.connect(self._schedule)
        for w in (self.g_num, self.g_den):
            w.currentIndexChanged.connect(self._schedule)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(300)
        self._timer.timeout.connect(self._update_preview)
        if not win.store.surveys() and win.store.rasters():
            self.target.setCurrentIndex(1)
        self._target_changed()
        self.resize(720, 640)

    # ------------------------------------------------------------------ ui
    def is_survey(self) -> bool:
        return self.target.currentData() == "survey"

    def _target_changed(self):
        s = self.is_survey()
        self.survey.setVisible(s)
        self._lab_survey.setVisible(s)
        self.grant.setVisible(s)
        if not s:
            self.grant.setChecked(False)
        self._fill_vars()

    def _names(self) -> List[str]:
        if self.is_survey():
            lyr = self.survey.layer()
            return lyr.numeric_columns() if isinstance(lyr, SurveyLayer) else []
        return [l.name for l in self.win.store.rasters()]

    def _fill_vars(self):
        self.vars.clear()
        names = self._names()
        for n in names:
            self.vars.addItem(n)
        lyr = self.survey.layer()
        if isinstance(lyr, SurveyLayer):
            for cb, d in ((self.g_num, "U"), (self.g_den, "Th")):
                cb.set_frame(lyr.gdf, d if d in lyr.gdf.columns else None)
        self._schedule()

    def _insert(self, name: str):
        if not name.endswith("(") and not name.isidentifier():
            name = f"`{name}`"
        self.expr.insert(name)
        self.expr.setFocus()

    def _preset(self):
        d = self.preset.currentData()
        if not d:
            return
        expr, desc = d
        self.expr.setText(expr)
        self.desc.setText(desc)
        self._name_edited = False
        self._schedule()

    def _schedule(self, *_):
        if not self._name_edited:
            if self.grant.isChecked():
                n, d = self.g_num.column(), self.g_den.column()
                base = f"{n}_{d}_nl" if n and d else "ratio_nl"
            else:
                base = self.expr.text().strip()
            existing = set(self._names()) if self.is_survey() else {l.name for l in self.win.store.layers}
            self.out.setText(formula.safe_column_name(base, existing) if base else "")
        self._timer.start()

    # ------------------------------------------------------------------ evaluation
    def _survey_eval(self, lyr: SurveyLayer) -> np.ndarray:
        frame = lyr.frame()
        if self.grant.isChecked():
            return enhance.noise_limited_ratio(frame, self.g_num.column(), self.g_den.column(), self.g_tn.value(),
                                               self.g_td.value(), self.g_w.value())
        return formula.evaluate(self.expr.text(), frame, self.min_den.value())

    def _raster_inputs(self, expr: str):
        names = formula.variables(expr)
        layers = {l.name: l for l in self.win.store.rasters()}
        missing = [n for n in names if n not in layers]
        if missing:
            raise formula.FormulaError(tr("Unknown raster(s): {names}", names=", ".join(missing)))
        if not names:
            raise formula.FormulaError(tr("The formula uses no raster layer."))
        return [layers[n] for n in names]

    def _update_preview(self):
        try:
            if self.is_survey():
                lyr = self.survey.layer()
                if not isinstance(lyr, SurveyLayer):
                    self.preview.setText(tr("No survey layer."))
                    return
                if not self.grant.isChecked() and not self.expr.text().strip():
                    self.preview.setText("")
                    return
                v = self._survey_eval(lyr)
            else:
                if not self.expr.text().strip():
                    self.preview.setText("")
                    return
                layers = self._raster_inputs(self.expr.text())
                g = layers[0].grid
                step = max(1, int(np.ceil(max(g.width, g.height) / 400)))   # quick preview on a decimated grid
                data = {l.name: _aligned(l, g)[::step, ::step] for l in layers}
                v = formula.evaluate(self.expr.text(), data, self.min_den.value())
            self.preview.setStyleSheet(f"color:{theme.TEXT}")
            self.preview.setText(tr("Preview: ") + _stats_text(v))
        except Exception as exc:  # noqa: BLE001
            self.preview.setStyleSheet(f"color:{theme.BAD}")
            self.preview.setText(str(exc))

    def validate(self) -> Optional[str]:
        if not self.out.text().strip():
            return tr("Enter an output name.")
        if self.is_survey():
            if not isinstance(self.survey.layer(), SurveyLayer):
                return tr("Choose a survey layer.")
            if self.grant.isChecked():
                if not self.g_num.column() or not self.g_den.column():
                    return tr("Choose the numerator and denominator columns.")
                return None
        if not self.expr.text().strip():
            return tr("Enter a formula.")
        try:
            formula.variables(self.expr.text())
            if not self.is_survey():
                self._raster_inputs(self.expr.text())
        except formula.FormulaError as exc:
            return str(exc)
        return None

    def accept(self):
        win, name = self.win, self.out.text().strip()
        expr = self.expr.text().strip()
        if self.is_survey():
            lyr = self.survey.layer()
            frame = lyr.frame()
            grant = self.grant.isChecked()
            gp = (self.g_num.column(), self.g_den.column(), self.g_tn.value(), self.g_td.value(), self.g_w.value())
            mind = self.min_den.value()

            def job(progress):
                progress(10, name)
                if grant:
                    return enhance.noise_limited_ratio(frame, *gp)
                return formula.evaluate(expr, frame, mind)

            def done(values):
                df = lyr.frame()
                df[name] = values
                lyr.update_columns(df)
                lyr.set_graduated(name)
                what = (tr("noise-limited ratio {n}/{d}", n=gp[0], d=gp[1]) if grant else expr)
                win.survey_updated(lyr, tr("{layer}: new column {col} = {expr} ({stats})", layer=lyr.name, col=name,
                                           expr=what, stats=_stats_text(values)))
            win.run_task(job, done, tr("Formula"))
        else:
            layers = self._raster_inputs(expr)
            grid = layers[0].grid
            data = {l.name: _aligned(l, grid) for l in layers}
            mind = self.min_den.value()

            def job(progress):
                progress(10, name)
                return np.ma.masked_invalid(formula.evaluate(expr, data, mind))

            def done(values):
                win.add_result_raster(name, values, grid, cmap="viridis",
                                      description=tr("Formula: {expr}", expr=expr))
            win.run_task(job, done, tr("Formula"))
        super().accept()


# ============================================================================================ enhancement
class EnhanceDialog(BaseDialog):
    """Contrast enhancement with a transfer-function preview (IAEA-TECDOC-1363 Fig. 7.7 style)."""

    # parameter rows shown per method
    ROWS = {"linear": ("lo", "hi"), "piecewise": ("bin", "bout"), "log": ("offset",), "boxcox": (),
            "normal": (), "equalize": (), "sigmoid": ("gain", "centre"), "zscore": (), "robust_z": (),
            "contrast": ("background", "radius"), "local_z": ("radius",), "residual": ("radius",),
            "thnorm": ("background", "radius", "th")}

    def __init__(self, win):
        super().__init__(tr("Contrast enhancement"),
                         tr("Enlarge the contrast between lithologies with similar radioelement contents. Global "
                            "transfer functions (linear, piecewise, histogram equalisation, normal score, sigmoid) "
                            "redistribute the value range; local and Th-normalised transforms remove background / "
                            "environmental variation. The F-ratio shows how well a geological-unit column is "
                            "separated before and after."), win, ok_text=tr("Create"))
        self.win = win
        self._out_edited = False
        cols = QHBoxLayout()
        left = QVBoxLayout()
        self.src = SourcePicker(win)
        left.addWidget(self.src)
        f = QFormLayout()
        self.method = combo(enhance.METHODS, "sigmoid")
        f.addRow(tr("Method"), self.method)
        self._rows: Dict[str, tuple] = {}

        def add(key, label, w, tip=""):
            lab = QLabel(label)
            if tip:
                lab.setToolTip(tip)
                w.setToolTip(tip)
            f.addRow(lab, w)
            self._rows[key] = (lab, w)
            return w
        self.lo = add("lo", tr("Lower cut-off (%)"), spin(2.5, 0, 50, 2, 0.5))
        self.hi = add("hi", tr("Upper cut-off (%)"), spin(97.5, 50, 100, 2, 0.5))
        self.bin = add("bin", tr("Input break points"), QLineEdit(),
                       tr("Comma-separated input values, e.g. 0, 5 (Fig. 7.7c: the 0–5 ppm eTh range)"))
        self.bout = add("bout", tr("Output break points"), QLineEdit("0, 1"),
                        tr("Output values (0 … 1 = display range 0 … 255) for each input break point"))
        self.offset = add("offset", tr("Offset c (log10(x + c))"), QLineEdit(), tr("Empty = automatic"))
        self.gain = add("gain", tr("Gain"), spin(1.5, 0.05, 20, 2, 0.1),
                        tr("Slope of the S curve at the centre (in robust standard deviations)"))
        self.centre = add("centre", tr("Centre"), QLineEdit(), tr("Empty = median"))
        self.background = add("background", tr("Background / ratio"), combo({"local": "Local (moving window)",
                                                                             "global": "Global"}, "local"))
        self.radius = add("radius", tr("Window radius"), spin(1000.0, 1, 1e6, 0, 100, " m"),
                          tr("Neighbourhood radius in map units (points: all samples within the radius; rasters: "
                             "moving window)"))
        self.th = add("th", tr("Thorium (eTh)"), QComboBox())
        self.unit = QComboBox()
        form_row(f, tr("Unit field (separability)"), self.unit,
                 tr("Optional text column with the geological unit of each point (e.g. sampled from the geological "
                    "map with Process ▸ DEM derivatives / sample to points)."))
        self.out = QLineEdit()
        f.addRow(tr("Output name"), self.out)
        left.addLayout(f)
        self.sep = QLabel("")
        self.sep.setWordWrap(True)
        left.addWidget(self.sep)
        self.info = hint("")
        left.addWidget(self.info)
        btn = QPushButton(tr("Update preview"))
        btn.clicked.connect(self.update_preview)
        left.addWidget(btn)
        left.addStretch(1)
        cols.addLayout(left, 2)
        self.canvas = MplWidget(6, 4.5)
        self.canvas.setMinimumWidth(520)
        self.canvas.setMinimumHeight(420)
        cols.addWidget(self.canvas, 3)
        self.body.addLayout(cols, 1)

        self.method.currentIndexChanged.connect(self._method_changed)
        for sig in (self.src.kind.currentIndexChanged, self.src.survey.currentIndexChanged,
                    self.src.column.currentIndexChanged, self.src.raster.currentIndexChanged):
            sig.connect(self._source_changed)
        self.out.textEdited.connect(lambda _t: setattr(self, "_out_edited", True))
        for w in (self.lo, self.hi, self.gain):
            w.valueChanged.connect(self._auto_preview)
        for w in (self.bin, self.bout, self.offset, self.centre):
            w.editingFinished.connect(self._auto_preview)
        self.unit.currentIndexChanged.connect(self._auto_preview)
        self._source_changed()
        self._method_changed()
        self.resize(1100, 680)

    # ------------------------------------------------------------------ ui state
    def _method_changed(self):
        m = self.method.currentData()
        show = set(self.ROWS.get(m, ()))
        for key, (lab, w) in self._rows.items():
            lab.setVisible(key in show)
            w.setVisible(key in show)
        self.info.setText(tr("Local transform: press 'Update preview' (neighbourhood statistics take a moment).")
                          if m in enhance.LOCAL else "")
        self._default_name()
        self._auto_preview()

    def _source_changed(self):
        th_cur = self.th.currentText()
        self.th.clear()
        self.unit.clear()
        self.unit.addItem(tr("— none —"), None)
        if self.src.is_survey():
            lyr = self.src.survey.layer()
            if isinstance(lyr, SurveyLayer):
                for c in lyr.numeric_columns():
                    self.th.addItem(c, c)
                for c in _text_columns(lyr.gdf):
                    self.unit.addItem(c, c)
                i = self.unit.findData("unit")
                if i >= 0:
                    self.unit.setCurrentIndex(i)
        else:
            for l in self.win.store.rasters():
                self.th.addItem(l.name, l.id)
        i = self.th.findText(th_cur) if th_cur else -1
        if i < 0:
            i = next((k for k in range(self.th.count()) if self.th.itemText(k).lower() in ("th", "eth")), -1)
        if i < 0:
            i = next((k for k in range(self.th.count()) if self.th.itemText(k).lower().startswith("th")), 0)
        if self.th.count():
            self.th.setCurrentIndex(max(i, 0))
        self._default_name()
        self._auto_preview()

    def _default_name(self):
        if self._out_edited:
            return
        n = self.src.name()
        m = self.method.currentData()
        self.out.setText(f"{n}_{m}" if n else m)

    def _auto_preview(self, *_):
        if self.method.currentData() in enhance.GLOBAL:
            self.update_preview()

    # ------------------------------------------------------------------ parameters
    @staticmethod
    def _floats(text: str) -> List[float]:
        return [float(t) for t in text.replace(";", ",").split(",") if t.strip()]

    def params(self) -> dict:
        m = self.method.currentData()
        p = dict(lo_pct=self.lo.value(), hi_pct=self.hi.value(), gain=self.gain.value(),
                 background=self.background.currentData(), radius=self.radius.value())
        if self.offset.text().strip():
            p["offset"] = float(self.offset.text())
        if self.centre.text().strip():
            p["centre"] = float(self.centre.text())
        if m == "piecewise":
            bi, bo = self._floats(self.bin.text()), self._floats(self.bout.text())
            if bi:
                if len(bo) != len(bi):
                    bo = list(np.linspace(0, 1, len(bi)))
                p["breaks_in"], p["breaks_out"] = bi, bo
        return p

    def _th_values(self, grid: Optional[Grid] = None):
        if self.src.is_survey():
            lyr, c = self.src.survey.layer(), self.th.currentData()
            return None if lyr is None or c is None else pd.to_numeric(lyr.gdf[c], errors="coerce").to_numpy(float)
        lid = self.th.currentData()
        lyr = self.win.store.by_id(lid) if lid is not None else None
        return None if lyr is None else _aligned(lyr, grid)

    def _inputs(self):
        """(values, kwargs for enhance.apply, unit labels or None) of the current source."""
        m = self.method.currentData()
        kw = self.params()
        values = self.src.values()
        units = None
        if values is None:
            return None, kw, None
        if self.src.is_survey():
            lyr = self.src.survey.layer()
            kw["xy"] = lyr.gdf[["x", "y"]].to_numpy(float) if {"x", "y"} <= set(lyr.gdf.columns) else \
                np.column_stack([lyr.gdf.geometry.x, lyr.gdf.geometry.y])
            uc = self.unit.currentData()
            if uc:
                units = lyr.gdf[uc].to_numpy(dtype=object)
            if m == "thnorm":
                kw["th"] = self._th_values()
        else:
            lyr = self.src.raster.layer()
            kw["cell"] = float(lyr.grid.res[0])
            if m == "thnorm":
                kw["th"] = self._th_values(lyr.grid)
        return values, kw, units

    # ------------------------------------------------------------------ preview
    def update_preview(self):
        m = self.method.currentData()
        fig = self.canvas.fig
        fig.clear()
        try:
            values, kw, units = self._inputs()
            if values is None:
                self.canvas.draw_idle()
                return
            vin = np.asarray(np.ma.filled(np.ma.asarray(values, float), np.nan)).ravel()
            if m in enhance.GLOBAL:
                ax = fig.add_subplot(111)
                v = _hist_ax(ax, values, tr("{name}: histogram and transfer function", name=self.src.name()))
                x, y = enhance.transfer_curve(values, m, **kw)
                ax2 = ax.twinx()
                ax2.plot(x, y * 255, color=theme.SERIES[1], lw=2, label=enhance.METHODS[m])
                ax2.set_ylim(-5, 260)
                ax2.set_ylabel(tr("Display level (0–255)"))
                ax2.grid(False)
                ax2.spines["right"].set_visible(True)
                if v.size:
                    lo, hi = np.percentile(v, [0.1, 99.9])
                    ax.set_xlim(lo, hi)
                ax.set_xlabel(self.src.name())
                ax2.legend(loc="lower right", fontsize=8)
                out = enhance.apply(values, m, **kw)
            else:
                v = np.asarray(np.ma.filled(np.ma.asarray(values, float), np.nan))
                if self.src.is_survey() and v.size > 20000:
                    # neighbourhood transforms on points: preview on a subsample of lines' points
                    sel = np.random.default_rng(0).choice(v.size, 20000, replace=False)
                    sel.sort()
                    kw2 = dict(kw)
                    kw2["xy"] = kw["xy"][sel]
                    if kw.get("th") is not None:
                        kw2["th"] = np.asarray(kw["th"])[sel]
                    out = enhance.apply(v[sel], m, **kw2)
                    v = v[sel]
                    vin = v
                    units = units[sel] if units is not None else None
                    self.info.setText(tr("Preview on 20,000 random points (the result uses all points)."))
                else:
                    out = enhance.apply(values, m, **kw)
                ax1 = fig.add_subplot(121)
                _hist_ax(ax1, v, tr("Input: {name}", name=self.src.name()))
                ax2 = fig.add_subplot(122)
                _hist_ax(ax2, out, tr("Output: {method}", method=enhance.METHODS[m]), theme.SERIES[1])
            if units is not None and len(units) == vin.size:
                f0 = enhance.separability(vin, units)
                oo = np.asarray(np.ma.filled(np.ma.asarray(out, float), np.nan)).ravel()
                f1 = enhance.separability(oo, units) if oo.size == len(units) else np.nan
                self.sep.setText(tr("Separability of units (one-way ANOVA F-ratio): before {a} → after {b}",
                                    a=_fmt(f0), b=_fmt(f1)))
            else:
                self.sep.setText("")
            if m == "boxcox" and enhance.transform.last_lambda is not None:
                self.info.setText(tr("Box–Cox λ = {lam}", lam=_fmt(enhance.transform.last_lambda)))
        except Exception as exc:  # noqa: BLE001
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", wrap=True, color=theme.BAD,
                    transform=ax.transAxes)
            ax.set_axis_off()
        fig.tight_layout()
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ run
    def validate(self) -> Optional[str]:
        if self.src.values() is None:
            return tr("Choose an input column or raster.")
        if not self.out.text().strip():
            return tr("Enter an output name.")
        m = self.method.currentData()
        if m == "thnorm" and self.th.currentData() is None:
            return tr("Choose the thorium column / raster.")
        if m == "piecewise":
            try:
                if len(self._floats(self.bin.text())) < 2:
                    return tr("Enter at least two input break points.")
            except ValueError:
                return tr("Break points must be numbers separated by commas.")
        return None

    def accept(self):
        win = self.win
        m = self.method.currentData()
        values, kw, _units = self._inputs()
        name = self.out.text().strip()
        desc = tr("{method} of {src} ({params})", method=enhance.METHODS[m], src=self.src.name(),
                  params=", ".join(f"{k}={v}" for k, v in kw.items() if k not in ("xy", "th", "cell")))

        def job(progress):
            progress(5, enhance.METHODS[m])
            return enhance.apply(values, m, **kw)

        if self.src.is_survey():
            lyr = self.src.survey.layer()

            def done(out):
                df = lyr.frame()
                col = formula.safe_column_name(name, [c for c in df.columns])
                if name in df.columns:
                    col = name                                   # overwrite an earlier result of the same name
                df[col] = np.asarray(out, float)
                lyr.update_columns(df)
                lyr.set_graduated(col)
                win.survey_updated(lyr, tr("{layer}: new column {col} — {desc}", layer=lyr.name, col=col, desc=desc))
        else:
            grid = self.src.raster.layer().grid

            def done(out):
                win.add_result_raster(name, np.ma.masked_invalid(np.ma.filled(np.ma.asarray(out, float), np.nan)),
                                      grid, cmap="gray" if m in ("linear", "piecewise", "equalize") else "viridis",
                                      description=desc)
        win.run_task(job, done, tr("Contrast enhancement"))
        super().accept()


# ============================================================================================ contours
class ContourDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Contour map"), tr("Contour lines and / or filled contour polygons from a raster."), win,
                         ok_text=tr("Create"))
        self.win = win
        f = QFormLayout()
        self.raster = LayerCombo(win.store, "raster", predicate=lambda l: not l.categorical)
        f.addRow(tr("Raster"), self.raster)
        self.by = combo({"interval": "Interval", "count": "Number of levels"}, "interval")
        f.addRow(tr("Levels by"), self.by)
        self.interval = spin(1.0, 1e-9, 1e9, 4, 0.1)
        f.addRow(tr("Interval"), self.interval)
        self.base = spin(0.0, -1e9, 1e9, 4, 1.0)
        f.addRow(tr("Base value"), self.base)
        self.count = ispin(10, 2, 200)
        f.addRow(tr("Number of levels"), self.count)
        self.smooth = ispin(0, 0, 20, tr(" passes"))
        form_row(f, tr("Smoothing"), self.smooth, tr("3 × 3 mean filter passes before contouring"))
        self.lines = QCheckBox(tr("Contour lines"))
        self.lines.setChecked(True)
        self.labels = QCheckBox(tr("Label lines with their value"))
        self.labels.setChecked(True)
        self.polys = QCheckBox(tr("Filled contour polygons"))
        f.addRow("", self.lines)
        f.addRow("", self.labels)
        f.addRow("", self.polys)
        self.body.addLayout(f)
        self.levels_info = hint("")
        self.body.addWidget(self.levels_info)
        self.raster.currentIndexChanged.connect(self._raster_changed)
        self.by.currentIndexChanged.connect(self._by_changed)
        for w in (self.interval, self.base):
            w.valueChanged.connect(self._update_info)
        self.count.valueChanged.connect(self._update_info)
        self._raster_changed()
        self._by_changed()
        self.resize(560, 480)

    def _by_changed(self):
        iv = self.by.currentData() == "interval"
        self.interval.setEnabled(iv)
        self.base.setEnabled(iv)
        self.count.setEnabled(not iv)
        self._update_info()

    def _raster_changed(self):
        lyr = self.raster.layer()
        if lyr is None:
            return
        lev = maps.contour_levels(lyr.data, n=10)
        if lev.size >= 2:
            self.interval.setValue(float(np.median(np.diff(lev))))
            self.base.setValue(0.0)
        self._update_info()

    def levels(self) -> np.ndarray:
        lyr = self.raster.layer()
        if lyr is None:
            return np.array([])
        if self.by.currentData() == "interval":
            return maps.contour_levels(lyr.data, interval=self.interval.value(), base=self.base.value())
        return maps.contour_levels(lyr.data, n=self.count.value())

    def _update_info(self):
        try:
            lev = self.levels()
            self.levels_info.setText(tr("{n} levels: {first} … {last}", n=lev.size,
                                        first=_fmt(lev[0]) if lev.size else "—",
                                        last=_fmt(lev[-1]) if lev.size else "—"))
        except ValueError as exc:
            self.levels_info.setText(str(exc))

    def validate(self) -> Optional[str]:
        if self.raster.layer() is None:
            return tr("Choose a raster.")
        if not (self.lines.isChecked() or self.polys.isChecked()):
            return tr("Choose contour lines and / or filled polygons.")
        try:
            if self.levels().size == 0:
                return tr("No contour levels inside the data range.")
        except ValueError as exc:
            return str(exc)
        return None

    def accept(self):
        win = self.win
        lyr = self.raster.layer()
        data, grid = lyr.data, lyr.grid
        levels = self.levels()
        smooth = self.smooth.value()
        want_lines, want_polys, want_labels = self.lines.isChecked(), self.polys.isChecked(), self.labels.isChecked()
        name = lyr.name
        _run_id, folder = win.new_run("contour")

        def job(progress):
            out = {}
            if want_lines:
                progress(20, tr("lines"))
                out["lines"] = maps.contour_lines(data, grid, levels, smooth)
            if want_polys:
                progress(60, tr("polygons"))
                out["polys"] = maps.contour_polygons(data, grid, levels, smooth)
            return out

        def done(out):
            if "polys" in out and len(out["polys"]):
                from core import symbology as sym
                pl = win.add_result_vector(f"{name}_filled", out["polys"], folder=folder,
                                           style=dict(facecolor="#cccccc", edgecolor="none", linewidth=0.0),
                                           description=tr("Filled contours of {name}", name=name))
                cats = sym.build_categories(out["polys"]["lo"].to_numpy(), "unique", cmap="viridis",
                                            labels={float(a): l for a, l in zip(out["polys"]["lo"],
                                                                                 out["polys"]["label"])})
                pl.categorized = dict(field="lo", method="unique", n=len(cats), cmap="viridis", classes=cats)
                pl.renderer = "categorized"
                pl.opacity = 0.75
                win.store.notify(pl)
            if "lines" in out and len(out["lines"]):
                ll = win.add_result_vector(f"{name}_contours", out["lines"], folder=folder,
                                           style=dict(color="#202020", linewidth=0.6),
                                           description=tr("Contours of {name}: {n} levels", name=name,
                                                          n=len(levels)))
                if want_labels:
                    ll.labels = dict(enabled=True, field="level", size=7.0, color="#202020", family="")
                    win.store.notify(ll)
        win.run_task(job, done, tr("Contour map"))
        super().accept()


# ============================================================================================ ternary
def ternary_legend_figure(bands: List[str], cmy: bool = False):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(3.2, 3.0), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.08, 0.1, 0.84, 0.8])
    img = np.clip(maps.ternary_legend_image(cmy=cmy), 0, 1)
    ax.imshow(img, extent=(0, 1, 0, 1), origin="upper")
    h = np.sqrt(3) / 2
    kw = dict(color="black", fontsize=10, fontweight="bold")
    ax.text(0, -0.04, bands[0], ha="center", va="top", **kw)
    ax.text(1, -0.04, bands[1], ha="center", va="top", **kw)
    ax.text(0.5, h + 0.03, bands[2], ha="center", va="bottom", **kw)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.12, 1.0)
    ax.set_axis_off()
    return fig


class TernaryDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("Ternary (RGB) map"),
                         tr("Colour composite of three rasters, conventionally R = K, G = eTh, B = eU (white = high in "
                            "all three, black = low). Any raster can be put on any colour; the CMY variant shows high "
                            "values dark."), win, ok_text=tr("Create"))
        self.win = win
        if not win.store.rasters():
            self.body.addWidget(hint(tr("There are no rasters yet — grid the survey channels first "
                                        "(Process ▸ Gridding).")))
        cols = QHBoxLayout()
        f = QFormLayout()
        self.r = LayerCombo(win.store, "raster")
        self.g = LayerCombo(win.store, "raster")
        self.b = LayerCombo(win.store, "raster")
        for cb, key in ((self.r, "k"), (self.g, "th"), (self.b, "u")):
            self._default(cb, key)
        f.addRow(tr("Red"), self.r)
        f.addRow(tr("Green"), self.g)
        f.addRow(tr("Blue"), self.b)
        self.stretch = combo(maps.STRETCHES, "percent")
        f.addRow(tr("Stretch"), self.stretch)
        self.lo = spin(2.0, 0, 49, 1, 0.5)
        self.hi = spin(98.0, 51, 100, 1, 0.5)
        f.addRow(tr("Lower cut-off (%)"), self.lo)
        f.addRow(tr("Upper cut-off (%)"), self.hi)
        self.gamma = spin(1.0, 0.2, 5.0, 2, 0.1)
        form_row(f, tr("Gamma"), self.gamma, tr("> 1 brightens the mid-tones"))
        self.cmy = QCheckBox(tr("CMY (inverted: high = dark)"))
        f.addRow("", self.cmy)
        self.name = QLineEdit()
        f.addRow(tr("Output name"), self.name)
        left = QVBoxLayout()
        left.addLayout(f)
        btn = QPushButton(tr("Update preview"))
        btn.clicked.connect(self.update_preview)
        left.addWidget(btn)
        left.addStretch(1)
        cols.addLayout(left, 2)
        self.canvas = MplWidget(6, 5)
        cols.addWidget(self.canvas, 3)
        self.body.addLayout(cols, 1)
        for w in (self.r, self.g, self.b, self.stretch):
            w.currentIndexChanged.connect(self._changed)
        self.cmy.toggled.connect(self._changed)
        for w in (self.lo, self.hi, self.gamma):
            w.valueChanged.connect(self._changed)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.update_preview)
        self._changed()
        self.resize(1050, 620)

    def _default(self, cb: LayerCombo, key: str):
        names = [(cb.itemText(i), i) for i in range(cb.count())]
        exact = {"k": ("k", "k_pct", "pota"), "th": ("th", "eth", "thor"), "u": ("u", "eu", "uran")}[key]
        hit = next((i for n, i in names if n.lower() in exact), None)
        if hit is None:
            hit = next((i for n, i in names if n.lower().startswith(key) and not
                        (key == "th" and False)), None)
        if hit is None and key == "u":
            hit = next((i for n, i in names if n.lower().startswith("eu")), None)
        if hit is not None:
            cb.setCurrentIndex(hit)

    def _layers(self):
        return [self.r.layer(), self.g.layer(), self.b.layer()]

    def _changed(self, *_):
        ls = self._layers()
        if all(l is not None for l in ls):
            self.name.setText(("CMY_" if self.cmy.isChecked() else "RGB_") + "_".join(l.name for l in ls))
        self._timer.start()

    def _compute(self, step: int = 1):
        ls = self._layers()
        grid = ls[0].grid
        arrs = [_aligned(l, grid)[::step, ::step] for l in ls]
        rgb = maps.ternary(*arrs, method=self.stretch.currentData(), lo=self.lo.value(), hi=self.hi.value(),
                           gamma=self.gamma.value(), cmy=self.cmy.isChecked())
        return rgb, grid

    def update_preview(self):
        fig = self.canvas.fig
        fig.clear()
        fig.set_tight_layout(False)
        ls = self._layers()
        if any(l is None for l in ls):
            self.canvas.draw_idle()
            return
        try:
            g = ls[0].grid
            step = max(1, int(np.ceil(max(g.width, g.height) / 500)))
            rgb, _grid = self._compute(step)
            ax = fig.add_axes([0.02, 0.02, 0.7, 0.96])
            ok = np.isfinite(rgb).all(axis=-1)
            rgba = np.clip(np.dstack([np.nan_to_num(rgb), ok.astype(float)]), 0, 1)
            ax.imshow(rgba, extent=g.extent, origin="upper", interpolation="nearest")
            ax.set_aspect("equal")
            ax.set_axis_off()
            lax = fig.add_axes([0.73, 0.35, 0.26, 0.3])
            lax.imshow(np.clip(maps.ternary_legend_image(cmy=self.cmy.isChecked()), 0, 1), extent=(0, 1, 0, 1),
                       origin="upper")
            h = np.sqrt(3) / 2
            names = [l.name for l in ls]
            lax.text(0, -0.05, names[0], ha="center", va="top", fontsize=8)
            lax.text(1, -0.05, names[1], ha="center", va="top", fontsize=8)
            lax.text(0.5, h + 0.04, names[2], ha="center", va="bottom", fontsize=8)
            lax.set_xlim(-0.15, 1.15)
            lax.set_ylim(-0.2, 1.0)
            lax.set_axis_off()
        except Exception as exc:  # noqa: BLE001
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", color=theme.BAD, transform=ax.transAxes)
            ax.set_axis_off()
        self.canvas.draw_idle()

    def validate(self) -> Optional[str]:
        if any(l is None for l in self._layers()):
            return tr("Choose three rasters (grid the survey channels first: Process ▸ Gridding).")
        if not self.name.text().strip():
            return tr("Enter an output name.")
        return None

    def accept(self):
        win = self.win
        ls = self._layers()
        grid = ls[0].grid
        arrs = [_aligned(l, grid) for l in ls]
        kw = dict(method=self.stretch.currentData(), lo=self.lo.value(), hi=self.hi.value(), gamma=self.gamma.value(),
                  cmy=self.cmy.isChecked())
        bands = [l.name for l in ls]
        name = self.name.text().strip()
        _run_id, folder = win.new_run("ternary")

        def job(progress):
            progress(20, tr("stretching"))
            return maps.ternary(*arrs, **kw)

        def done(rgb):
            win.add_rgb(name, rgb, grid, bands, folder=folder)
            if folder:
                fig = ternary_legend_figure(bands, kw["cmy"])
                p = os.path.join(folder, project.safe_name(name) + "_legend.png")
                fig.savefig(p, dpi=200, facecolor="white")
                log.info(tr("Ternary legend saved to {path}", path=p))
        win.run_task(job, done, tr("Ternary map"))
        super().accept()
