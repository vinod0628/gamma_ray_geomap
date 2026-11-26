"""Automation wizard: input → QC → ratios → DEM → gridding → ML geological map → validation, with data-driven
suggestions at every step (engine: gamma/automation.py). All outputs go to results/auto_<YYYYMMDD_HHMMSS>/ and are
added to the layer list; a final report window summarises the session."""
from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QListWidget, QListWidgetItem, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout,
                             QWidget)

from core import project
from core.layers import RasterLayer, SurveyLayer, VectorLayer
from gamma import automation as auto
from gamma import gridding
from gamma.mapping import pipeline as pl
from gui import theme
from gui.widgets import (CheckList, ColumnCombo, LayerCombo, combo, fit_to_screen, hint, ispin, make_table, pick_layer,
                         spin)
from i18n import tr

log = logging.getLogger("gamma")
STEPS = ["1  Inputs", "2  Quality control", "3  Ratios", "4  DEM / terrain", "5  Gridding", "6  Geological map",
         "7  Validation and run"]


def _busy(fn):
    def wrap(*a, **k):
        from PyQt5.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return fn(*a, **k)
        finally:
            QApplication.restoreOverrideCursor()
    return wrap


def _table_box(df: pd.DataFrame, height: int = 150):
    t = make_table(df, float_fmt="{:.4g}")
    t.setMaximumHeight(height)
    return t


class AutoWizard(QDialog):
    NON_MODAL = True

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.store = win.store
        self.setWindowTitle(tr("Automated workflow"))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self._suggested = set()                                  # pages whose suggestions were computed
        self.qc = None
        self.grid_sugg = None
        root = QVBoxLayout(self)
        title = QLabel(tr("Automated workflow — from survey data to a validated geological map"))
        title.setObjectName("title")
        root.addWidget(title)
        root.addWidget(hint(tr("Each step proposes values computed from your data; change them if needed. Steps whose "
                               "inputs already exist in the project are pre-filled. Results are written to "
                               "results\\auto_<date-time>\\ and added to the layer list.")))
        mid = QHBoxLayout()
        self.nav = QListWidget()
        self.nav.setObjectName("settingsNav")
        self.nav.setFixedWidth(190)
        for s in STEPS:
            self.nav.addItem(QListWidgetItem(tr(s)))
        self.nav.currentRowChanged.connect(self._goto)
        mid.addWidget(self.nav)
        self.pages = QStackedWidget()
        for build in (self._p_inputs, self._p_qc, self._p_ratios, self._p_dem, self._p_grid, self._p_ml, self._p_run):
            w = QWidget()
            lay = QVBoxLayout(w)
            build(lay)
            lay.addStretch(1)
            self.pages.addWidget(w)
        mid.addWidget(self.pages, 1)
        root.addLayout(mid, 1)
        bar = QHBoxLayout()
        self.status = hint("")
        bar.addWidget(self.status, 1)
        self.back = QPushButton(theme.icon("mdi6.chevron-left"), tr("Back"))
        self.next = QPushButton(tr("Next"))
        self.next.setIcon(theme.icon("mdi6.chevron-right"))
        self.next.setProperty("primary", True)
        self.close_btn = QPushButton(tr("Close"))
        self.back.clicked.connect(lambda: self.nav.setCurrentRow(max(0, self.nav.currentRow() - 1)))
        self.next.clicked.connect(self._next)
        self.close_btn.clicked.connect(self.close)
        for b in (self.back, self.next, self.close_btn):
            bar.addWidget(b)
        root.addLayout(bar)
        fit_to_screen(self, 1180, 820)
        start = 1 if (self.survey.layer() is not None and self.geology.layer() is not None) else 0
        if start:
            self.status.setText(tr("Inputs found in the project — starting at step 2 (go back to change them)."))
        self.nav.setCurrentRow(start)

    # ================================================================== pages
    def _p_inputs(self, lay):
        g = QGroupBox(tr("Required"))
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.survey = LayerCombo(self.store, "survey")
        imp = QPushButton(theme.icon("mdi6.radioactive"), tr("Import…"))
        imp.clicked.connect(self._import)
        row.addWidget(self.survey, 1)
        row.addWidget(imp)
        f.addRow(tr("Gamma-ray survey"), row)
        row2 = QHBoxLayout()
        self.geology = LayerCombo(self.store, "polygon")
        pick_layer(self.geology)
        addv = QPushButton(theme.icon("mdi6.vector-polygon"), tr("Add…"))
        addv.clicked.connect(lambda: (self.win.add_vector(), self._refresh_inputs()))
        row2.addWidget(self.geology, 1)
        row2.addWidget(addv)
        f.addRow(tr("Original (preliminary) geological map"), row2)
        self.unit = ColumnCombo(None, numeric=False)
        f.addRow(tr("Unit field"), self.unit)
        self.unit_info = hint("")
        f.addRow("", self.unit_info)
        lay.addWidget(g)
        g2 = QGroupBox(tr("Optional"))
        f2 = QFormLayout(g2)
        row3 = QHBoxLayout()
        self.dem = LayerCombo(self.store, "raster", allow_none=True)
        addr = QPushButton(theme.icon("mdi6.grid-large"), tr("Add…"))
        addr.clicked.connect(lambda: (self.win.add_raster(), self._refresh_inputs()))
        row3.addWidget(self.dem, 1)
        row3.addWidget(addr)
        f2.addRow(tr("DEM"), row3)
        self.extra = CheckList(height=90)
        f2.addRow(tr("Extra feature rasters\n(magnetics, …)"), self.extra)
        self.faults = LayerCombo(self.store, "line", allow_none=True)
        self.faults.setToolTip(tr("Mapped faults: used as a capped distance-to-fault feature and as barriers of the "
                                  "spatial smoothing"))
        f2.addRow(tr("Fault traces"), self.faults)
        self.pts = LayerCombo(self.store, "point", allow_none=True,
                              predicate=lambda l: not isinstance(l, SurveyLayer))
        f2.addRow(tr("Field check points"), self.pts)
        self.pts_field = ColumnCombo(None, numeric=False, allow_none=True)
        f2.addRow(tr("Lithology field"), self.pts_field)
        lay.addWidget(g2)
        self.geology.currentIndexChanged.connect(self._geology_changed)
        self.pts.currentIndexChanged.connect(self._pts_changed)
        self._refresh_inputs()
        self._pick_faults()

    def _pick_faults(self):
        if self.faults.layer() is None:
            for l in self.store.vectors("line"):
                if "fault" in l.name.lower() and not any(x in l.name.lower() for x in ("answer", "key", "missing", "true", "reference")):
                    self.faults.set_layer(l)
                    break

    def _refresh_inputs(self):
        for c in (self.survey, self.geology, self.dem, self.pts):
            c.refresh()
        if self.dem.layer() is None:
            for l in self.store.rasters():
                if "dem" in l.name.lower() and not l.name.lower().startswith("dem_"):
                    self.dem.set_layer(l)
                    break
        dem = self.dem.layer()
        skip = {"K", "Th", "U", "TC"}
        names = [l.name for l in self.store.rasters() if l is not dem and not l.categorical
                 and l.name not in skip and not l.name.startswith(("dem_", "geomap", "grid_"))]
        self.extra.set_items(names, [n for n in names if any(k in n.lower() for k in ("mag", "tmi", "rtp", "grav"))])
        self._geology_changed()
        self._pts_changed()

    def _import(self):
        n0 = len(self.store.surveys())
        self.win.import_survey()
        self._refresh_inputs()
        if len(self.store.surveys()) > n0:
            self.survey.set_layer(self.store.surveys()[0])

    def _geology_changed(self, *_):
        g = self.geology.layer()
        self.unit.set_frame(g.gdf if g is not None else None)
        if g is not None:
            s = auto.suggest_unit_field(g.gdf)
            if s:
                self.unit.setCurrentIndex(self.unit.findData(s))
            u = self.unit.column()
            if u:
                self.unit_info.setText(tr("{n} units · {p} polygons (suggested field: {s})", n=g.gdf[u].nunique(),
                                          p=len(g.gdf), s=s or "—"))

    def _pts_changed(self, *_):
        p = self.pts.layer()
        self.pts_field.set_frame(p.gdf if p is not None else None)
        if p is not None:
            s = auto.suggest_unit_field(p.gdf)
            if s:
                self.pts_field.setCurrentIndex(self.pts_field.findData(s))

    def _p_qc(self, lay):
        lay.addWidget(hint(tr("Spikes are detected with a Hampel filter along each line (moving median ± t × robust "
                              "σ). The table shows the suggestion computed from your survey.")))
        self.qc_table_box = QVBoxLayout()
        lay.addLayout(self.qc_table_box)
        f = QFormLayout()
        self.qc_on = QCheckBox(tr("Treat outliers"))
        self.qc_on.setChecked(True)
        f.addRow("", self.qc_on)
        self.qc_t = spin(3.0, 1.0, 10.0, 1, 0.5)
        f.addRow(tr("Threshold t"), self.qc_t)
        self.qc_w = ispin(5, 1, 50, tr(" points each side"))
        f.addRow(tr("Window"), self.qc_w)
        self.qc_action = combo({"interp": "Interpolate along the line", "median": "Moving median",
                                "nan": "Set to missing", "flag": "Flag only"}, "interp")
        f.addRow(tr("Treatment"), self.qc_action)
        lay.addLayout(f)
        self.qc_note = hint("")
        lay.addWidget(self.qc_note)

    def _p_ratios(self, lay):
        lay.addWidget(hint(tr("Log-ratios are computed from the gridded (noise-filtered) channels and used as features. "
                              "Minimum denominators = 2 × the along-line noise of each channel (suggested).")))
        self.ratio_checks = {}
        g = QGroupBox(tr("Ratios"))
        v = QVBoxLayout(g)
        for name, expr, _n, _d in auto.RATIOS:
            cb = QCheckBox(f"{name} = {expr}")
            cb.setChecked(True)
            self.ratio_checks[name] = cb
            v.addWidget(cb)
        lay.addWidget(g)
        g2 = QGroupBox(tr("Minimum denominators"))
        self.minden_form = QFormLayout(g2)
        self.minden = {}
        for c in ("K", "Th", "U"):
            s = spin(0.0, 0.0, 1e6, 3, 0.05)
            self.minden[c] = s
            self.minden_form.addRow(c, s)
        lay.addWidget(g2)

    def _p_dem(self, lay):
        lay.addWidget(hint(tr("DEM derivatives are used as features (landscape position controls whether the gamma-ray "
                              "signal reflects bedrock or transported regolith) and to diagnose terrain / mobile-U "
                              "effects. A channel is suggested for terrain correction when its within-unit correlation "
                              "with TWI or the valley index reaches |ρ| ≥ 0.15.")))
        f = QFormLayout()
        self.dem_on = QCheckBox(tr("Use the DEM"))
        self.dem_on.setChecked(True)
        f.addRow("", self.dem_on)
        self.derivs = CheckList(auto.DERIVS, auto.DERIVS, height=80)
        f.addRow(tr("Derivatives"), self.derivs)
        self.tpi_r = spin(500.0, 50, 1e5, 0, 50, " m")
        f.addRow(tr("TPI radius"), self.tpi_r)
        self.correct = CheckList(["U", "K", "Th", "TC"], [], height=80)
        f.addRow(tr("Terrain-correct (ANCOVA)"), self.correct)
        lay.addLayout(f)
        self.dem_box = QVBoxLayout()
        lay.addLayout(self.dem_box)
        self.dem_note = hint("")
        lay.addWidget(self.dem_note)

    def _p_grid(self, lay):
        f = QFormLayout()
        self.cell = spin(100.0, 1, 1e5, 1, 10)
        f.addRow(tr("Cell size (m)"), self.cell)
        self.blank = spin(0.0, 0, 1e6, 0, 50, special=tr("off"))
        f.addRow(tr("Blanking distance (m)"), self.blank)
        self.method = combo(gridding.METHODS, "kriging")
        f.addRow(tr("Method"), self.method)
        self.kk = ispin(16, 4, 64)
        f.addRow(tr("Kriging neighbours"), self.kk)
        self.reuse = CheckList(height=70)
        f.addRow(tr("Reuse existing grids"), self.reuse)
        lay.addLayout(f)
        self.grid_note = hint("")
        lay.addWidget(self.grid_note)
        self.vg_box = QVBoxLayout()
        lay.addLayout(self.vg_box)

    def _p_ml(self, lay):
        f = QFormLayout()
        self.scale = spin(0, 0, 1e7, 0, 10000, special=tr("unknown"))
        f.addRow(tr("Legacy map scale 1 : (if known)"), self.scale)
        self.target = spin(0, 0, 1e7, 0, 10000, special=tr("auto (from the survey)"))
        f.addRow(tr("Refined map scale 1 :"), self.target)
        self.model = combo(pl.MODELS, "rf")
        f.addRow(tr("Classifier"), self.model)
        self.trees = ispin(300, 50, 3000)
        f.addRow(tr("Trees"), self.trees)
        self.ctx = QCheckBox(tr("Multi-scale context features (5, 11, 21 cells)"))
        self.ctx.setChecked(False)              # benchmark: no gain on gridded line data (docs 10)
        f.addRow("", self.ctx)
        self.smooth = spin(0.0, 0, 1e5, 0, 50, special=tr("off"))
        f.addRow(tr("Probability smoothing σ (m)"), self.smooth)
        self.fusion = combo(pl.FUSION, "constrained")
        f.addRow(tr("Fusion with legacy map"), self.fusion)
        self.pmin = spin(0.5, 0, 1, 2, 0.05)
        f.addRow(tr("Min probability"), self.pmin)
        self.margin = spin(0.15, 0, 1, 2, 0.05)
        f.addRow(tr("Min margin"), self.margin)
        self.safe = QCheckBox(tr("Recommended accuracy settings: original map as evidence, calibrated threshold, "
                                 "candidate units, pairwise evidence gate, MRF, minimum change width"))
        self.safe.setChecked(True)
        self.safe.setToolTip(tr("Changes the legacy map only where the data give strong, unit-pair-specific "
                                "evidence — see Part II, chapters 06 and 10 of the manual"))
        f.addRow("", self.safe)
        self.audit = QCheckBox(tr("Polygon audit: list polygons whose survey signature fits another unit "
                                  "(for field checking)"))
        self.audit.setChecked(True)
        f.addRow("", self.audit)
        self.cover = CheckList(height=70)
        f.addRow(tr("Cover units\n(Q3–Q4 sediments …)"), self.cover)
        lay.addLayout(f)
        self.ml_note = hint("")
        lay.addWidget(self.ml_note)
        self.jm_box = QVBoxLayout()
        lay.addLayout(self.jm_box)

    def _p_run(self, lay):
        f = QFormLayout()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session = QLineEdit(f"auto_{stamp}")
        f.addRow(tr("Session folder (results\\…)"), self.session)
        lay.addLayout(f)
        self.summary_view = QLabel("")
        self.summary_view.setWordWrap(True)
        self.summary_view.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.summary_view)
        self.run_btn = QPushButton(theme.icon("mdi6.play"), tr("Run the workflow"))
        self.run_btn.setProperty("primary", True)
        self.run_btn.clicked.connect(self.run)
        lay.addWidget(self.run_btn)
        self.pbar = QProgressBar()
        self.pbar.setVisible(False)
        lay.addWidget(self.pbar)
        self.run_msg = hint("")
        lay.addWidget(self.run_msg)

    # ================================================================== navigation + suggestions
    def _goto(self, i):
        self.pages.setCurrentIndex(i)
        self.back.setEnabled(i > 0)
        self.next.setVisible(i < len(STEPS) - 1)
        if i not in self._suggested and i > 0:
            err = self._check_inputs()
            if err:
                self.status.setText(err)
                self.nav.setCurrentRow(0)
                return
            QTimer.singleShot(30, lambda: self._suggest(i))
        if i == len(STEPS) - 1:
            self._update_summary()

    def _next(self):
        self.nav.setCurrentRow(min(len(STEPS) - 1, self.nav.currentRow() + 1))

    def _check_inputs(self) -> Optional[str]:
        if self.survey.layer() is None:
            return tr("Choose or import a gamma-ray survey first.")
        if self.geology.layer() is None or not self.unit.column():
            return tr("Choose the legacy geological map and its unit field first.")
        return None

    def _frame(self) -> pd.DataFrame:
        return self.survey.layer().frame()

    def _channels(self):
        return [c for c in ("K", "Th", "U", "TC") if c in self.survey.layer().gdf.columns]

    @_busy
    def _suggest(self, i):
        self.status.setText(tr("Computing suggestions…"))
        try:
            {1: self._s_qc, 2: self._s_ratios, 3: self._s_dem, 4: self._s_grid, 5: self._s_ml}.get(i, lambda: None)()
            self._suggested.add(i)
            self.status.setText(tr("Suggested values computed from the data are filled in."))
        except Exception as exc:  # noqa: BLE001
            log.exception("suggestion failed")
            self.status.setText(tr("Could not compute suggestions: {e}", e=exc))

    def _clear(self, box):
        while box.count():
            it = box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()

    def _s_qc(self):
        df = self._frame()
        self.qc = auto.suggest_qc(df, self._channels())
        rows = [dict(channel=c, spikes=v["spikes"], pct=v["pct"], negatives=v["negatives"], noise_sigma=v["noise"],
                     median=v["median"]) for c, v in self.qc["per_channel"].items()]
        self._clear(self.qc_table_box)
        self.qc_table_box.addWidget(_table_box(pd.DataFrame(rows)))
        self.qc_action.setCurrentIndex(self.qc_action.findData(self.qc["action"]))
        done = [c for c in self._channels() if f"out_{c}" in df.columns]
        if done:
            self.qc_on.setChecked(False)
            self.qc_note.setText(tr("The survey has already been treated ({c}) — QC is skipped (tick to redo).",
                                    c=", ".join(done)))
        else:
            self.qc_note.setText(tr("Suggestion: {n}.", n=self.qc["note"]))

    def _s_ratios(self):
        if self.qc is None:
            self._s_qc()
        md = auto.suggest_min_denominators(self.qc)
        for c, s in self.minden.items():
            if c in md:
                s.setValue(md[c])

    def _s_dem(self):
        dem = self.dem.layer()
        if dem is None:
            self.dem_on.setChecked(False)
            self.dem_note.setText(tr("No DEM chosen — terrain features and diagnostics are skipped."))
            return
        if self.grid_sugg is None:
            self.grid_sugg = auto.suggest_grid(self._frame())
        ls = self.grid_sugg["line_spacing"]
        self.tpi_r.setValue(max(300.0, 2 * ls if np.isfinite(ls) else 500.0))
        # quick diagnostics on a coarse grid
        from gamma import terrain
        from utils.raster_tools import align_to_grid
        df = self._frame()
        cell = max(self.grid_sugg["cell"], 2 * dem.grid.res[0])
        g = gridding.grid_for_points(df.x, df.y, cell, crs=self.survey.layer().crs)
        demg = np.ma.filled(align_to_grid(dem.data, dem.grid, g, "average"), np.nan)
        der = terrain.derivatives(demg, cell, auto.DERIVS, tpi_radius=self.tpi_r.value())
        for k, v in der.items():
            df[k] = gridding.sample_raster(v, g, df.x, df.y)
        import geopandas as gpd
        pts = gpd.GeoDataFrame(df[["x", "y"]], geometry=gpd.points_from_xy(df.x, df.y),
                               crs=self.survey.layer().crs)
        from gamma import validation as val
        df["legacy_unit"] = val.sample_polygons(pts, self.geology.layer().gdf, self.unit.column())
        sug = auto.suggest_terrain(df, self._channels(), "legacy_unit")
        self._clear(self.dem_box)
        if len(sug["table"]):
            self.dem_box.addWidget(QLabel(tr("Within-unit Spearman correlation of the channels with terrain:")))
            self.dem_box.addWidget(_table_box(sug["table"], 140))
        self.correct.set_items(["U", "K", "Th", "TC"], sug["correct"])
        self.dem_note.setText(tr("Suggested terrain correction: {c}.", c=", ".join(sug["correct"]) or tr("none needed")))
        self._diag_df = df

    def _s_grid(self):
        df = self._frame()
        self.grid_sugg = self.grid_sugg or auto.suggest_grid(df)
        gs = self.grid_sugg
        self.cell.setValue(gs["cell"])
        self.blank.setValue(gs["blank"])
        self.grid_note.setText(tr("Line spacing {l:.0f} m, station spacing {s:.0f} m → cell {c:g} m (≈ ¼ line spacing, "
                                  "limited to 1.5 million cells); kriging with semivariograms fitted per channel:",
                                  l=gs["line_spacing"], s=gs["station_spacing"], c=gs["cell"]))
        vg = auto.fit_variograms(df, self._channels(), gs["cell"])
        self._clear(self.vg_box)
        self.vg_box.addWidget(_table_box(vg, 140))
        existing = [c for c in self._channels() if self.store.by_name(c) is not None
                    and isinstance(self.store.by_name(c), RasterLayer)]
        self.reuse.set_items(existing, [])
        if existing:
            self.grid_note.setText(self.grid_note.text() + " " + tr("Existing grids found: {c} (tick to reuse).",
                                                                    c=", ".join(existing)))

    def _s_ml(self):
        geo = self.geology.layer().gdf
        df = self._frame()
        if self.grid_sugg is None:
            self.grid_sugg = auto.suggest_grid(df)
        ls = self.grid_sugg["line_spacing"]
        import geopandas as gpd
        from gamma import validation as val
        pts = gpd.GeoDataFrame(df[["x", "y"]], geometry=gpd.points_from_xy(df.x, df.y), crs=self.survey.layer().crs)
        df["legacy_unit"] = val.sample_polygons(pts, geo, self.unit.column())
        units = sorted(geo[self.unit.column()].astype(str).unique().tolist())
        self.cover.set_items(units, pl.detect_cover_units(units))
        M, poor = auto.unit_separability(df, "legacy_unit", [c for c in ("K", "Th", "U") if c in df])
        self._clear(self.jm_box)
        self.jm_box.addWidget(QLabel(tr("Radiometric separability of the legacy units (Jeffries–Matusita, 0–2):")))
        self.jm_box.addWidget(_table_box(M.reset_index().rename(columns={"index": "unit"}), 160))
        txt = tr("The map scale cannot be read reliably from the polygons. Unless you enter it, the defaults come "
                 "from the survey: contact buffer ½ line spacing ({b:.0f} m), minimum mapping unit (2 × line spacing)² "
                 "= {m:.2f} km² — features smaller than about two line spacings are not resolved by the survey.",
                 b=0.5 * ls, m=(2 * ls) ** 2 / 1e6)
        if poor:
            txt += " " + tr("Poorly separable pairs (JM < 1): {p} — their contacts are kept unless other features "
                            "(DEM, magnetics) separate them.", p="; ".join(f"{a} / {b} ({j:.2f})" for a, b, j in poor[:6]))
        self.ml_note.setText(txt)

    # ================================================================== run
    def config(self) -> auto.AutoConfig:
        return auto.AutoConfig(
            unit_field=self.unit.column(), channels=self._channels(),
            qc_enabled=self.qc_on.isChecked(), qc_threshold=self.qc_t.value(), qc_window=self.qc_w.value(),
            qc_action=self.qc_action.currentData(),
            ratios=[k for k, cb in self.ratio_checks.items() if cb.isChecked()],
            min_den={c: s.value() for c, s in self.minden.items()},
            use_dem=self.dem_on.isChecked() and self.dem.layer() is not None, derivatives=self.derivs.checked(),
            tpi_radius=self.tpi_r.value(), terrain_correct=self.correct.checked(),
            cell=self.cell.value(), blank=self.blank.value(), grid_method=self.method.currentData(),
            kriging_k=self.kk.value(), reuse_grids={c: c for c in self.reuse.checked()},
            model=self.model.currentData(), n_estimators=self.trees.value(), map_scale=self.scale.value(),
            target_scale=self.target.value(), context_scales=(5, 11, 21) if self.ctx.isChecked() else (),
            proba_smooth_m=self.smooth.value(), fusion=self.fusion.currentData(), p_min=self.pmin.value(),
            margin_min=self.margin.value(), extra_features=self.extra.checked(),
            auto_threshold=self.safe.isChecked(), candidate_radius_m=-1.0 if self.safe.isChecked() else 0.0,
            pair_lr_min=5.0 if self.safe.isChecked() else 0.0, mrf_beta=2.0 if self.safe.isChecked() else 0.0,
            line_spacing=float(self.grid_sugg["line_spacing"]) if self.grid_sugg else 0.0,
            cover_units=self.cover.checked(), use_faults=self.faults.layer() is not None,
            polygon_audit=self.audit.isChecked(), legacy_evidence=self.safe.isChecked(),
            min_change_width_m=0.0 if self.safe.isChecked() else -1.0,
            checkpoint_field=self.pts_field.column() if self.pts.layer() is not None else None)

    def _update_summary(self):
        if self._check_inputs():
            self.summary_view.setText(self._check_inputs())
            return
        for i in range(1, 6):                                    # make sure every page has its suggestion
            if i not in self._suggested:
                self._suggest(i)
        c = self.config()
        lines = [f"<b>{tr('Survey')}</b>: {self.survey.layer().name} ({len(self.survey.layer().gdf):,} points)",
                 f"<b>{tr('Legacy map')}</b>: {self.geology.layer().name} · {c.unit_field}",
                 f"<b>DEM</b>: {self.dem.layer().name if c.use_dem else '—'} · "
                 f"{tr('terrain correction')}: {', '.join(c.terrain_correct) or '—'}",
                 f"<b>QC</b>: {'Hampel t=%g, ±%d → %s' % (c.qc_threshold, c.qc_window, c.qc_action) if c.qc_enabled else '—'}",
                 f"<b>{tr('Ratios')}</b>: {', '.join(c.ratios)}",
                 f"<b>{tr('Gridding')}</b>: {gridding.METHODS[c.grid_method]}, {tr('cell')} {c.cell:g} m, "
                 f"{tr('blanking')} {c.blank:g} m",
                 f"<b>{tr('Geological map')}</b>: {pl.MODELS[c.model]}, {tr('legacy scale')} "
                 f"{'1:%s' % format(int(c.map_scale), ',') if c.map_scale else tr('unknown')}, {pl.FUSION[c.fusion]}",
                 f"<b>{tr('Validation')}</b>: {tr('spatial CV, comparison with the legacy map')}"
                 + (f", {tr('check points')} {self.pts.layer().name}" if c.checkpoint_field else "")]
        self.summary_view.setText("<br>".join(lines))

    def run(self):
        err = self._check_inputs()
        if err:
            self.run_msg.setText(err)
            return
        if not self.store.project_path:
            self.run_msg.setText(tr("Create or open a project first."))
            return
        cfg = self.config()
        sl = self.survey.layer()
        df = sl.frame()
        crs = sl.crs
        geology = self.geology.layer().gdf
        dem = (self.dem.layer().data, self.dem.layer().grid) if cfg.use_dem else None
        extra = {}
        for n in cfg.extra_features:
            l = self.store.by_name(n)
            if isinstance(l, RasterLayer):
                extra[n] = (l.data, l.grid)
        existing = {}
        for c in cfg.reuse_grids:
            l = self.store.by_name(c)
            if isinstance(l, RasterLayer):
                existing[c] = (l.data, l.grid)
        pts = self.pts.layer().gdf if (self.pts.layer() is not None and cfg.checkpoint_field) else None
        faults = self.faults.layer().gdf.copy() if self.faults.layer() is not None else None
        folder = os.path.join(project.project_dir(self.store), project.RESULTS_DIR,
                              project.safe_name(self.session.text(), 60) or "auto")
        os.makedirs(folder, exist_ok=True)
        self.run_btn.setEnabled(False)
        self.pbar.setVisible(True)
        self.pbar.setValue(0)

        def job(progress):
            def prog(p, m=""):
                progress(p, m)
            return auto.run(cfg, df, crs, geology, dem, extra, existing, pts, progress=prog, faults=faults)

        task = self.win.run_task(job, lambda res: self._done(res, folder, sl), tr("Automated workflow"))
        task.progressed.connect(lambda p, m: (self.pbar.setValue(p), self.run_msg.setText(m)))
        task.failed.connect(lambda *_: self.run_btn.setEnabled(True))

    def _done(self, out, folder, survey_layer):
        win = self.win
        self.pbar.setValue(100)
        sub = lambda g: os.path.join(folder, g)                     # noqa: E731
        # survey with the new columns (QC, ratios, terrain covariates, flags)
        survey_layer.update_columns(out["survey"])
        survey_layer.save(os.path.join(folder, "survey_processed.gpkg"))
        win.survey_updated(survey_layer, tr("Survey updated by the automated workflow"))
        for name, r in out["rasters"].items():
            os.makedirs(sub(r["group"]), exist_ok=True)
            lyr = win.add_result_raster(name, r["data"], r["grid"], folder=sub(r["group"]), cmap=r.get("cmap"),
                                        categorical=r.get("categorical", False), class_table=r.get("class_table"),
                                        description=tr("automated workflow"), visible=r.get("visible", False))
        geomap = None
        for name, (gdf, group) in out["vectors"].items():
            os.makedirs(sub(group), exist_ok=True)
            lyr = win.add_result_vector(name, gdf, folder=sub(group), visible=(name == "geomap"))
            if name == "geomap":
                geomap = lyr
        if geomap is not None:
            from core import symbology as sym
            cats = sym.build_categories(geomap.gdf["unit"].astype(str).to_numpy(), "unique", cmap="tab20")
            for c in cats:
                c["edgecolor"] = "#303030"
            geomap.renderer = "categorized"
            geomap.categorized = dict(field="unit", method="unique", cmap="tab20", classes=cats)
            win.store.notify(geomap)
            win.store.set_active(geomap)
        with open(os.path.join(folder, "session_config.json"), "w", encoding="utf-8") as fh:
            json.dump(out["config"], fh, indent=2, default=str)
        figures = self._figures(out)
        text = "\n".join([f"Session folder: {folder}", ""] + out["log"])
        win.show_report(tr("Automated workflow — results"), out["summary"], out["tables"], figures, folder, text)
        project.save_project(self.store)
        win._update_title()
        s = out["summary"]
        self.run_msg.setText(tr("Done in {t:.0f} s — {n} polygons, spatial-CV accuracy {a:.2f}, {c:.0%} of the area "
                                "changed. Results: {f}", t=s.get("seconds_total", 0),
                                n=len(out["vectors"]["geomap"][0]), a=s.get("ml_cv_spatial_overall_accuracy", 0),
                                c=s.get("ml_changed_fraction", 0), f=folder))
        log.info(self.run_msg.text())
        self.run_btn.setEnabled(True)
        win.canvas.zoom_full()

    @staticmethod
    def _figures(out):
        from matplotlib.figure import Figure
        figs = {}
        t = out["tables"].get("05_feature_importance")
        if t is not None and len(t):
            fig = Figure(figsize=(6, 4), tight_layout=True)
            ax = fig.add_subplot(111)
            tt = t.head(20).iloc[::-1]
            ax.barh(tt["feature"], tt["importance"], color=theme.ACCENT)
            ax.set_title(tr("Feature importance"))
            figs["feature_importance"] = fig
        s = out["summary"]
        keys = [("ml_cv_random_overall_accuracy", "random CV"), ("ml_cv_spatial_overall_accuracy", "spatial CV"),
                ("points_refined_overall_accuracy", "check points: refined"),
                ("points_legacy_overall_accuracy", "check points: legacy")]
        vals = [(lab, s[k]) for k, lab in keys if k in s and s[k] == s[k]]
        if vals:
            fig = Figure(figsize=(6, 3.2), tight_layout=True)
            ax = fig.add_subplot(111)
            ax.bar([v[0] for v in vals], [v[1] for v in vals], color=theme.SERIES[:len(vals)])
            ax.set_ylim(0, 1)
            ax.set_ylabel(tr("overall accuracy"))
            ax.set_title(tr("Accuracy"))
            figs["accuracy"] = fig
        return figs
