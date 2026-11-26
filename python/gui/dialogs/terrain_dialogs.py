"""DEM dialogs: terrain derivatives (+ sampling rasters / polygon attributes at survey points) and DEM-based
correction of radiometric data (diagnostics, terrain regression, terrain-geometry correction, U excess / mobility).

See docs/basis/04_dem_correction.md for the methods.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                             QLineEdit, QPushButton, QTabWidget, QVBoxLayout, QWidget)

from core import project
from core.layers import RasterLayer, SurveyLayer
from gamma import dem_correction as dc
from gamma import terrain
from gamma.gridding import sample_raster
from gui.widgets import (BaseDialog, CheckList, ColumnCombo, LayerCombo, combo, form_row, hint, ispin, make_table,
                         spin)
from i18n import tr
from utils.raster_tools import Grid, align_to_grid

log = logging.getLogger("gamma")

DERIV_CMAPS = {"slope": "magma", "aspect": "twilight", "hillshade": "gray", "curv_profile": "RdBu_r",
               "curv_plan": "RdBu_r", "curvature": "RdBu_r", "tpi": "RdBu_r", "tri": "magma", "twi": "Blues",
               "flowacc": "Blues", "valley": "YlGnBu"}


def _text_columns(frame) -> List[str]:
    return [c for c in frame.columns if c not in ("geometry", "line") and not pd.api.types.is_numeric_dtype(frame[c])]


def _unit_combo(frame=None) -> QComboBox:
    cb = QComboBox()
    _fill_unit_combo(cb, frame)
    return cb


def _fill_unit_combo(cb: QComboBox, frame):
    cur = cb.currentData()
    cb.clear()
    cb.addItem(tr("— none —"), None)
    if frame is not None:
        for c in _text_columns(frame):
            cb.addItem(c, c)
    i = cb.findData(cur if cur else "unit")
    if i >= 0:
        cb.setCurrentIndex(i)


def _dem_default(cb: LayerCombo):
    for i in range(cb.count()):
        if "dem" in cb.itemText(i).lower() or "elev" in cb.itemText(i).lower():
            cb.setCurrentIndex(i)
            return


# ============================================================================================ derivatives
class TerrainDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("DEM derivatives / sample to survey points"),
                         tr("Terrain attributes for the DEM correction and as covariates of the geological mapping "
                            "(slope, curvature, topographic position, wetness, valley-bottom index), and sampling of "
                            "rasters and polygon attributes (e.g. the geological unit) at the survey points."), win,
                         ok_text=tr("Run"))
        self.win = win
        self.labels = {v: k for k, v in terrain.DERIVATIVES.items()}

        self.g1 = QGroupBox(tr("Compute DEM derivatives"))
        self.g1.setCheckable(True)
        f = QFormLayout(self.g1)
        self.dem = LayerCombo(win.store, "raster", predicate=lambda l: not l.categorical)
        _dem_default(self.dem)
        f.addRow(tr("DEM"), self.dem)
        self.which = CheckList(list(terrain.DERIVATIVES.values()),
                               [terrain.DERIVATIVES[k] for k in ("slope", "tpi", "twi", "valley", "curvature")],
                               height=170)
        f.addRow(tr("Derivatives"), self.which)
        self.tpi_r = spin(300.0, 1, 1e5, 0, 50, " m")
        form_row(f, tr("TPI radius"), self.tpi_r, tr("Neighbourhood radius of the topographic position index"))
        self.resample = QCheckBox(tr("Resample the DEM to a coarser cell size first"))
        f.addRow("", self.resample)
        self.cell = spin(50.0, 0.1, 1e5, 1, 5, "")
        f.addRow(tr("Cell size"), self.cell)
        self.cells_info = hint("")
        f.addRow("", self.cells_info)
        self.body.addWidget(self.g1)

        self.g2 = QGroupBox(tr("Sample at survey points (new survey columns)"))
        self.g2.setCheckable(True)
        f2 = QFormLayout(self.g2)
        self.survey = LayerCombo(win.store, "survey")
        f2.addRow(tr("Survey"), self.survey)
        self.sample_new = QCheckBox(tr("Sample the new derivatives (columns slope, twi, …)"))
        self.sample_new.setChecked(True)
        f2.addRow("", self.sample_new)
        self.rasters = CheckList([l.name for l in win.store.rasters() if not l.categorical],
                                 [l.name for l in win.store.rasters() if "dem" in l.name.lower()], height=110)
        f2.addRow(tr("Existing rasters"), self.rasters)
        self.poly = LayerCombo(win.store, "polygon", allow_none=True)
        f2.addRow(tr("Polygon layer"), self.poly)
        self.field = ColumnCombo(numeric=False, allow_none=True)
        form_row(f2, tr("Attribute"), self.field, tr("e.g. the unit / lithology field of the geological map — "
                                                    "copied to each point inside a polygon"))
        self.body.addWidget(self.g2)
        if not win.store.surveys():
            self.g2.setChecked(False)
        self.dem.currentIndexChanged.connect(self._dem_changed)
        self.resample.toggled.connect(self._dem_changed)
        self.cell.valueChanged.connect(self._dem_changed)
        self.poly.currentIndexChanged.connect(self._poly_changed)
        self._dem_changed()
        self._poly_changed()
        self.resize(640, 820)

    def _poly_changed(self):
        lyr = self.poly.layer()
        self.field.set_frame(lyr.gdf if lyr is not None else None)
        for i in range(self.field.count()):
            if str(self.field.itemData(i) or "").lower() in ("unit", "lithgrp", "lithology", "unit_name", "lith"):
                self.field.setCurrentIndex(i)
                break

    def _target_grid(self) -> Optional[Grid]:
        lyr = self.dem.layer()
        if lyr is None:
            return None
        if not self.resample.isChecked():
            return lyr.grid
        l, b, r, t = lyr.grid.bounds
        return Grid.from_bounds(l, b, r, t, self.cell.value(), crs=lyr.grid.crs, snap=True)

    def _dem_changed(self):
        lyr = self.dem.layer()
        self.cell.setEnabled(self.resample.isChecked())
        if lyr is None:
            self.cells_info.setText(tr("No raster available — add a DEM first (Data ▸ Add raster)."))
            return
        if not self.resample.isChecked():
            self.cell.blockSignals(True)
            self.cell.setValue(float(lyr.grid.res[0]))
            self.cell.blockSignals(False)
        g = self._target_grid()
        n = g.width * g.height
        warn = tr(" — flow accumulation (TWI) on more than 4 million cells is slow; consider resampling") \
            if n > 4_000_000 else ""
        self.cells_info.setText(tr("{w} × {h} = {n:,} cells", w=g.width, h=g.height, n=n) + warn)

    def validate(self) -> Optional[str]:
        if not self.g1.isChecked() and not self.g2.isChecked():
            return tr("Choose at least one of the two tasks.")
        if self.g1.isChecked() and (self.dem.layer() is None or not self.which.checked()):
            return tr("Choose the DEM and at least one derivative.")
        if self.g2.isChecked():
            if not isinstance(self.survey.layer(), SurveyLayer):
                return tr("Choose a survey layer.")
            if not (self.rasters.checked() or (self.g1.isChecked() and self.sample_new.isChecked())
                    or (self.poly.layer() is not None and self.field.column())):
                return tr("Nothing to sample: choose rasters or a polygon layer and attribute.")
        return None

    def accept(self):
        win = self.win
        do_deriv = self.g1.isChecked()
        do_sample = self.g2.isChecked()
        dem_lyr = self.dem.layer()
        which = [self.labels[t] for t in self.which.checked()] if do_deriv else []
        tpi_r = self.tpi_r.value()
        grid = self._target_grid() if do_deriv else None
        dem_data = None
        if do_deriv:
            dem_data = dem_lyr.data if grid.same_as(dem_lyr.grid) else align_to_grid(dem_lyr.data, dem_lyr.grid, grid,
                                                                                     "average")
        survey = self.survey.layer() if do_sample else None
        xs = ys = None
        if survey is not None:
            xs, ys = survey.gdf.geometry.x.to_numpy(), survey.gdf.geometry.y.to_numpy()
        sample_new = do_sample and do_deriv and self.sample_new.isChecked()
        by_name = {l.name: l for l in win.store.rasters()}
        existing = [(project.safe_name(n), by_name[n].data, by_name[n].grid) for n in (self.rasters.checked()
                                                                                       if do_sample else [])
                    if n in by_name]
        poly = self.poly.layer() if do_sample else None
        field = self.field.column() if poly is not None else None
        poly_gdf = poly.gdf[[field, poly.gdf.geometry.name]].copy() if poly is not None and field else None
        pts = survey.gdf[[survey.gdf.geometry.name]].copy() if survey is not None else None
        _run_id, folder = win.new_run("terrain") if do_deriv else (None, None)
        dem_name = dem_lyr.name if dem_lyr is not None else "dem"

        def job(progress):
            out = dict(derivs={}, cols={})
            if do_deriv:
                z = np.ma.filled(np.ma.asarray(dem_data, float), np.nan)
                out["derivs"] = terrain.derivatives(z, float(grid.res[0]), which, tpi_radius=tpi_r,
                                                    progress=lambda p, m: progress(int(0.8 * p), m))
            if survey is not None:
                progress(85, tr("sampling"))
                if sample_new:
                    for k, a in out["derivs"].items():
                        out["cols"][k] = sample_raster(a, grid, xs, ys)
                for n, data, g in existing:
                    out["cols"][n] = sample_raster(data, g, xs, ys)
                if poly_gdf is not None:
                    import geopandas as gpd
                    pg = poly_gdf
                    if pg.crs is not None and pts.crs is not None and pg.crs != pts.crs:
                        pg = pg.to_crs(pts.crs)
                    j = gpd.sjoin(pts, pg, how="left", predicate="within")
                    j = j[~j.index.duplicated(keep="first")]
                    vals = j[field].reindex(pts.index)
                    out["cols"]["__poly__"] = vals.where(vals.notna(), None).astype(object).to_numpy()
            return out

        def done(out):
            for k, a in out["derivs"].items():
                win.add_result_raster(f"{dem_name}_{k}", np.ma.masked_invalid(a), grid, folder=folder,
                                      cmap=DERIV_CMAPS.get(k, "viridis"),
                                      description=tr("{what} of {dem}", what=terrain.DERIVATIVES.get(k, k),
                                                     dem=dem_name), visible=False)
            if survey is not None and out["cols"]:
                df = survey.frame()
                names = []
                for k, v in out["cols"].items():
                    col = k
                    if k == "__poly__":
                        col = field if field not in ("number", "x", "y", "z", "TC", "U", "Th", "K", "line") \
                            else f"{field}_geo"
                        v = np.array([None if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x)
                                      for x in v], dtype=object)
                    df[col] = v
                    names.append(col)
                survey.update_columns(df)
                win.survey_updated(survey, tr("{layer}: sampled columns {cols}", layer=survey.name,
                                              cols=", ".join(names)))
        win.run_task(job, done, tr("DEM derivatives"))
        super().accept()


# ============================================================================================ DEM correction
class DemCorrectionDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("DEM / terrain correction"),
                         tr("Uranium (and to a lesser degree K) is mobile; valley bottoms, hollows and wet ground can "
                            "show false anomalies, and the detector geometry over rugged terrain changes count "
                            "rates. 1 Diagnose terrain effects · 2 remove them statistically (keeping unit levels) · "
                            "3 correct the terrain geometry physically · 4 flag U excess in wet landscape "
                            "positions."), win, ok_text=tr("Close"))
        self.win = win
        self.buttons.button(QDialogButtonBox.Cancel).hide()
        top = QFormLayout()
        self.survey = LayerCombo(win.store, "survey")
        top.addRow(tr("Survey"), self.survey)
        self.body.addLayout(top)
        self.need = hint(tr("Terrain covariates come from survey columns — create them first with Process ▸ DEM "
                            "derivatives / sample to points (e.g. twi, tpi, slope, valley)."))
        self.body.addWidget(self.need)
        self.tabs = QTabWidget()
        self.body.addWidget(self.tabs, 1)
        self._build_diag()
        self._build_regression()
        self._build_geometry()
        self._build_excess()
        self.survey.currentIndexChanged.connect(self._survey_changed)
        self._survey_changed()
        self.resize(860, 760)

    # ------------------------------------------------------------------ helpers
    def _frame(self):
        lyr = self.survey.layer()
        return lyr.gdf if isinstance(lyr, SurveyLayer) else None

    def _channels(self) -> List[str]:
        lyr = self.survey.layer()
        return lyr.channels() if isinstance(lyr, SurveyLayer) else []

    def _covariates(self) -> List[str]:
        lyr = self.survey.layer()
        if not isinstance(lyr, SurveyLayer):
            return []
        ch = set(lyr.channels())
        skip = ch | {"number"}
        return [c for c in lyr.numeric_columns() if c not in skip and not c.startswith(("out_", "U_mob"))
                and not c.endswith(("_orig", "_dc", "_tc"))]

    @staticmethod
    def _default_cov(cols: List[str]) -> List[str]:
        pref = ("twi", "tpi", "valley", "slope", "curvature", "flowacc")
        return [c for c in cols if c.lower() in pref or any(c.lower().endswith("_" + p) for p in pref)]

    def _survey_changed(self):
        frame = self._frame()
        ch = self._channels()
        cov = self._covariates()
        dcov = self._default_cov(cov)
        self.need.setVisible(not dcov)
        self.d_ch.set_items(ch, ch)
        self.d_cov.set_items(cov, dcov)
        _fill_unit_combo(self.d_unit, frame)
        self.r_ch.set_items(ch, [c for c in ("U",) if c in ch])
        self.r_cov.set_items(cov, dcov)
        _fill_unit_combo(self.r_unit, frame)
        self.g_ch.set_items(ch, ch)
        self.g_z.set_frame(frame, "z")
        self.e_u.set_frame(frame, "U")
        self.e_th.set_frame(frame, "Th")
        _fill_unit_combo(self.e_unit, frame)
        wet = next((c for c in cov if c.lower() in ("twi", "valley")), None)
        self.e_wet.set_frame(frame, wet)

    def _run_button(self, lay, text, slot):
        row = QHBoxLayout()
        row.addStretch(1)
        b = QPushButton(text)
        b.setProperty("primary", True)
        b.clicked.connect(slot)
        row.addWidget(b)
        lay.addLayout(row)
        return b

    # ------------------------------------------------------------------ 1 diagnostics
    def _build_diag(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.d_ch = CheckList(height=90)
        f.addRow(tr("Channels"), self.d_ch)
        self.d_cov = CheckList(height=110)
        f.addRow(tr("Terrain covariates"), self.d_cov)
        self.d_unit = _unit_combo()
        form_row(f, tr("Geological unit column"), self.d_unit,
                 tr("Values are compared with the median of their unit, so lithological differences do not show "
                    "up as terrain effects"))
        lay.addLayout(f)
        lay.addWidget(hint(tr("Spearman correlation of within-unit anomalies with each terrain covariate. |ρ| above "
                              "≈ 0.2–0.3 (e.g. U increasing with TWI or decreasing with TPI) indicates a terrain / "
                              "moisture effect worth correcting.")))
        self.d_table_holder = QVBoxLayout()
        lay.addLayout(self.d_table_holder, 1)
        self._run_button(lay, tr("Compute correlations"), self.run_diag)
        self.tabs.addTab(w, tr("1 Diagnostics"))

    def run_diag(self):
        lyr = self.survey.layer()
        ch, cov = self.d_ch.checked(), self.d_cov.checked()
        if not isinstance(lyr, SurveyLayer) or not ch or not cov:
            return self.win.error(tr("Diagnostics"), tr("Choose channels and terrain covariates."))
        df = lyr.frame()
        unit = self.d_unit.currentData()

        def done(tbl):
            while self.d_table_holder.count():
                it = self.d_table_holder.takeAt(0)
                if it.widget():
                    it.widget().deleteLater()
            self.d_table_holder.addWidget(make_table(tbl.round(3), float_fmt="{:.3f}"))
            self.last_diag = tbl
            log.info(tr("Terrain diagnostics of {layer}:\n{table}", layer=lyr.name, table=tbl.round(3).to_string()))
        self.win.run_task(lambda progress: dc.residual_correlations(df, ch, cov, unit), done, tr("Diagnostics"))

    # ------------------------------------------------------------------ 2 regression
    def _build_regression(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.r_ch = CheckList(height=90)
        f.addRow(tr("Channels"), self.r_ch)
        self.r_cov = CheckList(height=110)
        f.addRow(tr("Terrain covariates"), self.r_cov)
        self.r_unit = _unit_combo()
        form_row(f, tr("Geological unit column (ANCOVA)"), self.r_unit,
                 tr("With a unit column the model is log X ~ unit + β·terrain: unit levels are kept, only the "
                    "within-unit terrain trend is removed. Without it, real lithological contrasts between units of "
                    "different topography may be removed."))
        self.r_log = QCheckBox(tr("Log scale (multiplicative correction)"))
        self.r_log.setChecked(True)
        self.r_robust = QCheckBox(tr("Robust (Huber) regression"))
        self.r_robust.setChecked(True)
        f.addRow("", self.r_log)
        f.addRow("", self.r_robust)
        self.r_suffix = QLineEdit("_dc")
        f.addRow(tr("Column suffix"), self.r_suffix)
        lay.addLayout(f)
        lay.addWidget(hint(tr("corrected = X · 10^(−β·(t − t̄)) — the value the point would have at the mean terrain "
                              "position of the survey.")))
        lay.addStretch(1)
        self._run_button(lay, tr("Run terrain regression"), self.run_regression)
        self.tabs.addTab(w, tr("2 Terrain regression"))

    def run_regression(self):
        win = self.win
        lyr = self.survey.layer()
        ch, cov = self.r_ch.checked(), self.r_cov.checked()
        if not isinstance(lyr, SurveyLayer) or not ch or not cov:
            return win.error(tr("Terrain regression"), tr("Choose channels and terrain covariates."))
        df = lyr.frame()
        unit = self.r_unit.currentData()
        log_, robust, suffix = self.r_log.isChecked(), self.r_robust.isChecked(), self.r_suffix.text().strip() or "_dc"
        _run_id, folder = win.new_run("terrain_regression")

        def job(progress):
            res = {}
            for i, c in enumerate(ch):
                progress(int(100 * i / len(ch)), c)
                res[c] = dc.terrain_regression(df, c, cov, unit=unit, log=log_, robust=robust, suffix=suffix)
            return res

        def done(res):
            d = lyr.frame()
            summary, tables = {}, {}
            for c, r in res.items():
                d[c + suffix] = r["corrected"]
                summary[f"{c}: R² total"] = round(r["r2_total"], 4)
                summary[f"{c}: R² terrain (after units)"] = round(r["r2_terrain"], 4)
                summary[f"{c}: n"] = r["n"]
                tables[f"{c}_coefficients"] = r["coef"]
            lyr.update_columns(d)
            last = list(res)[-1] + suffix
            lyr.set_graduated(last)
            win.survey_updated(lyr, tr("{layer}: terrain-corrected columns {cols}", layer=lyr.name,
                                       cols=", ".join(c + suffix for c in res)))
            summary["covariates"] = ", ".join(cov)
            summary["unit column"] = unit or tr("none (pooled)")
            summary["scale"] = "log10" if log_ else "linear"
            win.show_report(tr("Terrain regression"), summary, tables, folder=folder)
        win.run_task(job, done, tr("Terrain regression"))

    # ------------------------------------------------------------------ 3 geometry
    def _build_geometry(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.g_dem = LayerCombo(self.win.store, "raster", predicate=lambda l: not l.categorical)
        _dem_default(self.g_dem)
        f.addRow(tr("DEM"), self.g_dem)
        self.g_mode = combo({"ground": "Constant height above the DEM (ground / car-borne survey or nominal flying "
                                       "height)", "column": "Sensor altitude from a column (absolute elevation)"},
                            "ground")
        f.addRow(tr("Sensor height"), self.g_mode)
        self.g_h = spin(1.0, 0.1, 1000, 1, 1.0, " m")
        f.addRow(tr("Height above ground"), self.g_h)
        self.g_z = ColumnCombo()
        f.addRow(tr("Sensor altitude column"), self.g_z)
        self.g_ch = CheckList(height=90)
        f.addRow(tr("Channels"), self.g_ch)
        self.g_mu: Dict[str, QWidget] = {}
        murow = QHBoxLayout()
        for c in ("K", "U", "Th", "TC"):
            s = spin(dc.MU_AIR[c], 0.0001, 0.05, 4, 0.0005)
            s.setToolTip(tr("Linear attenuation coefficient of air (1/m) for {c}", c=c))
            murow.addWidget(QLabel(c))
            murow.addWidget(s)
            self.g_mu[c] = s
        f.addRow(tr("μ air (1/m)"), murow)
        self.g_r = spin(600.0, 30, 5000, 0, 50, " m")
        form_row(f, tr("Integration radius"), self.g_r, tr("DEM cells within this horizontal distance are integrated"))
        lay.addLayout(f)
        lay.addWidget(hint(tr("F = Φ_terrain / Φ_flat: solid angle of the ground seen by the detector weighted by "
                              "exp(−μr), relative to flat ground at the same height. F > 1 in valleys (too high "
                              "counts), F < 1 over ridges. Corrected = observed / F. The near field (< 1.5 DEM cells) "
                              "is treated as flat, so for ground surveys only terrain features larger than the DEM "
                              "resolution are corrected.")))
        lay.addStretch(1)
        self._run_button(lay, tr("Compute terrain-geometry correction"), self.run_geometry)
        self.g_mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        self.tabs.addTab(w, tr("3 Terrain geometry"))

    def _mode_changed(self):
        col = self.g_mode.currentData() == "column"
        self.g_z.setEnabled(col)
        self.g_h.setEnabled(not col)

    def run_geometry(self):
        win = self.win
        lyr = self.survey.layer()
        dem = self.g_dem.layer()
        ch = self.g_ch.checked()
        if not isinstance(lyr, SurveyLayer) or dem is None or not ch:
            return win.error(tr("Terrain geometry"), tr("Choose the survey, the DEM and at least one channel."))
        df = lyr.frame()
        x, y = lyr.gdf.geometry.x.to_numpy(), lyr.gdf.geometry.y.to_numpy()
        dem_data = np.ma.filled(np.ma.asarray(dem.data, float), np.nan)
        grid = dem.grid
        mode = self.g_mode.currentData()
        h = self.g_h.value()
        zcol = self.g_z.column()
        mus = {c: self.g_mu[c].value() if c in self.g_mu else dc.MU_AIR.get(c, 0.006) for c in ch}
        radius = self.g_r.value()
        if mode == "column" and not zcol:
            return win.error(tr("Terrain geometry"), tr("Choose the sensor altitude column."))

        def job(progress):
            if mode == "column":
                zs = pd.to_numeric(df[zcol], errors="coerce").to_numpy(float)
            else:
                zs = sample_raster(dem_data, grid, x, y) + h
            factors = {}
            uniq = sorted(set(mus.values()))
            for i, mu in enumerate(uniq):
                def sub(p, m="", i=i):
                    progress(int(100 * (i + p / 100) / len(uniq)), m)
                factors[mu] = dc.geometry_factor(x, y, zs, dem_data, grid, mu=mu, radius=radius, progress=sub)
            return {c: factors[mus[c]] for c in ch}

        def done(res):
            d = lyr.frame()
            for c, F in res.items():
                Fv = np.where((F > 0.2) & (F < 5), F, np.nan)
                d[f"terrain_F_{c}"] = F
                d[f"{c}_tc"] = d[c].to_numpy(float) / Fv
            lyr.update_columns(d)
            lyr.set_graduated(f"terrain_F_{ch[0]}", cmap="RdBu_r")
            Fall = np.concatenate([v[np.isfinite(v)] for v in res.values()])
            win.survey_updated(lyr, tr("{layer}: terrain-geometry factor F {lo} … {hi} (median {md}); corrected "
                                       "columns {cols}", layer=lyr.name, lo=f"{np.min(Fall):.3f}",
                                       hi=f"{np.max(Fall):.3f}", md=f"{np.median(Fall):.3f}",
                                       cols=", ".join(f"{c}_tc" for c in res)))
        win.run_task(job, done, tr("Terrain-geometry correction"))

    # ------------------------------------------------------------------ 4 U excess
    def _build_excess(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.e_u = ColumnCombo()
        self.e_th = ColumnCombo()
        f.addRow(tr("Uranium (eU)"), self.e_u)
        f.addRow(tr("Thorium (eTh)"), self.e_th)
        self.e_unit = _unit_combo()
        form_row(f, tr("Geological unit column"), self.e_unit, tr("U expected from Th is estimated per unit"))
        self.e_method = combo({"regression": "Robust regression U = a + b·Th (Theil–Sen)",
                               "ratio": "Mean U/Th ratio × Th"}, "regression")
        f.addRow(tr("Expected U"), self.e_method)
        self.e_wet = ColumnCombo()
        form_row(f, tr("Wetness / valley column"), self.e_wet,
                 tr("TWI or valley-bottom index sampled at the points (Process ▸ DEM derivatives)"))
        self.e_z = spin(2.0, 0.5, 10, 1, 0.5)
        form_row(f, tr("U excess threshold (robust z)"), self.e_z)
        self.e_q = spin(0.75, 0.5, 0.99, 2, 0.05)
        form_row(f, tr("Wet position = above quantile"), self.e_q)
        lay.addLayout(f)
        lay.addWidget(hint(tr("Columns: U_excess = U − U_expected(Th); U_mob_flag = 1 U excess in a wet / valley "
                              "position (possible secondary, mobile-U or radon anomaly), 2 U excess elsewhere "
                              "(candidate primary source), 0 none.")))
        lay.addStretch(1)
        self._run_button(lay, tr("Compute U excess and flags"), self.run_excess)
        self.tabs.addTab(w, tr("4 U excess / mobility"))

    def run_excess(self):
        win = self.win
        lyr = self.survey.layer()
        u, th, wet = self.e_u.column(), self.e_th.column(), self.e_wet.column()
        if not isinstance(lyr, SurveyLayer) or not u or not th or not wet:
            return win.error(tr("U excess"), tr("Choose U, Th and the wetness / valley column."))
        df = lyr.frame()
        unit = self.e_unit.currentData()
        method = self.e_method.currentData()
        zt, q = self.e_z.value(), self.e_q.value()

        def job(progress):
            progress(20, "U excess")
            ex = dc.u_excess(df, u, th, unit=unit, method=method)
            flag = dc.mobility_flag(ex, df[wet].to_numpy(float), zt, q)
            return ex, flag

        def done(res):
            ex, flag = res
            d = lyr.frame()
            d["U_excess"] = ex
            d["U_mob_flag"] = flag
            lyr.update_columns(d)
            lyr.set_graduated("U_excess", cmap="RdBu_r")
            n = np.bincount(flag.astype(int), minlength=3)
            win.survey_updated(lyr, tr("{layer}: U excess computed; flags — {a} points U excess in wet / valley "
                                       "positions (possible false anomalies), {b} elsewhere (candidate primary), "
                                       "{c} none", layer=lyr.name, a=int(n[1]), b=int(n[2]), c=int(n[0])))
        win.run_task(job, done, tr("U excess / mobility"))
