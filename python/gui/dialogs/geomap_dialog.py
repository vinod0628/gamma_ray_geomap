"""ML geological map generation: refine a legacy geological map with gamma-ray, DEM and other rasters.

The result is a polygon Shapefile (results/geomap_<time>/geomap.shp) with, per polygon: unit, area, mean class
probability, entropy, share inside the area of applicability, the legacy unit and a 'changed' flag — plus the
class / probability / entropy / change / AOA rasters, the training points and a validation report.
See docs/basis/06_ml_geological_mapping.md and gamma/mapping/pipeline.py.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                             QWidget)

from core.layers import RasterLayer
from gamma.mapping import pipeline as pl
from gui.dialogs.analysis_dialogs import heatmap, load_rasters, new_figure
from gui import theme
from gui.widgets import (BaseDialog, CheckList, ColumnCombo, LayerCombo, combo, form_row, hint, ispin,
                         pick_layer, spin)
from i18n import tr

log = logging.getLogger("gamma")
_RECOMMENDED = ("k", "th", "u", "tc", "dose", "ratio", "_k", "_th", "_u", "dem", "slope", "tpi", "twi", "curv",
                "valley", "pc", "kd", "ud", "mag")


def _recommended(name: str) -> bool:
    n = name.lower()
    if n.startswith(("geomap", "cluster", "pca_", "validation")):
        return False
    return any(t in n for t in _RECOMMENDED)


class GeoMapDialog(BaseDialog):
    def __init__(self, win):
        super().__init__(tr("ML geological map generation"),
                         tr("Learns the radiometric / terrain signature of every unit of the existing geological map "
                            "away from its contacts, predicts every cell, keeps the legacy unit where the model is "
                            "not confident (or outside its area of applicability), cleans the result to the "
                            "minimum mapping unit and writes polygons."), win, ok_text=tr("Run"))
        self.win = win
        st = win.store
        # ---------------------------------------------------------------- inputs
        g = QGroupBox(tr("Inputs"))
        f = QFormLayout(g)
        self.geology = form_row(f, tr("Original (preliminary) geological map"), LayerCombo(st, "polygon"))
        pick_layer(self.geology)
        self.field = ColumnCombo(None, numeric=False)
        form_row(f, tr("Unit field"), self.field, tr("Text field with the unit / lithology names. A simplified "
                                                    "lithological grouping (e.g. LITHGRP) is usually better than "
                                                    "dozens of formal units."))
        self.unit_info = hint("")
        f.addRow(self.unit_info)
        self.cover = CheckList(height=70)
        form_row(f, tr("Cover units (Q3–Q4 sediments …)"), self.cover,
                 tr("Superficial units of the original map (Quaternary sediments, regolith …). They are not used as "
                    "rock classes; the bedrock below them is predicted from the survey and assigned where the model is "
                    "confident, otherwise the cover is kept. Detected by name — check / uncheck as needed."))
        self.mask = form_row(f, tr("Mask (optional)"), LayerCombo(st, "polygon", allow_none=True),
                             tr("Only cells inside these polygons are classified (e.g. survey outline, land)"))
        self.faults = form_row(f, tr("Fault traces (optional)"), LayerCombo(st, "line", allow_none=True),
                               tr("Mapped faults as evidence. Not as a fixed binary buffer: a distance-to-fault "
                                  "feature capped at a few positional tolerances (a graded buffer — the model picks "
                                  "the threshold), and faults as barriers of the MRF smoothing (contacts may be "
                                  "sharp and offset across a fault)."))
        for l in st.vectors("line"):
            if "fault" in l.name.lower() and not any(x in l.name.lower() for x in ("answer", "key", "missing", "true",
                                                                         "reference")):
                self.faults.set_layer(l)
                break
        self.ground = form_row(f, tr("Ground survey points (optional)"), LayerCombo(st, "point", allow_none=True),
                               tr("Field observations — fields: type (lithology / contact / fault), unit, unit_b "
                                  "(contact: the other unit), azimuth (strike). Lithology points fix the observed "
                                  "unit and open the original map where it is contradicted (the model decides "
                                  "there); contact points let a displaced contact move to the observed position; "
                                  "fault points away from mapped faults become fault segments. Do not use the "
                                  "validation check points here."))
        for l in st.vectors("point"):
            n_ = l.name.lower()
            if ("ground" in n_ or "field_survey" in n_) and not any(x in n_ for x in ("check", "answer", "true")):
                self.ground.set_layer(l)
                break
        fr = QHBoxLayout()
        self.f_feat = QCheckBox(tr("distance-to-fault feature"))
        self.f_feat.setChecked(True)
        self.f_barrier = QCheckBox(tr("barrier for smoothing"))
        self.f_barrier.setChecked(True)
        self.f_buf = spin(0, 0, 1e5, 0, 50, special=tr("auto"))
        self.f_buf.setToolTip(tr("Positional tolerance of the fault traces (m); the distance feature is capped at "
                                 "4 × this value (≥ 1 km). Auto = the inner buffer."))
        fr.addWidget(self.f_feat)
        fr.addWidget(self.f_barrier)
        fr.addWidget(QLabel(tr("tolerance (m)")))
        fr.addWidget(self.f_buf)
        f.addRow("", fr)
        rasters = [l for l in st.rasters() if not l.categorical]
        from gui.dialogs.evidence_dialog import read_selection
        chosen = read_selection(win)                  # Analysis ▸ Evidence layers: the tested selection
        names = [l.name for l in rasters]
        if chosen and any(n in names for n in chosen):
            pre = [n for n in names if n in chosen]
            # the first checked raster defines the grid: put a selected gamma-ray grid first
            names = pre + [n for n in names if n not in pre]
        else:
            pre = [n for n in names if _recommended(n)]
        self.features = CheckList(names, pre, height=150)
        if chosen:
            self.features.setToolTip(tr("Pre-checked: the layers selected by Analysis ▸ Evidence layers"))
        f.addRow(QLabel(tr("Feature rasters (the first checked raster defines the grid)")))
        f.addRow(self.features)
        # correlation of every grid with the ORIGINAL map: the user sees the values and chooses the evidence layers
        rrow = QHBoxLayout()
        self.rel_btn = QPushButton(theme.icon("mdi6.chart-bar"), tr("Test correlation with the original map"))
        self.rel_btn.setToolTip(tr("For every raster: ε² (Kruskal–Wallis effect size = rank correlation ratio with the "
                                   "units of the original map, inner cells, cover excluded), normalised mutual "
                                   "information and the single-layer accuracy over chance. Grids with low values are "
                                   "not related to the mapped units and lower the accuracy of the ML map."))
        self.rel_btn.clicked.connect(self.test_relevance)
        self.rel_min = spin(pl.Params.evidence_min_eps2, 0.0, 1.0, 3, 0.01)
        self.rel_apply = QPushButton(tr("Check grids with ε² ≥"))
        self.rel_apply.setToolTip(tr("Check the tested grids whose ε² reaches the threshold, uncheck the others "
                                     "(you can still tick / untick any grid by hand)"))
        self.rel_apply.clicked.connect(self.apply_relevance)
        self.rel_apply.setEnabled(False)
        rrow.addWidget(self.rel_btn)
        rrow.addStretch(1)
        rrow.addWidget(self.rel_apply)
        rrow.addWidget(self.rel_min)
        f.addRow(rrow)
        from PyQt5.QtWidgets import QAbstractItemView, QTableWidget
        self.rel_table = QTableWidget(0, 5)
        self.rel_table.setHorizontalHeaderLabels([tr("Grid"), tr("ε² (correlation)"), tr("NMI"),
                                                  tr("accuracy over chance"), tr("coverage")])
        self.rel_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.rel_table.verticalHeader().setVisible(False)
        self.rel_table.horizontalHeader().setStretchLastSection(True)
        self.rel_table.setMinimumHeight(150)
        self.rel_table.setVisible(False)
        f.addRow(self.rel_table)
        self._relevance = {}
        self.grid_info = hint("")
        f.addRow(self.grid_info)
        self.body.addWidget(g)

        cols = QHBoxLayout()
        left, right = QVBoxLayout(), QVBoxLayout()
        cols.addLayout(left)
        cols.addLayout(right)
        self.body.addLayout(cols)
        # ---------------------------------------------------------------- model
        g = QGroupBox(tr("Model"))
        f = QFormLayout(g)
        self.model = form_row(f, tr("Classifier"), combo(pl.MODELS, "rf"),
                              tr("Random Forest is the established default for lithological mapping (Cracknell & "
                                 "Reading 2014; Kuhn et al. 2018)"))
        self.trees = form_row(f, tr("Trees / iterations"), ispin(300, 20, 3000))
        self.texture = form_row(f, tr("Texture window (cells)"), combo([(0, "none"), (3, "3 × 3"), (5, "5 × 5"),
                                                                       (7, "7 × 7")], 0),
                                tr("Adds local mean and standard deviation of every feature"))
        self.context = form_row(f, tr("Spatial context features"),
                                combo([("ss", "Gaussian scale space σ = 1, 2, 4, 8 cells"),
                                       ("ctx", "Moving means 5, 11, 21 cells"), ("none", "none (recommended for gridded line data)")], "none"),
                                tr("Smoothed value, difference of Gaussians, local std and gradient at several scales — "
                                   "the spatial context a geologist uses (Cracknell & Reading 2015)"))
        left.addWidget(g)
        # ---------------------------------------------------------------- training
        g = QGroupBox(tr("Training samples"))
        f = QFormLayout(g)
        self.scale = form_row(f, tr("Legacy map scale 1 :"), spin(0, 0, 5e6, 0, 10000, special=tr("unknown")),
                              tr("Scale of the existing map: sets the default inner buffer (0.5 mm × scale) and the "
                                 "positional uncertainty of its contacts"))
        self.target = form_row(f, tr("Refined map scale 1 :"), spin(0, 0, 5e6, 0, 10000, special=tr("auto")),
                               tr("Scale of the result: sets the minimum mapping unit ((4 mm × scale)²); auto = a map "
                                  "twice as detailed as the legacy map"))
        self.buffer = form_row(f, tr("Inner buffer (m)"), spin(0, 0, 1e5, 0, 50, special=tr("auto")),
                               tr("Cells closer than this to a mapped contact are not used for training"))
        self.max_n = form_row(f, tr("Max samples per unit"), ispin(3000, 50, 100000))
        self.min_n = form_row(f, tr("Min samples per unit"), ispin(30, 3, 10000),
                              tr("Smaller units are not modelled and kept from the legacy map"))
        self.thin = form_row(f, tr("Thinning (cells)"), ispin(2, 1, 50),
                             tr("At most one sample per n × n cells (reduces spatial autocorrelation)"))
        left.addWidget(g)
        # ---------------------------------------------------------------- fusion
        g = QGroupBox(tr("Fusion with the legacy map"))
        f = QFormLayout(g)
        self.fusion = form_row(f, tr("Strategy"), combo(pl.FUSION, "constrained"))
        self.evidence = form_row(f, tr("Original map as evidence"), QCheckBox(tr("recommended")),
                                 tr("Smooth unit-membership layers of the original map are features; the model is "
                                    "trained on randomly displaced copies, so it learns how far to trust the mapped "
                                    "contacts. Best variant in every test case (docs/basis/11)."))
        self.evidence.setChecked(bool(pl.RECOMMENDED["legacy_evidence"]))
        self.calib = form_row(f, tr("Calibrated threshold"), QCheckBox(),
                              tr("Choose the probability threshold from the spatial out-of-fold predictions so that "
                                 "relabelled cells reach the target precision"))
        self.calib.setChecked(True)
        self.precision = form_row(f, tr("Target precision"), spin(0.9, 0.5, 0.99, 2, 0.01))
        self.cand = form_row(f, tr("Candidate radius (m)"), spin(-1, -1, 1e6, 0, 100, special=tr("auto")),
                             tr("A cell may only take units mapped within this distance in the legacy map: contacts "
                                "move, units do not jump (0 = off; auto = 4 × inner buffer)"))
        self.pairlr = form_row(f, tr("Pairwise evidence (LR ≥)"), spin(5.0, 0, 100, 1, 1.0, special=tr("off")),
                               tr("A change from legacy unit A to unit B needs C[B,B] / C[A,B] ≥ this value in the "
                                  "spatial out-of-fold confusion matrix — radiometrically indistinguishable units do "
                                  "not swap"))
        self.pmin = form_row(f, tr("Min probability"), spin(0.5, 0, 1, 2, 0.05))
        self.margin = form_row(f, tr("Min margin (p1 − p2)"), spin(0.15, 0, 1, 2, 0.05))
        self.sigma = form_row(f, tr("Prior σ (m)"), spin(0, 0, 1e5, 0, 50, special=tr("auto")),
                              tr("Soft prior: positional uncertainty of the legacy contacts"))
        self.aoa = form_row(f, tr("Use area of applicability"), QCheckBox(),
                            tr("Meyer & Pebesma (2021): cells whose feature values are unlike the training data keep "
                               "the legacy unit"))
        self.aoa.setChecked(True)
        right.addWidget(g)
        # ---------------------------------------------------------------- validation / cartography
        g = QGroupBox(tr("Validation"))
        f = QFormLayout(g)
        self.block = form_row(f, tr("Spatial CV block (m)"), spin(0, 0, 1e6, 0, 500, special=tr("auto")))
        self.folds = form_row(f, tr("Folds"), ispin(5, 2, 20))
        self.audit = form_row(f, tr("Polygon audit"), QCheckBox(tr("report suspect polygons")),
                              tr("Case 'lithology recorded incorrectly': every polygon is predicted by a model that "
                                 "never saw it; polygons whose survey signature fits another nearby unit are listed "
                                 "(ranked) for field checking"))
        self.audit_apply = form_row(f, "", QCheckBox(tr("relabel the strong tier")),
                                    tr("Relabel polygons with very strong evidence (score ≥ 0.6, ≥ 80 % of the cells, "
                                       "p(recorded) ≤ 0.1) before the contact refinement. Off by default: where units "
                                       "are defined by age rather than lithology, correct polygons can also look like "
                                       "another unit (docs/basis/10)."))
        self.audit_apply.setEnabled(False)
        self.audit.toggled.connect(self.audit_apply.setEnabled)
        right.addWidget(g)
        g = QGroupBox(tr("Cartography"))
        f = QFormLayout(g)
        self.mrf = form_row(f, tr("MRF regularisation β"), spin(1.0, 0, 5, 2, 0.25, special=tr("off")),
                            tr("Potts Markov random field on the class probabilities (replaces the majority filter)"))
        self.majority = form_row(f, tr("Majority filter"), combo([(0, "off"), (3, "3 × 3"), (5, "5 × 5"),
                                                                  (7, "7 × 7")], 3))
        self.minw = form_row(f, tr("Minimum change width (m)"), spin(0, 0, 1e5, 0, 50,
                                                                     special=tr("auto = 1.25 × line spacing")),
                             tr("Changed patches narrower than this are reverted to the original unit: thin slivers "
                                "along contacts are gridding smear below the survey resolution (resolved cover is "
                                "exempt). The single most effective accuracy safeguard in the benchmark."))
        self.mmu = form_row(f, tr("Minimum mapping unit (m²)"), spin(0, 0, 1e9, 0, 10000, special=tr("auto")))
        self.simplify = form_row(f, tr("Simplify tolerance (m)"), spin(0, 0, 1e5, 1, 5, special=tr("auto = 1 cell")))
        self.csmooth = form_row(f, tr("Contact smoothing (m)"), spin(0, 0, 1e5, 0, 50, special=tr("auto = 2 cells")),
                                tr("Smoothing length along the contacts of the output polygons: cell steps disappear "
                                   "and the contacts follow their regional course. Process ▸ Smooth "
                                   "geological contacts re-smooths a finished map with another length."))
        right.addWidget(g)
        self.auto_info = hint("")
        self.body.addWidget(self.auto_info)
        rec = QPushButton(theme.icon("mdi6.star-check-outline"), tr("Recommended settings"))
        rec.setToolTip(tr("Reset the model, fusion and cartography settings to the best variant of the benchmark "
                          "(docs/basis/11_recommended_parameters.md)"))
        rec.clicked.connect(self.apply_recommended)
        row = QHBoxLayout()
        row.addWidget(rec)
        row.addStretch(1)
        self.body.addLayout(row)

        self.geology.currentIndexChanged.connect(self._fill_fields)
        self.field.currentIndexChanged.connect(self._unit_info)
        self.features.list.itemChanged.connect(lambda *_: self._hints())
        for w in (self.scale, self.target, self.buffer, self.mmu):
            w.valueChanged.connect(lambda *_: self._hints())
        self._fill_fields()
        self.apply_recommended()
        self.resize(900, 860)

    # ------------------------------------------------------------------ helpers
    def apply_recommended(self):
        r = pl.RECOMMENDED
        i = self.model.findData(r["model"])
        if i >= 0:
            self.model.setCurrentIndex(i)
        self.trees.setValue(int(r["n_estimators"]))
        self.texture.setCurrentIndex(max(0, self.texture.findData(int(r["texture_window"]))))
        self.context.setCurrentIndex(max(0, self.context.findData("none")))
        self.buffer.setValue(r["buffer_m"])
        self.fusion.setCurrentIndex(max(0, self.fusion.findData(r["fusion"])))
        self.evidence.setChecked(bool(r["legacy_evidence"]))
        self.calib.setChecked(bool(r["auto_threshold"]))
        self.precision.setValue(r["target_precision"])
        self.cand.setValue(r["candidate_radius_m"])
        self.pairlr.setValue(r["pair_lr_min"])
        self.aoa.setChecked(bool(r["use_aoa"]))
        self.mrf.setValue(r["mrf_beta"])
        self.minw.setValue(r["min_change_width_m"])
        self.mmu.setValue(r["mmu_m2"])
        self.simplify.setValue(r["simplify_m"])
        self.csmooth.setValue(r.get("contact_smooth_m", 0.0))
        self.f_feat.setChecked(bool(r["fault_feature"]))
        self.f_barrier.setChecked(bool(r["fault_barrier"]))
        self.audit.setChecked(bool(r["polygon_audit"]))
        self.audit_apply.setChecked(bool(r["audit_apply"]))

    # ------------------------------------------------------------------ evidence correlation
    def _reference_layer(self, layers):
        terrain = ("dem", "slope", "tpi", "twi", "valley", "curv", "aspect", "hillshade", "flowacc", "tri")
        checked = set(self.features.checked())
        for want_checked in (True, False):
            for l in layers:
                if (l.name in checked) == want_checked and not any(t in l.name.lower() for t in terrain):
                    return l
        return layers[0]

    def test_relevance(self):
        """ε², NMI and single-layer accuracy of every raster against the units of the original map."""
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QColor
        from PyQt5.QtWidgets import QApplication, QMessageBox, QTableWidgetItem
        from gamma import validation as val
        from gamma.mapping import evidence as ev
        g = self.geology.layer()
        if g is None or not self.field.column():
            QMessageBox.information(self, self.windowTitle(), tr("Choose the original geological map and its field."))
            return
        by = {l.name: l for l in self.win.store.rasters()}
        layers = [by[self.features.list.item(i).text()] for i in range(self.features.list.count())
                  if self.features.list.item(i).text() in by]
        if not layers:
            return
        ref = self._reference_layer(layers)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            feats, grid = load_rasters([ref] + [l for l in layers if l is not ref])
            geo = g.gdf
            if geo.crs is not None and grid.crs is not None and geo.crs != grid.crs:
                geo = geo.to_crs(grid.crs)
            leg, labels = val.rasterize_classes(geo, self.field.column(), grid)
            cell = float(grid.res[0])
            ls = self._line_spacing()
            inner = pl.inner_labels(leg, max(2.0, 0.5 * ls / cell) if ls else 2.0)
            cov = np.isin(leg, [labels.index(u) for u in self.cover.checked() if u in labels])
            tab, _d = ev.relevance(feats, inner, (inner >= 0) & ~cov)
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        QApplication.restoreOverrideCursor()
        self._relevance = {r["layer"]: r for r in tab.to_dict("records")}
        thr = self.rel_min.value()
        self.rel_table.setRowCount(len(tab))
        for i, r in enumerate(tab.to_dict("records")):
            vals = [r["layer"], f"{r['eps2']:.3f}", f"{r['nmi']:.3f}", f"{r['lift']:+.3f}", f"{r['coverage']:.0%}"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if r["eps2"] < thr:
                    it.setForeground(QColor("#9e9e9e"))
                self.rel_table.setItem(i, j, it)
        self.rel_table.resizeColumnsToContents()
        self.rel_table.setVisible(True)
        self.rel_apply.setEnabled(True)
        for i in range(self.features.list.count()):
            it = self.features.list.item(i)
            r = self._relevance.get(it.text())
            if r:
                it.setToolTip(tr("ε² {e:.3f} · NMI {n:.3f} · accuracy over chance {l:+.3f}", e=r["eps2"], n=r["nmi"],
                                 l=r["lift"]))
        log.info("Correlation of the feature rasters with the original map (ε²): %s",
                 ", ".join(f"{r['layer']} {r['eps2']:.2f}" for r in tab.to_dict("records")))

    def apply_relevance(self):
        """Check the grids with ε² ≥ threshold (the reference gamma-ray grid first: it defines the grid)."""
        from PyQt5.QtCore import Qt
        if not self._relevance:
            return
        thr = self.rel_min.value()
        names = [self.features.list.item(i).text() for i in range(self.features.list.count())]
        old = set(self.features.checked())
        chk = [n for n in names if (self._relevance[n]["eps2"] >= thr if n in self._relevance else n in old)]
        by = {l.name: l for l in self.win.store.rasters()}
        sel_layers = [by[n] for n in chk if n in by]
        if sel_layers:
            ref = self._reference_layer(sel_layers)
            names = [ref.name] + [n for n in names if n != ref.name]
        tips = {self.features.list.item(i).text(): self.features.list.item(i).toolTip()
                for i in range(self.features.list.count())}
        self.features.set_items(names, chk)
        for i in range(self.features.list.count()):
            it = self.features.list.item(i)
            it.setToolTip(tips.get(it.text(), ""))
        self._hints()

    def _fill_fields(self):
        g = self.geology.layer()
        self.field.set_frame(g.gdf if g is not None else None)
        for name in ("LITHGRP", "UNIT", "unit", "LITHOLOGY", "lithology", "LITH"):
            i = self.field.findData(name)
            if i >= 0:
                self.field.setCurrentIndex(i)
                break
        self._unit_info()

    def _unit_info(self):
        g = self.geology.layer()
        fld = self.field.column()
        if g is None or not fld:
            self.unit_info.setText("")
            return
        a = g.gdf.geometry.area / 1e6
        t = a.groupby(g.gdf[fld].astype(str)).sum().sort_values(ascending=False)
        units = sorted(t.index.tolist())
        self.cover.set_items(units, pl.detect_cover_units(units))
        parts = [f"{k[:28]} {v:.1f} km²" for k, v in t.head(12).items()]
        self.unit_info.setText(tr("{n} units: ", n=len(t)) + " · ".join(parts) + (" …" if len(t) > 12 else ""))
        self._hints()

    def _feature_layers(self):
        by = {l.name: l for l in self.win.store.rasters()}
        return [by[n] for n in self.features.checked() if n in by]

    def _cell(self):
        fl = self._feature_layers()
        return float(fl[0].grid.res[0]) if fl else None

    def _hints(self):
        cell = self._cell()
        scale = self.scale.value()
        if cell:
            fl = self._feature_layers()
            g = fl[0].grid
            self.grid_info.setText(tr("Grid: {w} × {h} cells of {c:g} m from '{name}'", w=g.width, h=g.height,
                                      c=cell, name=fl[0].name))
            ls = self._line_spacing()
            buf = self.buffer.value() or (max(2 * cell, 0.0005 * scale) if scale else max(2 * cell, 0.5 * ls))
            mmu = self.mmu.value() or ((0.004 * self.target.value()) ** 2 if self.target.value() else
                                       ((2 * ls) ** 2 if not scale and ls else (0.004 * scale / 2) ** 2))
            self.auto_info.setText(tr("Inner buffer {b:.0f} m · minimum mapping unit {m:,.0f} m² ({c:.0f} cells) · "
                                      "simplify {s:g} m", b=buf, m=mmu, c=mmu / cell ** 2,
                                      s=self.simplify.value() or cell))
        else:
            self.grid_info.setText(tr("Check at least one feature raster."))

    def _line_spacing(self) -> float:
        if getattr(self, "_ls", None) is None:
            self._ls = 0.0
            sv = self.win.store.surveys()
            if sv:
                try:
                    from gamma import survey as gs
                    v = gs.estimate_spacing(sv[0].frame())[0]
                    self._ls = float(v) if v == v else 0.0
                except Exception:  # noqa: BLE001
                    pass
        return self._ls

    def params(self) -> pl.Params:
        return pl.Params(unit_field=self.field.column(), model=self.model.currentData(), n_estimators=self.trees.value(),
                         buffer_m=self.buffer.value(), map_scale=self.scale.value(), max_per_class=self.max_n.value(),
                         min_per_class=self.min_n.value(), thin_cells=self.thin.value(),
                         texture_window=int(self.texture.currentData()), fusion=self.fusion.currentData(),
                         p_min=self.pmin.value(), margin_min=self.margin.value(), prior_sigma_m=self.sigma.value(),
                         use_aoa=self.aoa.isChecked(), cv_block_m=self.block.value(), cv_folds=self.folds.value(),
                         majority_window=int(self.majority.currentData()), mmu_m2=self.mmu.value(),
                         target_scale=self.target.value(), data_resolution_m=self._line_spacing(),
                         scale_space=(1, 2, 4, 8) if self.context.currentData() == "ss" else (),
                         context_scales=(5, 11, 21) if self.context.currentData() == "ctx" else (),
                         auto_threshold=self.calib.isChecked(), target_precision=self.precision.value(),
                         candidate_radius_m=self.cand.value(), mrf_beta=self.mrf.value(),
                         pair_lr_min=self.pairlr.value(), cover_units=tuple(self.cover.checked()),
                         fault_feature=self.f_feat.isChecked(), fault_barrier=self.f_barrier.isChecked(),
                         fault_buffer_m=self.f_buf.value(), polygon_audit=self.audit.isChecked(),
                         audit_apply=self.audit.isChecked() and self.audit_apply.isChecked(),
                         legacy_evidence=self.evidence.isChecked(), min_change_width_m=self.minw.value(),
                         simplify_m=self.simplify.value(), contact_smooth_m=self.csmooth.value())

    def validate(self):
        if self.geology.layer() is None:
            return tr("Choose the legacy geological map (polygon layer).")
        if not self.field.column():
            return tr("Choose the unit field.")
        fl = self._feature_layers()
        if not fl:
            return tr("Check at least one feature raster.")
        g = self.geology.layer()
        if g.gdf.crs is not None and g.gdf.crs.is_geographic:
            return tr("The geological map is in geographic coordinates — use a projected (metric) CRS.")
        if fl[0].grid.crs is not None and fl[0].grid.crs.is_geographic:
            return tr("The feature rasters are in geographic coordinates — use a projected (metric) CRS.")
        return None

    # ------------------------------------------------------------------ run
    def accept(self):
        super().accept()
        params = self.params()
        layers = self._feature_layers()
        geo = self.geology.layer().gdf.copy()
        mask = self.mask.layer()
        mask_gdf = mask.gdf.copy() if mask is not None else None
        fl = self.faults.layer()
        self.faults_name = fl.name if fl is not None else ""
        faults_gdf = fl.gdf.copy() if fl is not None else None
        gl = self.ground.layer()
        self.ground_name = gl.name if gl is not None else ""
        ground_gdf = gl.gdf.copy() if gl is not None else None
        self.job_args = (params, layers, geo, mask_gdf, faults_gdf, ground_gdf)
        self.win.run_task(self.run_job, self.on_done, tr("ML geological map"))

    def run_job(self, progress=None):
        params, layers, geo, mask_gdf, faults_gdf, ground_gdf = self.job_args
        prog = progress or (lambda *_: None)
        prog(1, "loading feature rasters")
        feats, grid = load_rasters(layers)
        if geo.crs is not None and grid.crs is not None and geo.crs != grid.crs:
            geo = geo.to_crs(grid.crs)
        geo = geo[geo.geometry.notna() & ~geo.geometry.is_empty]
        geo = geo[geo[params.unit_field].notna() & (geo[params.unit_field].astype(str).str.strip() != "")]
        if mask_gdf is not None:
            from utils.raster_tools import rasterize_vector
            inside = rasterize_vector(mask_gdf, grid, fill=0).astype(bool)
            feats = {k: np.ma.array(v, mask=np.ma.getmaskarray(v) | ~inside) for k, v in feats.items()}
        if ground_gdf is not None and ground_gdf.crs is not None and grid.crs is not None \
                and ground_gdf.crs != grid.crs:
            ground_gdf = ground_gdf.to_crs(grid.crs)
        run_params = dataclasses.replace(params, faults=faults_gdf, ground=ground_gdf)
        res = pl.run(feats, grid, geo, run_params, progress=lambda p, m: prog(int(3 + 0.95 * p), m))
        return dict(res=res, grid=grid, params=params, features=list(feats))

    def on_done(self, out):
        from core.symbology import build_categories
        res: pl.Result = out["res"]
        grid = out["grid"]
        params = out["params"]
        run_id, folder = self.win.new_run("geomap")
        for m in res.messages:
            log.info("ML map: %s", m)
        cats = build_categories(res.labels, "unique", cmap="tab20")
        col_of = {c["value"]: c["color"] for c in cats}
        table = pd.DataFrame(dict(value=np.arange(len(res.labels)), label=res.labels,
                                  color=[col_of.get(l, "#888888") for l in res.labels]))
        st = self.win.store
        # rasters (bottom first: added layers go on top)
        if res.di is not None:
            self.win.add_result_raster(f"{run_id}_DI", res.di, grid, folder=folder, cmap="magma", visible=False,
                                       description="Dissimilarity index (Meyer & Pebesma 2021)")
        if res.aoa is not None:
            self.win.add_result_raster(f"{run_id}_AOA", np.ma.masked_less(res.aoa, 0), grid, folder=folder,
                                       categorical=True, visible=False,
                                       class_table=pd.DataFrame(dict(value=[0, 1], label=["outside AOA", "inside AOA"],
                                                                     color=["#d62728", "#2ca02c"])),
                                       description="Area of applicability")
        self.win.add_result_raster(f"{run_id}_changed", np.ma.masked_less(res.changed, 0), grid, folder=folder,
                                   categorical=True, visible=False,
                                   class_table=pd.DataFrame(dict(value=[0, 1], label=["as legacy map", "changed"],
                                                                 color=["#d9d9d9", "#e6550d"])),
                                   description="Cells whose unit differs from the legacy map")
        self.win.add_result_raster(f"{run_id}_entropy", res.entropy, grid, folder=folder, cmap="magma",
                                   visible=False, description="Normalised Shannon entropy of class probabilities")
        self.win.add_result_raster(f"{run_id}_pmax", res.pmax, grid, folder=folder, cmap="viridis", visible=False,
                                   description="Maximum class probability")
        self.win.add_result_raster(f"{run_id}_model_classes", np.ma.masked_less(res.model_classes, 0), grid,
                                   folder=folder, categorical=True, class_table=table, visible=False,
                                   description="Model prediction before fusion and clean-up")
        self.win.add_result_raster(f"{run_id}_classes", np.ma.masked_less(res.classes, 0), grid, folder=folder,
                                   categorical=True, class_table=table, visible=False,
                                   description="Final unit raster")
        tr_lyr = self.win.add_result_vector(f"{run_id}_training", res.training, folder=folder, visible=False,
                                            style=dict(color="#ffffff", edgecolor="#202020", markersize=6))
        if res.audit is not None and len(res.audit):
            self.win.add_result_vector(f"{run_id}_suspect_polygons", res.audit, folder=folder,
                                       style=dict(facecolor="none", edgecolor="#d500f9", linewidth=1.6))
        # polygons — the main product
        polys = res.polygons
        lyr = self.win.add_result_vector("geomap", polys, folder=folder,
                                         style=dict(facecolor="none", edgecolor="#303030", linewidth=0.4))
        lyr.name = st.unique_name(f"{run_id}_geomap")
        pcats = [dict(c) for c in cats if c["value"] in set(polys["unit"])]
        lyr.renderer = "categorized"
        lyr.categorized = dict(field="unit", method="unique", n=len(pcats), cmap="tab20", classes=pcats)
        lyr.opacity = 0.85
        st.notify(lyr)
        # refined faults on top of the refined map (kept / relocated / added from the ground survey)
        if res.faults is not None and len(res.faults):
            fl = self.win.add_result_vector(f"{run_id}_faults", res.faults, folder=folder,
                                            style=dict(color="#d50000", linewidth=1.3),
                                            description="Refined faults: status original / relocated / added "
                                                        "(ground survey)")
            try:
                from core.symbology import build_categories
                fc = build_categories(np.asarray(sorted(set(res.faults["status"])), dtype=object), "unique")
                colours = {"original": "#202020", "relocated (ground survey)": "#ff6d00",
                           "added (ground survey)": "#d50000"}
                for c in fc:
                    c["color"] = c["edgecolor"] = colours.get(str(c["value"]), "#202020")
                fl.renderer = "categorized"
                fl.categorized = dict(field="status", method="unique", n=len(fc), classes=fc)
                st.notify(fl)
            except Exception:  # noqa: BLE001
                pass
        _ = tr_lyr
        # parameters and report
        try:
            with open(os.path.join(folder, "params.json"), "w", encoding="utf-8") as fh:
                d = dataclasses.asdict(dataclasses.replace(params, faults=None))
                d["faults"] = getattr(self, "faults_name", "")
                d["ground_survey"] = getattr(self, "ground_name", "")
                json.dump(dict(d, features=out["features"]), fh, indent=2)
        except Exception as exc:  # noqa: BLE001
            log.warning("params.json: %s", exc)
        s = res.summary
        figs = {}
        fi = res.tables.get("feature_importance")
        if fi is not None and len(fi):
            f1 = new_figure(6, max(3, 0.28 * len(fi) + 1))
            ax = f1.add_subplot(111)
            d = fi.sort_values("importance")
            ax.barh(d["feature"], d["importance"], color=theme.ACCENT)
            ax.set_title(tr("Feature importance"))
            figs["feature_importance"] = f1
        cm = res.tables.get("cv_spatial_confusion")
        if cm is not None and len(cm):
            m = cm.set_index(cm.columns[0])
            norm = m.div(m.sum(axis=1).replace(0, np.nan), axis=0) * 100
            norm.index = [str(i)[:22] for i in norm.index]
            norm.columns = [str(c)[:22] for c in norm.columns]
            f2 = new_figure(max(6, 0.6 * len(m) + 3), max(5, 0.5 * len(m) + 2))
            heatmap(f2.add_subplot(111), norm, cmap="viridis", vmin=0, vmax=100, fmt="{:.0f}",
                    title=tr("Spatial-CV confusion (% of reference unit)"))
            figs["cv_confusion"] = f2
        keys = ("overall_accuracy", "balanced_accuracy", "macro_f1", "quantity_disagreement", "allocation_disagreement")
        f3 = new_figure(7, 3.5)
        ax = f3.add_subplot(111)
        xx = np.arange(len(keys))
        ax.bar(xx - 0.2, [s.get(f"cv_random_{k}", np.nan) for k in keys], 0.4, label=tr("random CV"),
               color=theme.MUTED)
        ax.bar(xx + 0.2, [s.get(f"cv_spatial_{k}", np.nan) for k in keys], 0.4, label=tr("spatial block CV"),
               color=theme.ACCENT)
        ax.set_xticks(xx)
        ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=7)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title(tr("Random CV is optimistic — report the spatial CV"))
        figs["cv_random_vs_spatial"] = f3
        tables = {k: v for k, v in res.tables.items()}
        summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}
        summary = dict(run=run_id, polygons=len(polys), units=len(res.labels), **summary)
        self.win.show_report(tr("ML geological map — {run}", run=run_id), summary, tables, figs, folder,
                             text=tr("Polygons: {path}", path=os.path.join(folder, "geomap.shp")) + "\n"
                             + "\n".join(res.messages))
        log.info(tr("ML geological map {run}: {n} polygons, spatial-CV accuracy {a:.2f} (random CV {b:.2f}), "
                    "{c:.1f} % of the area changed", run=run_id, n=len(polys),
                    a=s.get("cv_spatial_overall_accuracy", np.nan), b=s.get("cv_random_overall_accuracy", np.nan),
                    c=100 * s.get("changed_fraction", 0)))
        self.win.canvas.zoom_to_layer(lyr)
