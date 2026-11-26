"""Validation tools: field validation sampling design and the method self-test on the project's own data."""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QFormLayout, QGroupBox, QLabel

from core.layers import RasterLayer
from gamma import validation as val
from gamma.mapping import pipeline as pl
from gui import theme
from gui.dialogs.analysis_dialogs import load_rasters, new_figure
from gui.dialogs.geomap_dialog import _recommended
from gui.widgets import (BaseDialog, CheckList, ColumnCombo, LayerCombo, combo, form_row, hint, ispin, make_table,
                         spin)
from i18n import tr

log = logging.getLogger("gamma")


class SamplingDesignDialog(BaseDialog):
    """Stratified random check points for the field validation of a (refined) geological map."""

    def __init__(self, win):
        super().__init__(tr("Field validation sampling design"),
                         tr("Random check points stratified by map unit (Olofsson et al. 2014). The number of points "
                            "is computed for the target standard error of the overall accuracy; small units get a "
                            "minimum number; optionally extra points in the polygons changed by the refinement. "
                            "Visit the points, record the observed lithology in the field 'observed', then validate "
                            "with Validation ▸ Validate a geological map."), win, ok_text=tr("Create points"))
        self.win = win
        f = QFormLayout()
        self.map = form_row(f, tr("Map to validate"), LayerCombo(win.store, "polygon"))
        self.field = ColumnCombo(None, numeric=False)
        f.addRow(tr("Unit field"), self.field)
        self.se = form_row(f, tr("Target standard error of OA"), spin(0.02, 0.005, 0.1, 3, 0.005))
        self.ua = form_row(f, tr("Expected user's accuracy"), spin(0.8, 0.5, 0.99, 2, 0.05),
                           tr("Anticipated accuracy of the units (drives the sample size)"))
        self.minn = form_row(f, tr("Minimum points per unit"), ispin(20, 5, 500))
        self.changed = ColumnCombo(None, numeric=True, allow_none=True)
        form_row(f, tr("Changed-polygon field"), self.changed, tr("e.g. 'changed' of the ML result"))
        self.share = form_row(f, tr("Extra share in changed polygons"), spin(0.25, 0, 1, 2, 0.05))
        self.seed = form_row(f, tr("Random seed"), ispin(1, 0, 99999))
        self.body.addLayout(f)
        self.info = hint("")
        self.body.addWidget(self.info)
        self.table_box = QGroupBox(tr("Allocation"))
        from PyQt5.QtWidgets import QVBoxLayout
        self.tl = QVBoxLayout(self.table_box)
        self.body.addWidget(self.table_box)
        self.map.currentIndexChanged.connect(self._map_changed)
        for w in (self.se, self.ua, self.minn):
            w.valueChanged.connect(lambda *_: self._preview())
        self._map_changed()
        self.resize(640, 720)

    def _map_changed(self, *_):
        l = self.map.layer()
        self.field.set_frame(l.gdf if l is not None else None)
        self.changed.set_frame(l.gdf if l is not None else None)
        if l is not None:
            for n in ("unit", "UNIT", "LITHGRP"):
                i = self.field.findData(n)
                if i >= 0:
                    self.field.setCurrentIndex(i)
                    break
            i = self.changed.findData("changed")
            if i >= 0:
                self.changed.setCurrentIndex(i)
        self._preview()

    def _preview(self):
        l = self.map.layer()
        f = self.field.column()
        if l is None or not f:
            return
        areas = l.gdf.assign(_a=l.gdf.geometry.area).groupby(f)["_a"].sum().to_dict()
        n = val.sample_size(areas, {k: self.ua.value() for k in areas}, self.se.value())
        tot = sum(areas.values())
        rows = [dict(unit=k, area_km2=a / 1e6, weight=a / tot,
                     points=max(self.minn.value(), int(round(n * a / tot)))) for k, a in areas.items()]
        df = pd.DataFrame(rows)
        self.info.setText(tr("n = {n} points for SE(OA) = {se:.3f} with proportional allocation; {m} points after "
                             "applying the minimum per unit.", n=n, se=self.se.value(), m=int(df.points.sum())))
        while self.tl.count():
            it = self.tl.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        t = make_table(df, float_fmt="{:.3g}")
        t.setMaximumHeight(200)
        self.tl.addWidget(t)

    def validate(self):
        if self.map.layer() is None or not self.field.column():
            return tr("Choose the map and its unit field.")
        return None

    def accept(self):
        l = self.map.layer()
        pts, alloc, n = val.sample_design(l.gdf, self.field.column(), self.se.value(), self.ua.value(),
                                          self.minn.value(), self.changed.column(), self.share.value(),
                                          self.seed.value())
        _rid, folder = self.win.new_run("validation_design")
        lyr = self.win.add_result_vector("check_points_design", pts, folder=folder,
                                         style=dict(color="#ff00ff", edgecolor="#000000", markersize=30))
        if folder:
            pts.drop(columns=pts.geometry.name).to_csv(os.path.join(folder, "check_points.csv"), index=False)
            alloc.to_csv(os.path.join(folder, "allocation.csv"), index=False)
        log.info(tr("Field validation design: {k} check points (n = {n} for the target SE) → {f}", k=len(pts), n=n,
                    f=folder or tr("(in memory)")))
        self.win.store.set_active(lyr)
        super().accept()


class SelfTestDialog(BaseDialog):
    """Degrade the legacy map, refine it with the chosen settings and score both against the original."""

    def __init__(self, win):
        super().__init__(tr("Method self-test (simulated legacy map)"),
                         tr("How much can the refinement be trusted in THIS area? The legacy map is taken as the "
                            "truth; a degraded version (contacts displaced, small units removed) is refined from your "
                            "feature rasters and both are scored against the original: all cells, the 1 km band "
                            "around contacts, independent check points (McNemar), gains vs losses among the changed "
                            "cells. A positive net gain means the method improves maps of this kind here."), win,
                         ok_text=tr("Run self-test"))
        self.win = win
        st = win.store
        f = QFormLayout()
        self.geology = form_row(f, tr("Geological map (truth)"), LayerCombo(st, "polygon"))
        self.field = ColumnCombo(None, numeric=False)
        f.addRow(tr("Unit field"), self.field)
        rasters = [l for l in st.rasters() if not l.categorical]
        self.features = CheckList([l.name for l in rasters], [l.name for l in rasters if _recommended(l.name)],
                                  height=140)
        f.addRow(QLabel(tr("Feature rasters (first checked = grid)")))
        f.addRow(self.features)
        self.shift = form_row(f, tr("Contact displacement (m)"), spin(500, 50, 1e5, 0, 50),
                              tr("Maximum displacement of the simulated legacy contacts"))
        self.mmu = form_row(f, tr("Remove units smaller than (cells)"), ispin(100, 0, 100000))
        self.model = form_row(f, tr("Classifier"), combo(pl.MODELS, "rf"))
        self.trees = form_row(f, tr("Trees"), ispin(200, 20, 2000))
        self.body.addLayout(f)
        self.body.addWidget(hint(tr("The refinement uses the recommended settings (scale-space context features, "
                                    "candidate units, calibrated threshold, MRF regularisation).")))
        self.geology.currentIndexChanged.connect(self._geo)
        self._geo()
        self.resize(700, 760)

    def _geo(self, *_):
        g = self.geology.layer()
        self.field.set_frame(g.gdf if g is not None else None)
        if g is not None:
            from gamma.automation import suggest_unit_field
            s = suggest_unit_field(g.gdf)
            if s:
                self.field.setCurrentIndex(self.field.findData(s))

    def validate(self):
        if self.geology.layer() is None or not self.field.column():
            return tr("Choose the geological map and its unit field.")
        if not self.features.checked():
            return tr("Check at least one feature raster.")
        return None

    def accept(self):
        win = self.win
        by = {l.name: l for l in win.store.rasters()}
        layers = [by[n] for n in self.features.checked() if n in by]
        feats, grid = load_rasters(layers)
        geo = self.geology.layer().gdf[[self.field.column(), self.geology.layer().gdf.geometry.name]]
        field = self.field.column()
        ls = 0.0
        if win.store.surveys():
            from gamma import survey as gs
            v = gs.estimate_spacing(win.store.surveys()[0].frame())[0]
            ls = float(v) if v == v else 0.0
        prm = pl.Params(unit_field=field, model=self.model.currentData(), n_estimators=self.trees.value(),
                        map_scale=0, data_resolution_m=ls, scale_space=(1, 2, 4, 8), auto_threshold=True,
                        candidate_radius_m=-1, mrf_beta=1.0, cv_folds=3)
        shift, mmu = self.shift.value(), self.mmu.value()
        _rid, folder = win.new_run("selftest")

        def job(progress):
            return val.self_test(feats, grid, geo, field, prm, shift_m=shift, mmu_cells=mmu,
                                 progress=lambda p, m="": progress(p, m))

        def done(out):
            s = out["summary"]
            t = out["table"]
            fig = new_figure(7, 3.6)
            ax = fig.add_subplot(111)
            metrics = ["cells_oa", "contact_band_oa", "balanced_accuracy", "mean_iou", "boundary_f1", "points_oa"]
            x = np.arange(len(metrics))
            for i, (_, r) in enumerate(t.iterrows()):
                ax.bar(x + (i - 0.5) * 0.38, [r[m] for m in metrics], 0.38, label=r["map"],
                       color=theme.SERIES[i])
            ax.set_xticks(x)
            ax.set_xticklabels([m.replace("_", " ") for m in metrics], rotation=20, fontsize=8)
            ax.set_ylim(0, 1)
            ax.legend(fontsize=8)
            ax.set_title(tr("Self-test: degraded legacy vs refined, scored against the original map"))
            verdict = (tr("The refinement IMPROVES the simulated legacy map here (net gain {g:+.1f} % of the changed "
                          "cells).", g=s["net_gain_pct_of_changes"]) if s["gains"] > s["losses"] else
                       tr("The refinement does NOT improve the simulated legacy map here (net {g:+.1f} % of the "
                          "changed cells) — use stricter fusion settings or better features before relying on it.",
                          g=s["net_gain_pct_of_changes"]))
            win.show_report(tr("Method self-test"), s, {"scores": t}, {"self_test": fig}, folder,
                            verdict + "\n\n" + tr("Gains = changed cells that became correct; losses = changed cells "
                                                  "that were correct in the degraded legacy map."))
            win.add_result_vector("selftest_degraded_legacy", out["degraded"], folder=folder, visible=False)
            win.add_result_vector("selftest_refined", out["refined"].polygons, folder=folder, visible=False)
            log.info(verdict)
        win.run_task(job, done, tr("Method self-test"))
        super().accept()
